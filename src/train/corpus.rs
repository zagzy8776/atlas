// src/train/corpus.rs
// Corpus pipeline: provenance, cleaning, dedup, leak-proof splitting, packing.
//
// WHY THIS EXISTS
// ---------------
// A training run is only meaningful if the data is accountable and if evaluation
// data can never leak into training. This module makes both structural:
//
//   * every document carries provenance (source, timestamp, license, language,
//     quality, dedup status, token count);
//   * splits are assigned BY DOCUMENT, so a document is entirely in one split;
//   * sequence packing never crosses a document boundary.
//
// The last two points are the leak guarantee. There is no code path that can put
// part of a document into train and another part into validation.

use std::collections::HashMap;

use serde::{Deserialize, Serialize};

/// Whether a document survived deduplication.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum DedupStatus {
    /// Unique content, or the first occurrence of it.
    Unique,
    /// An exact duplicate of an earlier document — excluded from splitting.
    Duplicate,
}

/// One corpus document with full provenance.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Document {
    /// Stable id. Assigned at ingest; used for deterministic splitting.
    pub id: u64,
    /// Normalised text.
    pub text: String,
    /// Where it came from (URL, table name, file path, "synthetic").
    pub source: String,
    pub timestamp: u64,
    /// Licensing / provenance string. "unknown" is honest, not a claim.
    pub license: String,
    /// BCP-47-ish language tag, or "unknown".
    pub language: String,
    /// Heuristic quality in [0, 1] (see `quality_score`).
    pub quality: f32,
    pub dedup_status: DedupStatus,
    /// Token count under the tokenizer used at ingest (0 until counted).
    pub token_count: usize,
}

impl Document {
    pub fn new(id: u64, text: impl Into<String>, source: impl Into<String>, timestamp: u64) -> Self {
        Self {
            id,
            text: text.into(),
            source: source.into(),
            timestamp,
            license: "unknown".to_string(),
            language: "unknown".to_string(),
            quality: 0.0,
            dedup_status: DedupStatus::Unique,
            token_count: 0,
        }
    }

    /// A stable fingerprint of the normalised content, used for exact dedup.
    pub fn fingerprint(&self) -> u64 {
        fnv1a(&self.text)
    }
}

/// 64-bit FNV-1a. Deterministic across processes and platforms, unlike
/// `DefaultHasher`. Used for dedup fingerprints and deterministic shuffling.
pub fn fnv1a(s: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in s.as_bytes() {
        h ^= *b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// Which split a document belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Split {
    Train,
    Validation,
    Test,
}

/// Normalise text: strip control characters, collapse whitespace runs, trim.
///
/// Deliberately conservative — it does NOT lowercase or strip punctuation, so the
/// model still sees real sentence structure.
pub fn normalize(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut last_space = false;
    for ch in text.chars() {
        // Drop control chars except \n and \t, which become spaces.
        if ch.is_control() {
            if !last_space {
                out.push(' ');
                last_space = true;
            }
            continue;
        }
        if ch.is_whitespace() {
            if !last_space {
                out.push(' ');
                last_space = true;
            }
            continue;
        }
        out.push(ch);
        last_space = false;
    }
    out.trim().to_string()
}

/// Heuristic quality in [0, 1].
///
/// Two signals, both cheap and honest about what they measure:
///   * alphabetic density — real prose has letters; markup/JSON noise does not;
///   * length — very short fragments are low value as training text.
///
/// This is a *filter*, not a claim that high-scoring text is good writing.
pub fn quality_score(text: &str) -> f32 {
    let chars = text.chars().count();
    if chars == 0 {
        return 0.0;
    }
    let alpha = text.chars().filter(|c| c.is_alphabetic()).count();
    let density = alpha as f32 / chars as f32;
    // Saturates at ~400 chars: below that, scale down.
    let length = (chars as f32 / 400.0).min(1.0);
    (density * 0.7 + length * 0.3).clamp(0.0, 1.0)
}

/// A prepared corpus with disjoint, document-level splits.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Corpus {
    pub documents: Vec<Document>,
    /// Split for each document, parallel to `documents`.
    /// `None` means excluded (duplicate, or below the quality threshold).
    pub assignments: Vec<Option<Split>>,
}

/// Aggregate counts for reporting.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct CorpusStats {
    pub ingested: usize,
    pub duplicates: usize,
    pub train: usize,
    pub validation: usize,
    pub test: usize,
}

impl Corpus {
    /// Build a corpus from raw `(text, source)` pairs.
    ///
    /// Steps: normalise → quality-score → exact-dedup → leak-proof split.
    pub fn build(
        raw: Vec<(String, String)>,
        val_frac: f32,
        test_frac: f32,
        min_quality: f32,
        timestamp: u64,
    ) -> Self {
        let mut documents: Vec<Document> = Vec::with_capacity(raw.len());
        let mut seen: HashMap<u64, ()> = HashMap::new();
        let mut next_id: u64 = 0;

        for (text, source) in raw {
            let norm = normalize(&text);
            if norm.is_empty() {
                continue;
            }
            let q = quality_score(&norm);
            if q < min_quality {
                continue;
            }
            let mut doc = Document::new(next_id, norm, source, timestamp);
            doc.quality = q;
            let fp = doc.fingerprint();
            if seen.contains_key(&fp) {
                doc.dedup_status = DedupStatus::Duplicate;
            } else {
                seen.insert(fp, ());
            }
            documents.push(doc);
            next_id += 1;
        }

        Self::assign_splits(documents, val_frac, test_frac)
    }

    /// Assign every unique document to exactly one split.
    ///
    /// Ordering is by **content fingerprint**, so the split is reproducible even
    /// if ingestion order changes. Because assignment is per document, no
    /// document can appear in two splits — this is the leak guarantee.
    fn assign_splits(documents: Vec<Document>, val_frac: f32, test_frac: f32) -> Self {
        let mut included: Vec<usize> = documents
            .iter()
            .enumerate()
            .filter(|(_, d)| d.dedup_status == DedupStatus::Unique)
            .map(|(i, _)| i)
            .collect();
        included.sort_by_key(|&i| documents[i].fingerprint());

        let n = included.len();
        let tf = test_frac.clamp(0.0, 0.5);
        let vf = val_frac.clamp(0.0, 0.5);
        let test_n = (n as f32 * tf).round() as usize;
        // Never let val+test consume the whole corpus.
        let val_n = ((n as f32 * vf).round() as usize).min(n.saturating_sub(test_n));

        let mut assignments: Vec<Option<Split>> = vec![None; documents.len()];
        for (rank, &i) in included.iter().enumerate() {
            assignments[i] = Some(if rank < test_n {
                Split::Test
            } else if rank < test_n + val_n {
                Split::Validation
            } else {
                Split::Train
            });
        }

        Corpus { documents, assignments }
    }

    /// Documents in a given split.
    pub fn split_docs(&self, s: Split) -> Vec<&Document> {
        self.documents
            .iter()
            .zip(self.assignments.iter())
            .filter(|(_, a)| **a == Some(s))
            .map(|(d, _)| d)
            .collect()
    }

    pub fn stats(&self) -> CorpusStats {
        let dupes = self
            .documents
            .iter()
            .filter(|d| d.dedup_status == DedupStatus::Duplicate)
            .count();
        CorpusStats {
            ingested: self.documents.len(),
            duplicates: dupes,
            train: self.split_docs(Split::Train).len(),
            validation: self.split_docs(Split::Validation).len(),
            test: self.split_docs(Split::Test).len(),
        }
    }

    /// Pack a split into `(context, next_token)` examples.
    ///
    /// Windows never cross a document boundary — the second half of the leak
    /// guarantee. `stride` controls overlap (`stride == seq_len` = no overlap).
    pub fn pack(
        &self,
        split: Split,
        encode: impl Fn(&str) -> Vec<usize>,
        seq_len: usize,
        stride: usize,
    ) -> Vec<(Vec<usize>, usize)> {
        let mut out = Vec::new();
        if seq_len < 2 {
            return out;
        }
        let stride = stride.max(1);
        for doc in self.split_docs(split) {
            let ids = encode(&doc.text);
            if ids.len() < 2 {
                continue;
            }
            let mut start = 0usize;
            loop {
                let end = (start + seq_len).min(ids.len());
                let window = &ids[start..end];
                if window.len() >= 2 {
                    let ctx = window[..window.len() - 1].to_vec();
                    let tgt = window[window.len() - 1];
                    out.push((ctx, tgt));
                }
                if end >= ids.len() {
                    break;
                }
                start += stride;
            }
        }
        out
    }

    /// Deterministic batching with a reproducible shuffle.
    ///
    /// Same `seed` ⇒ same batches, which is what makes a training run
    /// reproducible.
    pub fn batches(
        examples: &[(Vec<usize>, usize)],
        batch_size: usize,
        seed: u64,
    ) -> Vec<Vec<(Vec<usize>, usize)>> {
        let mut idx: Vec<usize> = (0..examples.len()).collect();
        let mut state = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        for i in (1..idx.len()).rev() {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let j = ((state >> 33) as usize) % (i + 1);
            idx.swap(i, j);
        }
        idx.chunks(batch_size.max(1))
            .map(|c| c.iter().map(|&i| examples[i].clone()).collect())
            .collect()
    }

    /// Deterministic in-place shuffle of `idx` for a given `seed`.
    ///
    /// Same `(idx, seed)` ⇒ same permutation, across processes and platforms.
    /// Uses the identical SplitMix64 constants as `batches` so an epoch's order
    /// is reproducible from a single seed (epoch number mixed into it).
    ///
    /// Fisher–Yates, high bits of the state (which have the best statistical
    /// quality) are used for the swap index.
    pub fn shuffle_indices(idx: &mut [usize], seed: u64) {
        let mut state = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        for i in (1..idx.len()).rev() {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let j = ((state >> 33) as usize) % (i + 1);
            idx.swap(i, j);
        }
    }
}

/// Perplexity from mean cross-entropy: `exp(loss)`.
///
/// The standard, comparable measure of language-model quality. A uniform
/// distribution over `v` tokens yields perplexity `v`.
pub fn perplexity(mean_loss: f32) -> f32 {
    mean_loss.exp()
}

/// Mean cross-entropy of a model over a set of examples.
///
/// Defined here so evaluation and training share exactly one definition.
pub fn mean_loss(
    w: &crate::neural_network::TransformerWeights,
    examples: &[(Vec<usize>, usize)],
) -> f32 {
    if examples.is_empty() {
        return f32::NAN;
    }
    let mut sum = 0.0f64;
    let mut n = 0usize;
    for (ctx, tgt) in examples {
        if ctx.is_empty() {
            continue;
        }
        let (loss, _) = super::backprop::forward_loss_grads(w, ctx, *tgt);
        if loss.is_finite() {
            sum += loss as f64;
            n += 1;
        }
    }
    if n == 0 {
        f32::NAN
    } else {
        (sum / n as f64) as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn doc(text: &str) -> (String, String) {
        (text.to_string(), "test".to_string())
    }

    #[test]
    fn normalize_collapses_whitespace_and_strips_control_chars() {
        let out = normalize("hello\u{0000}\u{0007}   world\n\n\tagain  ");
        assert_eq!(out, "hello world again");
        assert_eq!(normalize(""), "");
        assert_eq!(normalize("   "), "");
    }

    #[test]
    fn quality_prefers_prose_over_noise() {
        let prose = quality_score("the quick brown fox jumps over the lazy dog repeatedly and often");
        let noise = quality_score("{{}}[[][];;::<<>>\\\\||//");
        assert!(prose > noise, "prose {prose} should beat noise {noise}");
    }

    #[test]
    fn duplicates_are_marked_and_excluded_from_splits() {
        let raw = vec![
            doc("alpha beta gamma delta epsilon"),
            doc("alpha beta gamma delta epsilon"), // exact duplicate
            doc("zeta eta theta iota kappa lambda"),
        ];
        let c = Corpus::build(raw, 0.0, 0.0, 0.0, 0);
        let s = c.stats();
        assert_eq!(s.duplicates, 1, "exact duplicate must be detected");
        // The duplicate must not be assigned to any split.
        let assigned = c.assignments.iter().filter(|a| a.is_some()).count();
        assert_eq!(assigned, 2, "duplicate must be excluded from all splits");
    }

    #[test]
    fn splits_are_disjoint_and_cover_every_unique_document() {
        let raw: Vec<(String, String)> = (0..200)
            .map(|i| doc(&format!("document number {} with enough prose to score", i)))
            .collect();
        let c = Corpus::build(raw, 0.1, 0.1, 0.0, 0);
        let s = c.stats();
        assert_eq!(s.train + s.validation + s.test, 200);
        assert!(s.validation > 0 && s.test > 0 && s.train > 0);

        // No document id may appear in two splits: assignments are single-valued
        // by construction, so this checks the invariant directly.
        for (i, a) in c.assignments.iter().enumerate() {
            assert!(a.is_some(), "unique document {i} left unassigned");
        }
    }

    #[test]
    fn split_is_deterministic_regardless_of_ingestion_order() {
        let a: Vec<(String, String)> = (0..50)
            .map(|i| doc(&format!("document number {} with enough prose to score", i)))
            .collect();
        let mut b = a.clone();
        b.reverse();

        let ca = Corpus::build(a, 0.1, 0.1, 0.0, 0);
        let cb = Corpus::build(b, 0.1, 0.1, 0.0, 0);

        // Same content ⇒ same split membership, identified by content.
        let set = |c: &Corpus, s: Split| -> std::collections::BTreeSet<String> {
            c.split_docs(s).iter().map(|d| d.text.clone()).collect()
        };
        assert_eq!(set(&ca, Split::Test), set(&cb, Split::Test));
        assert_eq!(set(&ca, Split::Validation), set(&cb, Split::Validation));
    }

    /// THE LEAK TEST: a packed window must never contain tokens from two
    /// documents. Each document here is a single repeated byte, so any window
    /// with mixed bytes proves a boundary was crossed.
    #[test]
    fn packing_never_crosses_a_document_boundary() {
        let raw = vec![
            doc("aaaaaaaaaaaa"),
            doc("bbbbbbbbbbbb"),
            doc("cccccccccccc"),
        ];
        let c = Corpus::build(raw, 0.0, 0.0, 0.0, 0);
        let ex = c.pack(Split::Train, |t| t.bytes().map(|b| b as usize).collect(), 5, 5);
        assert!(!ex.is_empty(), "expected packed examples");

        for (ctx, tgt) in &ex {
            let first = ctx[0];
            for &t in ctx.iter().chain(std::iter::once(tgt)) {
                assert_eq!(t, first, "window crossed a document boundary: {:?} + {}", ctx, tgt);
            }
        }
    }

    #[test]
    fn batches_are_deterministic_and_lossless() {
        let ex: Vec<(Vec<usize>, usize)> =
            (0..37).map(|i| (vec![i % 7, (i + 1) % 7], i % 7)).collect();
        let b1 = Corpus::batches(&ex, 8, 42);
        let b2 = Corpus::batches(&ex, 8, 42);
        assert_eq!(b1, b2, "same seed must give identical batches");

        let total: usize = b1.iter().map(|b| b.len()).sum();
        assert_eq!(total, ex.len(), "batching must not drop examples");

        // A different seed must produce a different order.
        let b3 = Corpus::batches(&ex, 8, 43);
        assert_ne!(b1, b3, "different seed should reshuffle");
    }

    #[test]
    fn perplexity_is_exp_of_loss() {
        assert!((perplexity(0.0) - 1.0).abs() < 1e-6);
        assert!((perplexity(5.0) - 5.0f32.exp()).abs() < 1e-3);
        // Uniform over v tokens ⇒ perplexity == v.
        assert!((perplexity((32.0f32).ln()) - 32.0).abs() < 1e-3);
    }

    /// The epoch shuffle must be a permutation (lossless) and reproducible.
    #[test]
    fn shuffle_indices_is_deterministic_and_lossless() {
        let mut a: Vec<usize> = (0..50).collect();
        let mut b: Vec<usize> = (0..50).collect();
        Corpus::shuffle_indices(&mut a, 7);
        Corpus::shuffle_indices(&mut b, 7);
        assert_eq!(a, b, "same seed must give the same permutation");

        let mut sorted = a.clone();
        sorted.sort_unstable();
        assert_eq!(sorted, (0..50).collect::<Vec<_>>(), "must be a permutation");

        // Epoch boundary: mixing the epoch number into the seed must reshuffle.
        let mut c: Vec<usize> = (0..50).collect();
        Corpus::shuffle_indices(&mut c, 7u64.wrapping_add(1));
        assert_ne!(a, c, "a new epoch seed must produce a new order");
    }

    /// Edge case: an empty or single-element index list must not panic.
    #[test]
    fn shuffle_indices_handles_tiny_inputs() {
        let mut empty: Vec<usize> = Vec::new();
        Corpus::shuffle_indices(&mut empty, 1);
        assert!(empty.is_empty());
        let mut one = vec![9usize];
        Corpus::shuffle_indices(&mut one, 1);
        assert_eq!(one, vec![9]);
    }
}



