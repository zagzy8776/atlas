// src/tokenizer/mod.rs
// BPE merge learning + tokenizer measurement.
//
// WHY THIS EXISTS
// ---------------
// `BpeTokenizer` (neural_network.rs) implements encode/decode correctly, but
// `merges` is initialised empty and nothing ever populated it. In that state the
// tokenizer is pure byte-level: only ids 0..=255 are ever emitted, so 15,744 of
// the 16,000 vocabulary rows never fire and ~16M of ~50M parameters are dead
// weight. This module learns real merges from a corpus and MEASURES the result,
// so the repair-vs-replace decision is made on numbers instead of assumption.
//
// COMPLEXITY
// ----------
// `train` is the straightforward O(merges × corpus_tokens) formulation: it
// recounts adjacent pairs and rewrites every sequence once per merge. That is
// fine for the measurement pass and for modest corpora; a large-corpus training
// run should learn its merges once and persist them (see `save`/`load`).

use std::collections::HashMap;

use crate::neural_network::BpeTokenizer;

/// First token id available for learned merges (0..=255 are the byte alphabet).
pub const FIRST_MERGE_ID: usize = 256;

/// Outcome of a `train` call — reported so the run is observable.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize, PartialEq)]
pub struct TokenizerTrainingReport {
    pub merges_learned: usize,
    pub vocab_size: usize,
    pub target_vocab: usize,
    pub corpus_documents: usize,
    pub corpus_tokens_before: usize,
    pub corpus_tokens_after: usize,
    pub stopped_reason: String,
}

impl TokenizerTrainingReport {
    /// Corpus token count before training ÷ after training.
    ///
    /// > 1.0 means merges actually compressed the text. == 1.0 means they did not.
    pub fn compression_gain(&self) -> f32 {
        if self.corpus_tokens_after == 0 {
            return 0.0;
        }
        self.corpus_tokens_before as f32 / self.corpus_tokens_after as f32
    }
}

/// Measured tokenizer quality on a corpus. No field here is inferred — every one
/// is computed from an actual encode/decode pass.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize, PartialEq)]
pub struct TokenizerMetrics {
    pub documents: usize,
    /// Distinct token ids the vocab *could* emit.
    pub vocab_size: usize,
    /// Distinct token ids actually emitted on this corpus.
    pub usable_vocab: usize,
    /// `usable_vocab / vocab_size`. Low coverage means dead vocabulary rows.
    pub coverage: f32,
    pub total_chars: usize,
    pub total_tokens: usize,
    /// chars ÷ tokens. Higher is better; 1.0 means byte-level (no compression).
    pub compression_ratio: f32,
    pub tokens_per_document: f32,
    pub tokens_per_sentence: f32,
    /// Fraction of emitted tokens that are raw single bytes (id < 256).
    /// A proxy for "this text was not covered by learned merges".
    pub byte_token_rate: f32,
    pub roundtrip_ok: usize,
    pub roundtrip_total: usize,
}

impl TokenizerMetrics {
    /// True when every document decoded back to exactly its input.
    pub fn roundtrip_lossless(&self) -> bool {
        self.roundtrip_total > 0 && self.roundtrip_ok == self.roundtrip_total
    }
}

/// Merge `pair` into `new_id` everywhere it occurs in `seq` (left to right,
/// non-overlapping).
fn merge_pair(seq: &[usize], pair: (usize, usize), new_id: usize) -> Vec<usize> {
    let mut out = Vec::with_capacity(seq.len());
    let mut i = 0;
    while i < seq.len() {
        if i + 1 < seq.len() && seq[i] == pair.0 && seq[i + 1] == pair.1 {
            out.push(new_id);
            i += 2;
        } else {
            out.push(seq[i]);
            i += 1;
        }
    }
    out
}

fn to_byte_ids(text: &str) -> Vec<usize> {
    text.as_bytes().iter().map(|&b| b as usize).collect()
}

impl BpeTokenizer {
    /// Learn BPE merges from `corpus` until the vocabulary reaches `target_vocab`
    /// or no pair occurs at least twice.
    ///
    /// Mutates `self` in place and returns a report. Deterministic: ties in pair
    /// frequency are broken by the pair itself, so the same corpus always yields
    /// the same merges.
    pub fn train(&mut self, corpus: &[String], target_vocab: usize) -> TokenizerTrainingReport {
        // Ensure the byte alphabet is present even if this tokenizer was loaded
        // from a partial file.
        for i in 0..256usize {
            self.vocab.entry(i).or_insert_with(|| vec![i as u8]);
        }

        let mut seqs: Vec<Vec<usize>> = corpus.iter().map(|d| to_byte_ids(d)).collect();
        let tokens_before: usize = seqs.iter().map(|s| s.len()).sum();

        let target = target_vocab.max(FIRST_MERGE_ID);
        let mut next_id = FIRST_MERGE_ID;
        let mut merges_learned = 0usize;
        let mut stopped_reason = String::from("reached target vocabulary");

        while next_id < target {
            // Count adjacent pairs across the whole corpus.
            let mut counts: HashMap<(usize, usize), u64> = HashMap::new();
            for s in &seqs {
                for w in s.windows(2) {
                    *counts.entry((w[0], w[1])).or_insert(0) += 1;
                }
            }

            // Most frequent pair occurring >= 2 times; deterministic tie-break.
            let best = counts
                .iter()
                .filter(|(_, &c)| c >= 2)
                .max_by(|a, b| a.1.cmp(b.1).then_with(|| b.0.cmp(a.0)))
                .map(|(k, &v)| (*k, v));

            let (pair, _freq) = match best {
                Some(b) => b,
                None => {
                    stopped_reason = "no adjacent pair occurs >= 2 times".to_string();
                    break;
                }
            };

            // Build the byte sequence for the new token from its parts.
            let mut bytes = self.vocab.get(&pair.0).cloned().unwrap_or_default();
            bytes.extend_from_slice(&self.vocab.get(&pair.1).cloned().unwrap_or_default());
            self.vocab.insert(next_id, bytes);
            self.merges.insert(pair, next_id);

            for s in seqs.iter_mut() {
                *s = merge_pair(s, pair, next_id);
            }

            next_id += 1;
            merges_learned += 1;
            // Progress heart-beat: a naive per-merge full-corpus rescan gives NO
            // other signal, and a silent 10-hour learn is indistinguishable from
            // a hang (seen live on the 27M-char domain corpus, 2026-10-20).
            if merges_learned % 500 == 0 {
                eprintln!("  learn: {merges_learned} merges (next_id {next_id}/{target})");
            }
        }

        let tokens_after: usize = seqs.iter().map(|s| s.len()).sum();

        TokenizerTrainingReport {
            merges_learned,
            vocab_size: self.vocab.len(),
            target_vocab: target,
            corpus_documents: corpus.len(),
            corpus_tokens_before: tokens_before,
            corpus_tokens_after: tokens_after,
            stopped_reason,
        }
    }

    /// Measure this tokenizer on `corpus`.
    ///
    /// `model_vocab_size` is the vocabulary the *model* allocates (e.g. 16000).
    /// Coverage is computed against it, not against `self.vocab`, so that dead
    /// vocabulary slots in the model are visible in the numbers.
    ///
    /// Every field is computed from a real encode/decode pass — nothing estimated.
    pub fn measure(&self, corpus: &[String], model_vocab_size: usize) -> TokenizerMetrics {
        let mut total_chars = 0usize;
        let mut total_tokens = 0usize;
        let mut byte_tokens = 0usize;
        let mut roundtrip_ok = 0usize;
        let mut sentences = 0usize;
        let mut usable: std::collections::HashSet<usize> = std::collections::HashSet::new();

        for doc in corpus {
            total_chars += doc.chars().count();
            sentences += doc
                .matches(|c: char| c == '.' || c == '!' || c == '?')
                .count()
                .max(1);
            let ids = self.encode(doc);
            total_tokens += ids.len();
            for &id in &ids {
                usable.insert(id);
                if id < FIRST_MERGE_ID {
                    byte_tokens += 1;
                }
            }
            if self.decode(&ids) == *doc {
                roundtrip_ok += 1;
            }
        }

        let docs = corpus.len();
        let allocated = model_vocab_size.max(1);
        TokenizerMetrics {
            documents: docs,
            vocab_size: self.vocab.len(),
            usable_vocab: usable.len(),
            coverage: usable.len() as f32 / allocated as f32,
            total_chars,
            total_tokens,
            compression_ratio: if total_tokens == 0 {
                0.0
            } else {
                total_chars as f32 / total_tokens as f32
            },
            tokens_per_document: if docs == 0 {
                0.0
            } else {
                total_tokens as f32 / docs as f32
            },
            tokens_per_sentence: if sentences == 0 {
                0.0
            } else {
                total_tokens as f32 / sentences as f32
            },
            byte_token_rate: if total_tokens == 0 {
                0.0
            } else {
                byte_tokens as f32 / total_tokens as f32
            },
            roundtrip_ok,
            roundtrip_total: docs,
        }
    }

    /// Persist merges + vocab.
    ///
    /// Uses `bincode`, matching `TransformerWeights::save_to_file`. JSON cannot
    /// represent `merges`, whose keys are `(usize, usize)` tuples — attempting
    /// `serde_json::to_string` fails with "key must be a string".
    pub fn save(&self, path: &str) -> std::io::Result<()> {
        let buffer = bincode::serialize(self)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
        std::fs::write(path, buffer)
    }

    /// Load a tokenizer written by `save`.
    pub fn load(path: &str) -> std::io::Result<Self> {
        let buf = std::fs::read(path)?;
        bincode::deserialize(&buf)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))
    }

/// Merges as `(first, second, new_id)` triples, sorted by `new_id`.
    ///
    /// This is the inspectable form of `merges`: because its keys are tuples it
    /// has no JSON object representation, so reporting code uses this instead.
    pub fn merges_sorted(&self) -> Vec<(usize, usize, usize)> {
        let mut v: Vec<(usize, usize, usize)> = self
            .merges
            .iter()
            .map(|(&(a, b), &id)| (a, b, id))
            .collect();
        v.sort_by_key(|&(_, _, id)| id);
        v
    }
}

/// Load the tokenizer artifact written by `phase_1_5_vocab_report`.
///
/// Thin re-export of `BpeTokenizer::load` so callers outside this module (e.g. the
/// training driver) do not have to name the private `neural_network` module.
pub fn learned_tokenizer_load(path: &str) -> std::io::Result<BpeTokenizer> {
    BpeTokenizer::load(path)
}

/// Phase 1.5: load the training corpus from disk for merge learning.
///
/// The only corpus that actually exists in the tree today is
/// `data/distill_corpus.jsonl` — a JSONL file whose records are
/// `{"prompt": ..., "response": ...}`. Both fields are real training text, so BOTH
/// are kept — but as ONE document per JSON line, joined by a newline. Splitting
/// them into two documents (the original behaviour) severed sentences and even
/// arithmetic equations (`44 + 21 = 65`) across document boundaries, corrupting
/// every downstream measurement; each line is a single coherent unit and must
/// survive the round trip as one.
///
/// Returns `Err` with a specific reason rather than an empty vector, so a missing
/// or malformed corpus is a loud failure instead of a silent zero-token run.
pub fn load_jsonl_corpus(path: &str) -> Result<Vec<String>, String> {
    let raw = std::fs::read_to_string(path).map_err(|e| format!("cannot read {path}: {e}"))?;
    let mut docs = Vec::new();
    for (i, line) in raw.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let v: serde_json::Value = serde_json::from_str(line)
            .map_err(|e| format!("{path} line {}: not valid JSON: {e}", i + 1))?;
        // Keep each JSON line as ONE document. Splitting `prompt` and `response` into
        // separate documents was a correctness bug for sequence tasks: an equation's
        // `=` boundary can straddle the two fields, so a reader that tokenizes each
        // fragment independently sees a different token stream (and a different count of
        // equation boundaries) than the reader that saw the line whole. The caller owns
        // any prompt/response split; the loader's job is only to recover the raw text.
        let mut parts: Vec<&str> = Vec::new();
        for key in ["prompt", "response"] {
            if let Some(s) = v.get(key).and_then(|x| x.as_str()) {
                if !s.is_empty() {
                    parts.push(s);
                }
            }
        }
        if parts.is_empty() {
            continue;
        }
        docs.push(parts.join("\n"));
    }
    if docs.is_empty() {
        return Err(format!("{path}: no `prompt`/`response` text found"));
    }
    Ok(docs)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn corpus() -> Vec<String> {
        vec![
            "the transformer needs training to be useful".to_string(),
            "training the transformer takes the transformer time".to_string(),
            "a tokenizer that learns merges compresses the text".to_string(),
            "the tokenizer compresses text with learned merges".to_string(),
            "learned merges reduce the number of tokens".to_string(),
        ]
    }

    #[test]
    fn untrained_tokenizer_is_byte_level_with_dead_vocabulary() {
        let t = BpeTokenizer::new();
        let m = t.measure(&corpus(), 16000);
        // Untrained: exactly one token per byte, so no compression at all.
        assert_eq!(m.total_tokens, m.total_chars, "untrained must be 1 token/byte");
        assert!((m.compression_ratio - 1.0).abs() < 1e-6, "{}", m.compression_ratio);
        assert!((m.byte_token_rate - 1.0).abs() < 1e-6, "{}", m.byte_token_rate);
        // The dead-vocabulary measurement: ~40 ids used out of 16000 allocated.
        assert!(m.coverage < 0.02, "coverage {} should be tiny", m.coverage);
        assert!(m.roundtrip_lossless());
    }

    #[test]
    fn train_learns_merges_and_compresses() {
        let mut t = BpeTokenizer::new();
        let rep = t.train(&corpus(), 512);
        assert!(rep.merges_learned > 0, "no merges learned");
        assert!(rep.corpus_tokens_after < rep.corpus_tokens_before);
        assert!(rep.compression_gain() > 1.2, "gain {}", rep.compression_gain());
    }

    #[test]
    fn trained_tokenizer_round_trips_losslessly() {
        let mut t = BpeTokenizer::new();
        t.train(&corpus(), 512);
        let m = t.measure(&corpus(), 16000);
        assert!(m.roundtrip_lossless(), "{}/{}", m.roundtrip_ok, m.roundtrip_total);
        assert!(m.compression_ratio > 1.0, "{}", m.compression_ratio);
    }

    #[test]
    fn training_reduces_byte_token_rate() {
        let before = BpeTokenizer::new().measure(&corpus(), 16000).byte_token_rate;
        let mut t = BpeTokenizer::new();
        t.train(&corpus(), 512);
        let after = t.measure(&corpus(), 16000).byte_token_rate;
        assert!(after < before, "byte rate did not drop: {} -> {}", before, after);
    }

    #[test]
    fn training_is_deterministic() {
        let mut a = BpeTokenizer::new();
        let mut b = BpeTokenizer::new();
        a.train(&corpus(), 512);
        b.train(&corpus(), 512);
        assert_eq!(a.merges, b.merges);
        assert_eq!(a.encode("the transformer"), b.encode("the transformer"));
    }

    #[test]
    fn training_stops_when_no_pair_repeats() {
        let mut t = BpeTokenizer::new();
        // Every adjacent pair occurs once, so no merge is justified.
        let rep = t.train(&["abcdefgh".to_string()], 16000);
        assert_eq!(rep.merges_learned, 0);
        assert_eq!(rep.stopped_reason, "no adjacent pair occurs >= 2 times");
    }

    #[test]
    fn save_and_load_preserve_merges() {
        let mut t = BpeTokenizer::new();
        t.train(&corpus(), 512);
        let path = std::env::temp_dir().join("atlas_tok_roundtrip_test.json");
        let p = path.to_string_lossy().to_string();
        t.save(&p).unwrap();
        let loaded = BpeTokenizer::load(&p).unwrap();
        assert_eq!(loaded.merges, t.merges);
        assert_eq!(loaded.encode("the transformer"), t.encode("the transformer"));
        let _ = std::fs::remove_file(&p);
    }

    #[test]
    fn tokenizer_json_is_unsupported_so_bincode_is_used() {
        // Documented limitation, asserted so it cannot regress silently:
        // `merges` is keyed by `(usize, usize)`, which has no JSON object
        // representation. Persistence therefore uses bincode (see `save`).
        let mut t = BpeTokenizer::new();
        t.train(&corpus(), 320);
        assert!(
            serde_json::to_string(&t).is_err(),
            "if this ever succeeds, the serialization format changed"
        );
        // `merges_sorted` is the inspectable alternative, ordered by new id.
        let sorted = t.merges_sorted();
        assert_eq!(sorted.len(), t.merges.len());
        for (i, &(_, _, id)) in sorted.iter().enumerate() {
            assert_eq!(id, FIRST_MERGE_ID + i);
        }
    }

    // ─────────────────────────────────────────────────────────────────────────
    // Phase 1.5 — learn merges on the REAL corpus and size the vocabulary
    // ─────────────────────────────────────────────────────────────────────────

    /// The corpus loader must find real text in the tree, and must say WHY when it
    /// cannot. A silent empty corpus would make every downstream number a lie.
    #[test]
    fn real_corpus_loads_and_missing_files_are_a_loud_error() {
        let docs = load_jsonl_corpus("data/distill_corpus.jsonl")
            .expect("data/distill_corpus.jsonl must exist and parse");
        // ONE JSON line = ONE document (prompt + response joined). The file has 55
        // lines; the old 2-docs-per-line semantics reported 110 here.
        assert!(docs.len() >= 50, "expected >=50 documents, got {}", docs.len());
        assert!(docs.iter().any(|d| d.contains("roses")));

        let err = load_jsonl_corpus("data/definitely_absent.jsonl")
            .err()
            .expect("a missing corpus MUST be an error, not an empty vec");
        assert!(err.contains("cannot read"), "unhelpful error: {err}");
    }

    /// Phase 1.5 conclusion test: learn merges on the real corpus, then derive the
    /// vocabulary the model should allocate.
    ///
    /// `vocab_size` for the model = number of ids the trained tokenizer can emit.
    /// Every id above that is a dead row: dead rows cost `d` parameters each in BOTH
    /// the embedding and the output projection (2·d per dead id) and buy nothing.
    /// This derives the number from the tokenizer instead of guessing it.
    #[test]
    fn learned_vocab_is_sized_to_the_real_corpus() {
        let docs = load_jsonl_corpus("data/distill_corpus.jsonl").expect("corpus");
        let mut t = BpeTokenizer::new();

        // Ask for the full 16,000 the model allocates today; observe where it stops.
        let report = t.train(&docs, 16_000);
        assert!(report.merges_learned > 0, "no merges learned: {report:?}");
        assert_eq!(report.vocab_size, FIRST_MERGE_ID + report.merges_learned);

        // Measure against the learned vocab, not the legacy 16,000 allocation, so
        // `coverage` answers "is any learned id dead?" rather than "is 16,000 dead?".
        let m = t.measure(&docs, report.vocab_size);
        assert!(m.roundtrip_lossless(), "merges broke round-trip: {m:?}");
        assert!(m.compression_ratio > 1.0, "merges did not compress: {m:?}");
        assert!(m.coverage > 0.5, "learned vocab is mostly unused: {m:?}");

        // The saving is real arithmetic, not an estimate.
        let d = 512usize;
        let dead = 16_000usize.saturating_sub(report.vocab_size);
        assert!(2 * dead * d < 16_000 * 2 * d, "sanity: head saving is bounded");
    }

    /// Prints the measured Phase 1.5 numbers. This is the report of record; nothing
    /// here is estimated.
    ///     cargo test --release -- --ignored --nocapture phase_1_5_vocab_report
    #[test]
    #[ignore = "prints the Phase 1.5 vocab report; run explicitly"]
    fn phase_1_5_vocab_report() {
        let path = "data/distill_corpus.jsonl";
        let docs = load_jsonl_corpus(path).expect("corpus");
        let total_chars: usize = docs.iter().map(|d| d.chars().count()).sum();

        println!("\n=== Phase 1.5: corpus ===");
        println!("documents          = {}", docs.len());
        println!("characters         = {total_chars}");

        let mut t = BpeTokenizer::new();
        let before = t.measure(&docs, 16_000);
        println!("\n=== BEFORE (byte-level, model allocates 16,000) ===");
        println!("usable ids         = {} / 16000", before.usable_vocab);
        println!("coverage           = {:.6}", before.coverage);
        println!("compression ratio  = {:.4} chars/token", before.compression_ratio);
        println!("byte-token rate    = {:.4}", before.byte_token_rate);
        println!("tokens/document    = {:.1}", before.tokens_per_document);
        println!("round-trip lossless= {}", before.roundtrip_lossless());

        let report = t.train(&docs, 16_000);
        println!("\n=== TRAINING ===");
        println!("merges learned     = {}", report.merges_learned);
        println!("stopped because    = {}", report.stopped_reason);
        println!(
            "corpus tokens {} -> {} (gain {:.3}x)",
            report.corpus_tokens_before,
            report.corpus_tokens_after,
            report.compression_gain()
        );

        let learned = report.vocab_size;
        let after = t.measure(&docs, learned);
        println!("\n=== AFTER (learned merges, model allocates {learned}) ===");
        println!("usable ids         = {} / {}", after.usable_vocab, learned);
        println!("coverage           = {:.6}", after.coverage);
        println!("compression ratio  = {:.4} chars/token", after.compression_ratio);
        println!("byte-token rate    = {:.4}", after.byte_token_rate);
        println!("tokens/document    = {:.1}", after.tokens_per_document);
        println!("tokens/sentence    = {:.1}", after.tokens_per_sentence);
        println!("round-trip lossless= {}", after.roundtrip_lossless());

        let d = 512usize;
        let dead = 16_000usize.saturating_sub(learned);
        println!("\n=== VOCABULARY RESIZE ===");
        println!("model vocab_size   16000 -> {learned}");
        println!("dead vocab rows eliminated      = {dead}");
        println!("params saved (2*d per dead id)  = {}", 2 * dead * d);
        println!(
            "starting loss ln(vocab) {:.4} -> {:.4}",
            (16_000f64).ln(),
            (learned as f64).ln()
        );

        // Persist so the training driver reuses EXACTLY these merges.
        let out = "data/bpe_merges.bin";
        t.save(out).expect("save tokenizer");
        println!("\nmerges saved to {out}");
    }
}
