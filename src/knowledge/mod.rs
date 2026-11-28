// src/knowledge/mod.rs
// The Knowledge Index (SPEC-v14): ATLAS's own corpus, queryable.
//
// The 100M+ token corpus that trained the model is NOT queryable — memory
// retrieval covers only conversation records, so anything ATLAS read but did
// not experience is unreachable. This module closes that gap with a BM25
// inverted index held in-process.
//
// WHY BM25 AND NOT EMBEDDINGS: the serving model cannot encode documents (the
// 64-dim pgvector store is sized for short memory records, not passages), and a
// lexical index needs no model at all — it is inspectable, reproducible, and
// costs nothing at query time. `MemoryRetriever` answers "what did ATLAS
// experience?"; this answers "what is written down?".
//
// Persistence is one bincode snapshot (`data/knowledge/index.bin`) loaded at
// boot. A missing or corrupt snapshot degrades to an empty index, never a
// failed boot: the index is rebuildable by re-ingesting, the weights are not.

use std::collections::{HashMap, HashSet};
use std::path::Path;

use serde::{Deserialize, Serialize};

/// Hard cap on indexed passages. ~800-char passages at 200k ≈ 160 MB of text
/// and a snapshot of roughly the same size — large enough for a serious local
/// corpus, small enough that a runaway ingest cannot fill the disk.
pub const MAX_PASSAGES: usize = 200_000;

/// Target chunk size in characters (~1-2 paragraphs). Chunks are the unit of
/// retrieval: big enough to carry context, small enough that BM25's term
/// statistics stay focused.
const CHUNK_CHARS: usize = 800;
/// Chunks below this are noise (a heading, a stray line) and are dropped.
const MIN_CHUNK_CHARS: usize = 40;

/// BM25 parameters (standard Okapi defaults).
const K1: f32 = 1.2;
const B: f32 = 0.75;

/// The most frequent English function words. BM25's idf already down-weights
/// common terms; this list only keeps them out of the postings entirely.
const STOPWORDS: [&str; 36] = [
    "a", "an", "the", "and", "or", "but", "if", "then", "of", "to", "in", "on", "at", "for", "is",
    "are", "was", "were", "be", "been", "it", "its", "this", "that", "these", "those", "as",
    "with", "by", "from", "not", "no", "do", "does", "did", "so",
];

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Passage {
    pub id: u32,
    /// Where the passage came from (relative file path, or caller-supplied name).
    pub source: String,
    pub text: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct ScoredPassage {
    pub id: u32,
    pub source: String,
    pub text: String,
    pub score: f32,
}

#[derive(Debug, Default, Serialize, Deserialize)]
pub struct KnowledgeIndex {
    passages: Vec<Passage>,
    /// term → [(passage index, term frequency in that passage)]
    postings: HashMap<String, Vec<(u32, u32)>>,
    /// Token count per passage (BM25 length normalisation).
    lengths: Vec<u32>,
    avg_len: f32,
    /// FNV-1a64 of every stored passage's normalised text — the dedupe set.
    seen: HashSet<u64>,
}

impl KnowledgeIndex {
    pub fn new() -> Self {
        Self::default()
    }

    /// Load a snapshot. `Err` names the reason (missing vs corrupt) so the
    /// caller can log the difference.
    pub fn load(path: &str) -> Result<Self, String> {
        let bytes =
            std::fs::read(path).map_err(|e| format!("cannot read {path}: {e}"))?;
        bincode::deserialize(&bytes).map_err(|e| format!("{path}: corrupt snapshot: {e}"))
    }

    pub fn save(&self, path: &str) -> Result<(), String> {
        if let Some(parent) = Path::new(path).parent() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("cannot create {}: {e}", parent.display()))?;
        }
        let bytes = bincode::serialize(self).map_err(|e| format!("serialise failed: {e}"))?;
        std::fs::write(path, bytes).map_err(|e| format!("cannot write {path}: {e}"))
    }

    /// (passages, distinct terms).
    pub fn stats(&self) -> (usize, usize) {
        (self.passages.len(), self.postings.len())
    }

    pub fn capacity(&self) -> usize {
        MAX_PASSAGES
    }

    /// Index one document, split into sentence-boundary chunks. Returns how
    /// many passages were ADDED (dedupe drops exact repeats).
    pub fn ingest_text(&mut self, source: &str, text: &str) -> usize {
        self.ingest_text_capped(source, text, MAX_PASSAGES)
    }

    fn ingest_text_capped(&mut self, source: &str, text: &str, cap: usize) -> usize {
        let mut added = 0;
        for chunk in chunk_sentences(text, CHUNK_CHARS) {
            if chunk.chars().count() < MIN_CHUNK_CHARS {
                continue;
            }
            if self.passages.len() >= cap {
                break;
            }
            let key = fnv1a64(normalize_for_dedupe(&chunk).as_bytes());
            if !self.seen.insert(key) {
                continue;
            }
            self.add_passage(source, &chunk);
            added += 1;
        }
        added
    }

    fn add_passage(&mut self, source: &str, text: &str) {
        let idx = self.passages.len() as u32;
        let toks = Self::tokenize(text);
        let mut tf: HashMap<&str, u32> = HashMap::new();
        for t in &toks {
            *tf.entry(t).or_insert(0) += 1;
        }
        for (t, c) in tf {
            self.postings.entry(t.to_string()).or_default().push((idx, c));
        }
        self.lengths.push(toks.len() as u32);
        let total: u64 = self.lengths.iter().map(|&l| l as u64).sum();
        self.avg_len = total as f32 / self.lengths.len() as f32;
        self.passages.push(Passage {
            id: idx,
            source: source.to_string(),
            text: text.to_string(),
        });
    }

    /// Walk a directory and index every .txt/.md/.jsonl file. Returns
    /// (files indexed, passages added). A malformed JSONL line is a LOUD error —
    /// silent partial ingestion would make the index unreproducible.
    ///
    /// JSONL follows the packer convention (`load_jsonl_corpus`): one line is
    /// ONE document; `prompt` + `response` (and a bare `text`) are joined with a
    /// newline, never split — splitting severs sentences at field boundaries.
    pub fn ingest_dir(&mut self, dir: &str) -> Result<(usize, usize), String> {
        let root = Path::new(dir);
        if !root.is_dir() {
            return Err(format!("{dir} is not a directory"));
        }
        let mut files = 0usize;
        let before = self.passages.len();
        walk_and_ingest(root, root, self, &mut files)?;
        Ok((files, self.passages.len() - before))
    }

    pub fn search(&self, query: &str, k: usize) -> Vec<ScoredPassage> {
        let terms = Self::tokenize(query);
        if terms.is_empty() || self.passages.is_empty() {
            return Vec::new();
        }
        let n = self.passages.len() as f32;
        let mut scores: HashMap<u32, f32> = HashMap::new();
        for term in terms {
            let Some(postings) = self.postings.get(&term) else {
                continue;
            };
            let df = postings.len() as f32;
            // Lucene-style idf: always positive, unlike the raw Okapi formula
            // which can go negative for terms in more than half the corpus.
            let idf = (1.0 + (n - df + 0.5) / (df + 0.5)).ln();
            for &(idx, tf) in postings {
                let len = self.lengths[idx as usize] as f32;
                let tf_component = (tf as f32 * (K1 + 1.0))
                    / (tf as f32 + K1 * (1.0 - B + B * len / self.avg_len.max(1.0)));
                *scores.entry(idx).or_insert(0.0) += idf * tf_component;
            }
        }
        let mut scored: Vec<ScoredPassage> = scores
            .into_iter()
            .map(|(idx, score)| {
                let p = &self.passages[idx as usize];
                ScoredPassage {
                    id: p.id,
                    source: p.source.clone(),
                    text: p.text.clone(),
                    score,
                }
            })
            .collect();
        scored.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        scored.truncate(k);
        scored
    }

    /// Lowercase alphanumeric tokens; stopwords and 1-char fragments dropped.
    pub fn tokenize(text: &str) -> Vec<String> {
        text.to_lowercase()
            .split(|c: char| !c.is_alphanumeric())
            .filter(|t| {
                let t = t.trim();
                t.len() >= 2 && t.len() <= 24 && !STOPWORDS.contains(&t)
            })
            .map(|t| t.to_string())
            .collect()
    }
}

fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

fn normalize_for_dedupe(text: &str) -> String {
    text.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase()
}

/// Split at sentence-ish ends (`. ! ?` and newlines) — chunking is a retrieval
/// concern, not a grammar claim, so decimals like "3.5" splitting early is
/// accepted noise.
fn split_sentences(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut prev_alnum = false;
    for c in text.chars() {
        cur.push(c);
        if matches!(c, '.' | '!' | '?' | '\n') && prev_alnum {
            out.push(std::mem::take(&mut cur));
            prev_alnum = false;
        } else {
            prev_alnum = c.is_alphanumeric();
        }
    }
    if !cur.trim().is_empty() {
        out.push(cur);
    }
    out
}

fn hard_split(sentence: &str, max_chars: usize) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    for word in sentence.split_whitespace() {
        // A single token longer than the budget (a URL, a base64 blob) is split
        // by characters rather than emitted as one over-budget chunk.
        if word.chars().count() > max_chars {
            if !cur.is_empty() {
                out.push(std::mem::take(&mut cur));
            }
            let mut piece = String::new();
            for c in word.chars() {
                piece.push(c);
                if piece.chars().count() == max_chars {
                    out.push(std::mem::take(&mut piece));
                }
            }
            if !piece.is_empty() {
                cur = piece;
            }
            continue;
        }
        if !cur.is_empty() && cur.chars().count() + word.chars().count() + 1 > max_chars {
            out.push(std::mem::take(&mut cur));
        }
        if !cur.is_empty() {
            cur.push(' ');
        }
        cur.push_str(word);
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

/// Pack sentences into chunks of at most `max_chars`. One oversized sentence is
/// hard-split on whitespace rather than dropped.
pub fn chunk_sentences(text: &str, max_chars: usize) -> Vec<String> {
    let mut chunks = Vec::new();
    let mut cur = String::new();
    for sentence in split_sentences(text) {
        let s = sentence.trim();
        if s.is_empty() {
            continue;
        }
        if cur.chars().count() + s.chars().count() + 1 <= max_chars {
            if !cur.is_empty() {
                cur.push(' ');
            }
            cur.push_str(s);
        } else {
            if !cur.is_empty() {
                chunks.push(std::mem::take(&mut cur));
            }
            if s.chars().count() > max_chars {
                chunks.extend(hard_split(s, max_chars));
            } else {
                cur.push_str(s);
            }
        }
    }
    if !cur.is_empty() {
        chunks.push(cur);
    }
    chunks
}

fn walk_and_ingest(
    root: &Path,
    dir: &Path,
    idx: &mut KnowledgeIndex,
    files: &mut usize,
) -> Result<(), String> {
    let entries =
        std::fs::read_dir(dir).map_err(|e| format!("cannot read {}: {e}", dir.display()))?;
    for entry in entries {
        let entry = entry.map_err(|e| format!("readdir: {e}"))?;
        let path = entry.path();
        if path.is_dir() {
            walk_and_ingest(root, &path, idx, files)?;
            continue;
        }
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let rel = path
            .strip_prefix(root)
            .unwrap_or(&path)
            .to_string_lossy()
            .to_string();
        match ext.as_str() {
            "txt" | "md" => {
                let text = std::fs::read_to_string(&path)
                    .map_err(|e| format!("cannot read {rel}: {e}"))?;
                *files += 1;
                idx.ingest_text(&rel, &text);
            }
            "jsonl" => {
                let raw =
                    std::fs::read_to_string(&path).map_err(|e| format!("cannot read {rel}: {e}"))?;
                *files += 1;
                for (i, line) in raw.lines().enumerate() {
                    let line = line.trim();
                    if line.is_empty() {
                        continue;
                    }
                    let v: serde_json::Value = serde_json::from_str(line)
                        .map_err(|e| format!("{rel} line {}: not valid JSON: {e}", i + 1))?;
                    let mut parts: Vec<&str> = Vec::new();
                    for key in ["prompt", "response", "text"] {
                        if let Some(s) = v.get(key).and_then(|x| x.as_str()) {
                            if !s.trim().is_empty() {
                                parts.push(s);
                            }
                        }
                    }
                    if parts.is_empty() {
                        continue;
                    }
                    idx.ingest_text(&format!("{rel}:{i}"), &parts.join("\n"));
                }
            }
            _ => {}
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(tag: &str) -> std::path::PathBuf {
        let d = std::env::temp_dir().join(format!(
            "atlas_knowledge_{}_{}",
            tag,
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn tokenize_lowercases_and_drops_noise() {
        let toks = KnowledgeIndex::tokenize("Hello, World! It's ATLAS-2. The cat.");
        assert!(toks.contains(&"hello".to_string()));
        assert!(toks.contains(&"world".to_string()));
        assert!(toks.contains(&"atlas".to_string()));
        assert!(!toks.contains(&"the".to_string())); // stopword
        assert!(!toks.contains(&"2".to_string())); // 1-char
        assert!(!toks.contains(&"s".to_string()));
    }

    #[test]
    fn bm25_ranks_the_relevant_document_first() {
        let mut idx = KnowledgeIndex::new();
        idx.ingest_text("d1", "Rust gives memory safety without garbage collection. Ownership is the core idea.");
        idx.ingest_text("d2", "Python is a scripting language favoured for data work and machine learning pipelines.");
        idx.ingest_text("d3", "Rust ownership rules make rust programs memory safe. Rust compiles to native code. Rust is fast.");
        let hits = idx.search("rust memory", 3);
        assert!(!hits.is_empty());
        assert_eq!(hits[0].source, "d3", "highest term frequency + shorter doc wins");
        assert_eq!(hits[1].source, "d1");
        let misses = idx.search("kubernetes orchestration", 3);
        assert!(misses.is_empty(), "no term overlap -> no hits");
    }

    #[test]
    fn chunking_respects_budget_and_keeps_sentences_whole() {
        let s1 = "The first sentence is deliberately long with several words in it.".repeat(3);
        let s2 = "Second sentence follows a full stop.".repeat(3);
        let s3 = "Third sentence ends the document.";
        let text = format!("{s1} {s2} {s3}");
        let chunks = chunk_sentences(&text, 300);
        assert!(chunks.len() >= 2);
        for c in &chunks {
            assert!(c.chars().count() <= 300 + 1, "chunk over budget: {}", c.chars().count());
        }
        assert!(chunks[0].ends_with('.'), "sentences are not cut mid-way");
        let rejoined = chunks.join(" ");
        assert!(rejoined.contains("Third sentence ends the document."));
    }

    #[test]
    fn oversized_sentence_is_hard_split_not_dropped() {
        let word = "authorization";
        let text = word.repeat(200); // no spaces, no sentence ends
        let chunks = chunk_sentences(&text, 100);
        assert!(chunks.len() > 1);
        assert!(chunks.iter().all(|c| c.chars().count() <= 100));
    }

    #[test]
    fn dedupe_drops_exact_repeats() {
        let mut idx = KnowledgeIndex::new();
        let text = "Atlas stores what it reads in a queryable index. The index is rebuilt by re-ingesting the corpus.";
        assert_eq!(idx.ingest_text("a", text), 1);
        assert_eq!(idx.ingest_text("b", text), 0);
        assert_eq!(idx.ingest_text("c", "   Atlas stores what it reads in a queryable index. The index is rebuilt by re-ingesting the corpus.  "), 0);
        assert_eq!(idx.passages.len(), 1);
        assert_eq!(idx.passages[0].source, "a");
    }

    #[test]
    fn save_load_roundtrip_preserves_search() {
        let dir = temp_dir("roundtrip");
        let path = dir.join("index.bin");
        let mut idx = KnowledgeIndex::new();
        idx.ingest_text("doc.md", "The transformer was trained on a dialogue corpus. Validation measures the held-out window.");
        idx.save(path.to_str().unwrap()).unwrap();

        let loaded = KnowledgeIndex::load(path.to_str().unwrap()).unwrap();
        let a = idx.search("validation window", 1);
        let b = loaded.search("validation window", 1);
        assert_eq!(a.len(), b.len());
        assert_eq!(a[0].source, b[0].source);
        assert_eq!(a[0].text, b[0].text);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn load_reports_missing_file_as_error() {
        let err = KnowledgeIndex::load("Z:/definitely/not/here/index.bin").unwrap_err();
        assert!(err.contains("cannot read"));
    }

    #[test]
    fn passage_cap_stops_ingestion() {
        let mut idx = KnowledgeIndex::new();
        let mut added = 0;
        for i in 0..10 {
            added += idx.ingest_text_capped(
                "cap",
                &format!("Passage number {} talks about subject {} in detail today.", i, i),
                3,
            );
        }
        assert_eq!(added, 3);
        assert_eq!(idx.passages.len(), 3);
    }

    #[test]
    fn jsonl_prompt_and_response_stay_one_document() {
        let dir = temp_dir("jsonl");
        let file = dir.join("corpus.jsonl");
        std::fs::write(
            &file,
            "{\"prompt\": \"What powers the rover?\", \"response\": \"A lithium battery feeds the drive motors.\"}\n{\"prompt\": \"Unrelated note\", \"response\": \"\"}\n",
        )
        .unwrap();
        let mut idx = KnowledgeIndex::new();
        let (files, added) = idx.ingest_dir(dir.to_str().unwrap()).unwrap();
        assert_eq!(files, 1);
        // "Unrelated note" (14 chars) is dropped by the noise floor, not counted.
        assert_eq!(added, 1);
        let hits = idx.search("lithium battery", 2);
        assert_eq!(hits.len(), 1);
        assert!(hits[0].text.contains("What powers the rover?"), "prompt and response joined");
        assert!(hits[0].source.starts_with("corpus.jsonl:"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn malformed_jsonl_is_a_loud_error() {
        let dir = temp_dir("badjson");
        std::fs::write(dir.join("corpus.jsonl"), "{\"prompt\": \"fine\"}\nnot json\n").unwrap();
        let mut idx = KnowledgeIndex::new();
        let err = idx.ingest_dir(dir.to_str().unwrap()).unwrap_err();
        assert!(err.contains("not valid JSON"));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
