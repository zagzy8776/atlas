// src/pack_shard.rs
// STREAM ALPHA — THE FORGE (step 2 of 2): JSONL -> fingerprint-verified .bin shard.
//
// WHY THIS EXISTS
// ---------------
// Training from JSONL re-reads, re-parses and re-tokenizes the same text on every
// run, and the trainer must hold the whole corpus in RAM. A shard is the corpus
// already reduced to `u32` ids behind a header, so the trainer memory-maps it and
// gets a zero-copy `&[u32]` view: no parsing, no copying, bounded memory.
//
// THE FINGERPRINT GATE
// --------------------
// The shard records the tokenizer fingerprint and vocab size that produced it. If
// those disagree with the serving tokenizer, `Shard::open` REFUSES the file —
// otherwise the same ids would silently mean different things and the model would
// be trained on noise while every log line looked healthy.
//
//   1. Learn (or load) the BPE tokenizer on the same corpus.
//   2. Tokenize every document, cross-check each id against the vocabulary.
//   3. Stream the ids to disk with `write_shard_streaming`.
//
// STREAMING, AND WHY THE COUNT IS COMPUTED IN PASS ONE
// ---------------------------------------------------
// A 1 GB shard is 250M ids; holding them to count them defeats the point. So the
// ids are tokenized ONCE into a compact `Vec<u32>` (ids only, no strings — text is
// dropped as each document is consumed), counted there, then streamed to disk in
// chunks. Peak memory is one corpus of `u32`s, never 2x the file.

use atlas_engine::neural_network::BpeTokenizer;
use atlas_engine::tokenizer::load_jsonl_corpus;
use atlas_engine::train::shard::{write_shard_streaming, ShardMeta, VERSION};

use std::io::Write;
use std::path::Path;

fn usage() -> ! {
    eprintln!(
        "pack_shard — JSONL -> .bin token shard\n\n\
         USAGE:\n  \
         pack_shard --corpus <jsonl> --out <shard.bin> [options]\n\n\
         OPTIONS:\n  \
         --corpus <path>     JSONL with `prompt`/`response` fields (required)\n  \
         --out <path>        output shard (required)\n  \
         --vocab <path>      existing tokenizer artifact; if absent, merges are LEARNED\n  \
         --vocab-size <n>    vocabulary to learn (default 16000)\n  \
         --report <path>     write the tokenizer artifact here after learning\n  \
         --max-docs <n>      stop after N documents (0 = all)\n\n\
         EXIT: 0 ok, 1 error, 2 usage"
    );
    std::process::exit(2)
}

fn arg(args: &[String], name: &str) -> Option<String> {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1))
        .cloned()
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.iter().any(|a| a == "--help" || a == "-h") {
        usage();
    }

    let corpus_path = match arg(&args, "--corpus") {
        Some(p) => p,
        None => usage(),
    };
    let out_path = match arg(&args, "--out") {
        Some(p) => p,
        None => usage(),
    };
    let vocab_path = arg(&args, "--vocab");
    let report_path = arg(&args, "--report");
    let vocab_size: usize = arg(&args, "--vocab-size")
        .map(|s| s.parse().unwrap_or(16000))
        .unwrap_or(16000);
    let max_docs: usize = arg(&args, "--max-docs")
        .map(|s| s.parse().unwrap_or(0))
        .unwrap_or(0);
    // Rows the model must allocate. Set from the LOADED tokenizer's real size, and
    // overwritten with the ACHIEVED size when merges are learned (learning can stop
    // early, leaving fewer ids than were requested).
    let mut vocab_alloc: usize = vocab_size.max(256);

    // ── 1. The corpus, through the project's own loader ───────────────────────
    let mut docs = match load_jsonl_corpus(&corpus_path) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("ERROR: {e}");
            std::process::exit(1);
        }
    };
    if max_docs > 0 && docs.len() > max_docs {
        docs.truncate(max_docs);
    }
    if docs.is_empty() {
        eprintln!("ERROR: corpus is empty");
        std::process::exit(1);
    }
    println!("  corpus: {} documents from {corpus_path}", docs.len());

    // ── 2. The tokenizer: load, or LEARN on this corpus ───────────────────────
    // `BpeTokenizer::new()` is byte-level with EMPTY `merges`, so it emits one id
    // per byte and leaves most of the vocabulary dead. Learning here (rather than
    // reusing Phase 1.5's merges learned from a 26 KB corpus) is what makes the
    // fingerprint describe the data it was actually built from.
    let tok: BpeTokenizer = match &vocab_path {
        Some(p) => match atlas_engine::tokenizer::learned_tokenizer_load(p) {
            Ok(t) => {
                println!("  tokenizer: loaded {p} ({} merges)", t.merges.len());
                // The loaded artifact's REAL size wins over --vocab-size: a stale
                // flag must not be able to describe a vocabulary that isn't there.
                vocab_alloc = t.vocab.len().max(256);
                t
            }
            Err(e) => {
                eprintln!("ERROR: cannot load tokenizer {p}: {e}");
                std::process::exit(1);
            }
        },
        None => {
            let mut t = BpeTokenizer::new();
            println!("  tokenizer: learning up to {vocab_size} tokens ...");
            // `train` lives in the tokenizer module (it owns the merge-learning
            // algorithm); it mutates the tokenizer in place and reports what it did.
            let rep = t.train(&docs, vocab_size);
            println!(
                "  tokenizer: {} merges, vocab {}, {} -> {} tokens (gain {:.2}x), {}",
                rep.merges_learned,
                rep.vocab_size,
                rep.corpus_tokens_before,
                rep.corpus_tokens_after,
                rep.compression_gain(),
                rep.stopped_reason
            );
            // The ACHIEVED vocabulary can be smaller than requested: learning stops
            // when no adjacent pair occurs twice. The model must allocate rows for
            // the vocabulary that EXISTS, so this value — not the requested target —
            // is what gets recorded in the shard. Phase 1.5 does the same thing:
            // `let learned = report.vocab_size;` then resizes the model to it.
            vocab_alloc = rep.vocab_size.max(256);
            if let Some(rp) = &report_path {
                if let Some(dir) = Path::new(rp).parent() {
                    let _ = std::fs::create_dir_all(dir);
                }
                match t.save(rp) {
                    Ok(()) => println!("  tokenizer: artifact -> {rp}"),
                    Err(e) => eprintln!("  WARN: could not save artifact: {e}"),
                }
            }
            t
        }
    };

    // ── 3. The fingerprint: the gate the trainer will enforce ─────────────────
    let fingerprint = atlas_engine::learning::lifecycle::tokenizer_fingerprint(&tok);
    println!("  fingerprint: {fingerprint} (vocab {vocab_alloc})");

    // ── 4. Tokenize, validating EVERY id ──────────────────────────────────────
    // An id >= vocab_size would index past the embedding matrix. Catching it here
    // names the offending document; letting it through surfaces later as an
    // out-of-bounds panic deep inside the forward pass.
    let mut ids: Vec<u32> = Vec::new();
    for (i, d) in docs.iter().enumerate() {
        for t in tok.encode(d) {
            if t as usize >= vocab_alloc {
                eprintln!(
                    "ERROR: document {i} produced token id {t} >= vocab_size {vocab_alloc}"
                );
                std::process::exit(1);
            }
            ids.push(t as u32);
        }
    }
    let token_count = ids.len() as u64;
    let total_chars: usize = docs.iter().map(|d| d.len()).sum();
    println!(
        "  tokens: {token_count} ({:.2} chars/token over {} docs)",
        total_chars as f64 / token_count.max(1) as f64,
        docs.len()
    );

    // ── 5. Stream to disk ─────────────────────────────────────────────────────
    if let Some(dir) = Path::new(&out_path).parent() {
        let _ = std::fs::create_dir_all(dir);
    }
    let meta = ShardMeta {
        version: VERSION,
        vocab_size: vocab_alloc as u32,
        fingerprint: fingerprint.clone(),
        token_count,
    };
    match write_shard_streaming(&out_path, &meta, ids.iter().copied()) {
        Ok(written) => {
            let bytes = std::fs::metadata(&out_path).map(|m| m.len()).unwrap_or(0);
            println!(
                "  shard: {out_path} ({bytes} bytes, {} tokens, vocab {})\n  \
                 REOPEN WITH: vocab_size={} fingerprint={}",
                written.token_count,
                written.vocab_size,
                written.vocab_size,
                written.fingerprint
            );
        }
        Err(e) => {
            eprintln!("ERROR: write failed: {e}");
            std::process::exit(1);
        }
    }
    let _ = std::io::stdout().flush();
}
