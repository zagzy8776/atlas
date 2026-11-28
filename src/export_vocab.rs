//! export_vocab — turn a learned BPE artifact into a plain `id<space>hex` decode
//! table for the generation bridge (Operation "FIRST WORD").
//!
//! WHY: the model samples token IDS, and the only correct way to turn an id back
//! into text is the EXACT tokenizer whose ids the shard was packed with — the one
//! whose `tokenizer_fingerprint` equals the shard header's fingerprint. So this
//! tool prints the fingerprint and the caller must match it before trusting the
//! table. The training engine cannot read bincode, so we export something it can
//! read line by line.
//!
//! USAGE
//!   export_vocab --tokenizer <artifact.bin> --out <vocab.txt>

use atlas_engine::learning::lifecycle::tokenizer_fingerprint;
use atlas_engine::tokenizer::learned_tokenizer_load;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut path = String::new();
    let mut out = String::new();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--tokenizer" => {
                path = args.get(i + 1).cloned().unwrap_or_default();
                i += 2;
            }
            "--out" => {
                out = args.get(i + 1).cloned().unwrap_or_default();
                i += 2;
            }
            "-h" | "--help" => {
                println!("USAGE: export_vocab --tokenizer <artifact.bin> --out <vocab.txt>");
                return;
            }
            other => {
                eprintln!("unknown arg {other}");
                std::process::exit(2);
            }
        }
    }
    if path.is_empty() || out.is_empty() {
        eprintln!("USAGE: export_vocab --tokenizer <artifact.bin> --out <vocab.txt>");
        std::process::exit(2);
    }

    let tok = match learned_tokenizer_load(&path) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("ERROR: cannot load tokenizer {path}: {e}");
            std::process::exit(1);
        }
    };

    let fp = tokenizer_fingerprint(&tok);
    let mut ids: Vec<usize> = tok.vocab.keys().copied().collect();
    ids.sort_unstable();

    // One line per id: `<id> <lowercase-hex-of-bytes>`. Empty pieces print as
    // `<id>` with no hex — a legal, explicitly-empty entry (never guessed bytes).
    let mut s = String::with_capacity(ids.len() * 24);
    for &id in &ids {
        let bytes = &tok.vocab[&id];
        s.push_str(&id.to_string());
        if !bytes.is_empty() {
            s.push(' ');
            for b in bytes {
                s.push_str(&format!("{b:02x}"));
            }
        }
        s.push('\n');
    }

    if let Some(dir) = std::path::Path::new(&out).parent() {
        if !dir.as_os_str().is_empty() {
            let _ = std::fs::create_dir_all(dir);
        }
    }
    if let Err(e) = std::fs::write(&out, s) {
        eprintln!("ERROR: cannot write {out}: {e}");
        std::process::exit(1);
    }

    println!("EXPORT_VOCAB tokenizer {path}");
    println!("EXPORT_VOCAB fingerprint {fp}");
    println!("EXPORT_VOCAB vocab {} merges {}", tok.vocab.len(), tok.merges.len());
    println!("EXPORT_VOCAB max_id {}", ids.last().copied().unwrap_or(0));
    println!("EXPORT_VOCAB table {out}");
    println!("EXPORT_VOCAB_OK");
}
