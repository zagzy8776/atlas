// src/synth_corpus.rs
// STREAM BETA — the binary front-end for `train::synth`.
//
// Emits (train, validation) JSONL pairs. The ARITHMETIC split is the convergence
// gate: train and validation use disjoint operand ranges, so a low validation loss
// cannot be explained by memorisation.
//
// WHY A BINARY AND NOT ONLY A MODULE
// ----------------------------------
// The gate must be runnable from a terminal by whoever is watching the run, and it
// must write files that `pack_shard` and the trainer consume unmodified. A library
// function that only tests can call is not an operational gate.

use atlas_engine::train::synth;

use std::path::Path;

fn usage() -> ! {
    eprintln!(
        "synth_corpus — deterministic synthetic corpora with a HELD-OUT split\n\n\
         USAGE:\n  \
         synth_corpus --kind <arith|repetition|grammar> --train-out <a.jsonl> --val-out <b.jsonl> [options]\n\n\
         OPTIONS:\n  \
         --kind <k>          arith (the gate) | repetition (smoke) | grammar\n  \
         --train-out <path>  training JSONL (required)\n  \
         --val-out <path>    validation JSONL (required)\n  \
         --n-train <n>       training documents (default 4000)\n  \
         --n-val <n>         validation documents (default 400)\n  \
         --max-operand <n>   arith: train range is 1..=n, val is n+1..=2n (default 50)\n  \
         --examples <k>      arith: equations per document (default 8)\n  \
         --depth <d>         grammar: nesting depth (default 4)\n  \
         --motif <s>         repetition: the repeated string (default \"ab\")\n  \
         --repeats <n>       repetition: repeats per document (default 64)\n  \
         --seed <n>          determinism seed (default 7)\n\n\
         EXIT: 0 ok, 2 usage"
    );
    std::process::exit(2)
}

fn arg(args: &[String], name: &str) -> Option<String> {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1))
        .cloned()
}

fn num<T: std::str::FromStr>(args: &[String], name: &str, default: T) -> T {
    arg(args, name)
        .and_then(|s| s.parse::<T>().ok())
        .unwrap_or(default)
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.iter().any(|a| a == "--help" || a == "-h") {
        usage();
    }
    let kind = match arg(&args, "--kind") {
        Some(k) => k,
        None => usage(),
    };
    let train_out = match arg(&args, "--train-out") {
        Some(p) => p,
        None => usage(),
    };
    let val_out = match arg(&args, "--val-out") {
        Some(p) => p,
        None => usage(),
    };
    let n_train: usize = num(&args, "--n-train", 4000);
    let n_val: usize = num(&args, "--n-val", 400);
    let max_operand: u64 = num(&args, "--max-operand", 50);
    let examples: usize = num(&args, "--examples", 8);
    let depth: usize = num(&args, "--depth", 4);
    let repeats: usize = num(&args, "--repeats", 64);
    let seed: u64 = num(&args, "--seed", 7);
    let motif = arg(&args, "--motif").unwrap_or_else(|| "ab".to_string());

    for p in [&train_out, &val_out] {
        if let Some(dir) = Path::new(p).parent() {
            let _ = std::fs::create_dir_all(dir);
        }
    }

    let split = match kind.as_str() {
        "arith" | "arithmetic" => synth::arithmetic(n_train, n_val, max_operand, examples, seed),
        "repetition" | "repeat" => synth::repetition(&motif, repeats, n_train.max(1)),
        "grammar" => synth::grammar(depth, n_train, seed),
        other => {
            eprintln!("ERROR: unknown --kind {other:?}");
            std::process::exit(2);
        }
    };

    match synth::to_jsonl(&split, &train_out, &val_out) {
        Ok((nt, nv)) => {
            let tb = std::fs::metadata(&train_out).map(|m| m.len()).unwrap_or(0);
            let vb = std::fs::metadata(&val_out).map(|m| m.len()).unwrap_or(0);
            println!(
                "  kind: {kind} (seed {seed})\n  \
                 train: {train_out} ({nt} docs, {tb} bytes)\n  \
                 val:   {val_out} ({nv} docs, {vb} bytes)"
            );
            if kind == "arith" || kind == "arithmetic" {
                println!(
                    "  held-out: train operands 1..={max_operand}, val operands {}..={}",
                    max_operand + 1,
                    max_operand * 2
                );
            }
        }
        Err(e) => {
            eprintln!("ERROR: could not write corpus: {e}");
            std::process::exit(1);
        }
    }
}
