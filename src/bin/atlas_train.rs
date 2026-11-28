// src/bin/atlas_train.rs
// STREAM GAMMA — THE IGNITION.
//
// The driver (`train::driver::run`) trains on `Vec<(String, String)>` documents
// held in RAM. That is correct and testable, but it is not something an operator
// can point at a 1GB shard. This binary is the ignition: it takes a config, a
// vocabulary and a shard, and runs The Descent.
//
// ── THE THREE SACRED CHECKS ───────────────────────────────────────────────────
// All three run BEFORE a single gradient step. Each of them fails SILENTLY if
// omitted — the run looks perfectly healthy while training on nonsense:
//
//   1. VOCABULARY CHECK — the shard's vocab_size must equal the tokenizer's
//      allocated vocabulary. Ids are indices into the embedding matrix; off by one
//      and the last row is never touched or the first is read out of range.
//
//   2. FINGERPRINT CHECK — the shard's fingerprint must equal
//      `tokenizer_fingerprint(vocab)`. If identical ids mean different byte
//      strings, the model learns noise and the loss still falls, because it is
//      learning *something* consistently. This is the check that catches it.
//
//   3. MODEL ALIGNMENT — `TransformerWeights::new` builds a byte-level tokenizer
//      (`merges` empty) regardless of the tokenizer we loaded. Training a
//      byte-level embedding table on BPE ids is exactly the corruption above, so
//      the learned tokenizer is ASSIGNED onto the model before any step, and the
//      config's vocab_size is taken FROM the tokenizer rather than typed in.

use atlas_engine::neural_network::{BpeTokenizer, TransformerWeights};
use atlas_engine::tokenizer::{learned_tokenizer_load, load_jsonl_corpus};
use atlas_engine::train::driver::{run, run_tokens, Checkpoint, TrainRunConfig};
use atlas_engine::train::shard::Shard;

use std::path::Path;
use std::time::Instant;

fn usage() -> ! {
    eprintln!(
        "atlas_train — The Descent. Train ATLAS from a token shard.\n\n\
         USAGE:\n  \
         atlas_train --shard <shard.bin> --vocab <tokenizer.bin> [options]\n  \
         atlas_train --corpus <jsonl>    --vocab <tokenizer.bin> [options]\n\n\
         REQUIRED:\n  \
         --vocab <path>      tokenizer artifact (BpeTokenizer::save output)\n  \
         one of:\n  \
         --shard <path>      fingerprint-verified token shard (preferred)\n  \
         --corpus <path>     JSONL corpus, tokenized in-process (small corpora only)\n\n\
         OPTIONS:\n  \
         --steps <n>         total steps (default 5000)\n  \
         --lr <f>            learning rate (default 3e-4)\n  \
         --layers <n>        transformer layers (default 12)\n  \
         --embed <n>         embedding width (default 512)\n  \
         --hidden <n>        FFN width (default 2048)\n  \
         --heads <n>         attention heads (default 8)\n  \
         --seq <n>           sequence length (default 256)\n  \
         --batch <n>         batch size (default 4)\n  \
         --beta2 <f>         AdamW second moment (default 0.98, the pretraining value)\n  \
         --wd <f>            weight decay (default 0.1)\n  \
         --clip <f>          gradient clip (default 1.0)\n  \
         --warmup <n>        warmup steps (default 1000)\n  \
         --eval-every <n>    validation + checkpoint interval (default 100)\n  \
         --val-frac <f>      held-out fraction (default 0.1)\n  \
         --seed <n>          RNG seed (default 7)\n  \
         --checkpoint <path> checkpoint file (default checkpoints/descent.bin)\n  \
         --curve-out <path>  write the loss curve + the entropy-floor gate as JSON\n  \
         CALIBRATION (synthetic gate):\n  \
         --max-operand <n>   arith: train operands 1..=n (default 50; val is n+1..=2n)\n  \
         --examples-per-doc <k>  arith: equations per document (default 8)\n  \
         --threshold <f>     certification band as a multiple of the floor (default 1.1)\n  \
         (the floor = 2ln(max-operand)/T̄, with T̄ measured from your corpus)\n  \
         --floor-only        print the entropy floor and the pre-run check, then exit\n  \
         --tiny              a 2-layer smoke config, for verifying the pipeline\n  \
         --check             run the three gates and exit WITHOUT training\n\n\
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

fn num<T: std::str::FromStr>(args: &[String], name: &str, default: T) -> T {
    arg(args, name)
        .and_then(|s| s.parse::<T>().ok())
        .unwrap_or(default)
}

/// MEASURE the mean tokens per equation from a raw token-id stream. This is the
/// denominator of the causal entropy floor, and it is measured — not guessed — because
/// only the tokenizer that produced these ids knows how it split `12 + 7 = 19`.
///
/// The floor's numerator is `2·ln(n)`: the two uniform operands carry ALL the entropy,
/// while the sum `a+b` and the `|` separators are deterministic given context the model
/// has already read. Dividing by the measured tokens-per-equation turns that per-
/// equation figure into the per-token floor a training run is compared against.
///
/// An `=` is identified by DECODING its id back to bytes and looking for the `=` byte —
/// robust to BPE merges, so a merged token like `= 19` still counts as an equation
/// boundary. Returns `(tokens_per_equation, total_tokens, total_equations)`; when no `=`
/// is present the corpus is not the arithmetic task, so the sentinel `0.0` makes
/// `per_token_entropy_floor` return `0` rather than a confidently-wrong number.
fn measure_tbar_from_ids(tok: &BpeTokenizer, ids: &[usize]) -> (f64, usize, usize) {
    let total_tokens = ids.len();
    // Count equation boundaries on the DECODED document, not per-id. Under BPE the
    // `=` is almost never a standalone token — it is absorbed into a multi-byte token
    // like `" = 65"`, so a per-id `decode(&[id]).contains('=')` scan sees zero
    // boundaries and reports T̄ = 0 for a corpus full of equations. Decoding the whole
    // id sequence and counting `=` in the reconstructed text is the only robust way.
    let text = tok.decode(ids);
    let total_eqs = text.matches('=').count();
    if total_eqs == 0 {
        (0.0, total_tokens, 0)
    } else {
        (total_tokens as f64 / total_eqs as f64, total_tokens, total_eqs)
    }
}

/// Encode each document and measure [`measure_tbar_from_ids`] over the concatenation.
/// Used on the `--corpus` path, where we have text but no pre-packed shard.
fn measure_tokens_per_equation(
    tok: &BpeTokenizer,
    docs: &[(String, String)],
) -> (f64, usize, usize) {
    let mut all: Vec<usize> = Vec::new();
    // The tuple is `(text, source)` — the SAME convention `driver::run` uses (see
    // `Corpus::build(raw, ...)`). Getting this backwards encodes the source TAG
    // ("corpus" = 6 characters, zero `=`) instead of the document, which silently
    // reports T̄ = 6 and an equation count of 0 for a corpus full of equations.
    for (text, _source) in docs {
        all.extend(tok.encode(text));
    }
    measure_tbar_from_ids(tok, &all)
}

fn flag(args: &[String], name: &str) -> bool {
    args.iter().any(|a| a == name)
}

/// Calibration parameters, carried together because they are only meaningful
/// together: the floor is a property of BOTH the operand range and the share of
/// unpredictable tokens in a document.
///
/// These are operator inputs rather than constants because the gate must be
/// re-derivable after the generator changes. A hard-coded floor would silently
/// become a lie the moment `SEP` or `examples_per_doc` changed.
struct GateArgs {
    max_operand: u64,
    examples_per_doc: usize,
    /// MEASURED mean tokens per equation under the run's own tokenizer, not a guess.
    ///
    /// This is the denominator of the entropy floor. The numerator `2·ln(n)` is fixed
    /// by the chain rule — the two uniform operands carry all the surprise — but only
    /// the tokenizer knows how it split `12 + 7 = 19` into ids, so T̄ is measured from
    /// the loaded corpus/shard at run time. `measure_tokens_per_equation` returns 0.0
    /// when the corpus contains no `=` (i.e. it is not the arithmetic task), which
    /// makes `per_token_entropy_floor` return 0 and the gate refuse to certify.
    tokens_per_equation: f64,
    /// Certification band. The run is certified when
    /// `final_val_loss <= entropy_floor_token * threshold_ratio`.
    threshold_ratio: f64,
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() || args.iter().any(|a| a == "--help" || a == "-h") {
        usage();
    }

    // ── The vocabulary. Everything else is derived from it. ───────────────────
    let vocab_path = match arg(&args, "--vocab") {
        Some(p) => p,
        None => {
            eprintln!("ERROR: --vocab is required (the fingerprint check needs it)");
            usage();
        }
    };
    let tok: BpeTokenizer = match learned_tokenizer_load(&vocab_path) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("ERROR: cannot load vocabulary {vocab_path}: {e}");
            std::process::exit(1);
        }
    };
    let expect_fp = atlas_engine::learning::lifecycle::tokenizer_fingerprint(&tok);
    let vocab_size = tok.vocab.len();
    println!("  vocab: {vocab_path}");
    println!("  vocab: {} merges, {} tokens, fingerprint {expect_fp}", tok.merges.len(), vocab_size);

    // ── The config. `vocab_size` comes FROM the tokenizer, never from a flag. ──
    let mut cfg = if flag(&args, "--tiny") {
        TrainRunConfig {
            vocab_size,
            embed_dim: 32,
            hidden_dim: 64,
            seq_len: 16,
            num_layers: 2,
            num_heads: 4,
            batch_size: 4,
            steps: num(&args, "--steps", 300),
            lr: num(&args, "--lr", 0.03f32),
            beta2: num(&args, "--beta2", 0.98f32),
            warmup_steps: num(&args, "--warmup", 5u32),
            total_steps: num(&args, "--steps", 300u32),
            weight_decay: num(&args, "--wd", 0.1f32),
            grad_clip: num(&args, "--clip", 1.0f32),
            val_frac: num(&args, "--val-frac", 0.2f32),
            seed: num(&args, "--seed", 7u64),
            eval_every: num(&args, "--eval-every", 50usize),
            val_windows: num(&args, "--val-windows", 0usize),
            checkpoint_path: arg(&args, "--checkpoint")
                .unwrap_or_else(|| "checkpoints/tiny.bin".to_string()),
        }
    } else {
        let steps: usize = num(&args, "--steps", 5000);
        let mut c = TrainRunConfig::descent(vocab_size, num(&args, "--lr", 3e-4f32), steps);
        c.num_layers = num(&args, "--layers", 12);
        c.embed_dim = num(&args, "--embed", 512);
        c.hidden_dim = num(&args, "--hidden", 2048);
        c.num_heads = num(&args, "--heads", 8);
        c.seq_len = num(&args, "--seq", 256);
        c.batch_size = num(&args, "--batch", 4);
        c.beta2 = num(&args, "--beta2", 0.98f32);
        c.weight_decay = num(&args, "--wd", 0.1f32);
        c.grad_clip = num(&args, "--clip", 1.0f32);
        c.warmup_steps = num(&args, "--warmup", 1000u32);
        c.eval_every = num(&args, "--eval-every", 2000usize);
        c.val_windows = num(&args, "--val-windows", 512usize);
        c.val_frac = num(&args, "--val-frac", 0.1f32);
        c.seed = num(&args, "--seed", 7u64);
        c.total_steps = steps.max(c.warmup_steps as usize) as u32;
        if let Some(p) = arg(&args, "--checkpoint") {
            c.checkpoint_path = p;
        }
        c
    };
    // Head dim must divide evenly or the attention head slicing is wrong.
    if cfg.embed_dim % cfg.num_heads != 0 {
        eprintln!(
            "ERROR: embed_dim {} is not divisible by num_heads {}",
            cfg.embed_dim, cfg.num_heads
        );
        std::process::exit(1);
    }
    // β₂ outside (0,1) would make AdamW panic mid-run; refuse it up front.
    if !(cfg.beta2 > 0.0 && cfg.beta2 < 1.0) {
        eprintln!("ERROR: --beta2 {} must be in (0,1)", cfg.beta2);
        std::process::exit(1);
    }
    println!(
        "  config: {} layers, d={}, ffn={}, {} heads, seq {}, batch {}",
        cfg.num_layers, cfg.embed_dim, cfg.hidden_dim, cfg.num_heads, cfg.seq_len, cfg.batch_size
    );
    println!(
        "  config: {} steps, lr {:e}, beta2 {}, wd {}, params {}",
        cfg.steps,
        cfg.lr,
        cfg.beta2,
        cfg.weight_decay,
        cfg.param_count()
    );

    // ── Load the fuel: shard (preferred) or corpus ────────────────────────────
    // `Shard::open` performs gates 1 and 2 itself and REFUSES a mismatch, so a
    // shard built against a different tokenizer cannot be trained on even by
    // accident. Those refusals are printed with the actual vs expected values.
    let mut raw: Vec<(String, String)> = Vec::new();
    let mut shard_tokens: Option<Vec<u32>> = None;

    if let Some(path) = arg(&args, "--shard") {
        println!("  shard: opening {path}");
        match Shard::open(&path, cfg.vocab_size as u32, &expect_fp) {
            Ok(s) => {
                let m = s.meta();
                println!(
                    "  shard: OK — {} tokens, vocab {}, fingerprint {}",
                    m.token_count, m.vocab_size, m.fingerprint
                );
                println!(
                    "  shard: {} segments of seq_len {}",
                    s.tokens().len() / cfg.seq_len.max(2),
                    cfg.seq_len
                );
                shard_tokens = Some(s.tokens().to_vec());
            }
            Err(e) => {
                eprintln!("  FATAL: shard rejected by the fingerprint/vocab gate: {e}");
                eprintln!("  expected vocab {} fingerprint {}", cfg.vocab_size, expect_fp);
                std::process::exit(1);
            }
        }
    } else if let Some(path) = arg(&args, "--corpus") {
        println!("  corpus: loading {path}");
        raw = match load_jsonl_corpus(&path) {
            Ok(d) => d,
            Err(e) => {
                eprintln!("ERROR: {e}");
                std::process::exit(1);
            }
        }
        .into_iter()
        .map(|d| (d, "corpus".to_string()))
        .collect();
        println!("  corpus: {} documents", raw.len());
    } else {
        eprintln!("ERROR: one of --shard or --corpus is required");
        usage();
    }

    // ── GATE 3: model alignment ───────────────────────────────────────────────
    // `TransformerWeights::new` creates its OWN byte-level tokenizer. Training the
    // resulting embedding table on BPE ids would corrupt every lookup, so the
    // learned tokenizer is assigned onto the model BEFORE the first step.
    let mut w = TransformerWeights::new(cfg.model_config());
    if w.tokenizer.merges.len() != tok.merges.len()
        || w.tokenizer.vocab.len() != tok.vocab.len()
    {
        println!(
            "  align: model tokenizer was byte-level ({} merges, {} ids) — replacing with the learned one ({} merges, {} ids)",
            w.tokenizer.merges.len(),
            w.tokenizer.vocab.len(),
            tok.merges.len(),
            tok.vocab.len()
        );
    }
    w.tokenizer = tok.clone();
    // The model's config must agree with the tokenizer, or embeddings and ids
    // disagree about how many rows exist.
    if w.config.vocab_size != w.tokenizer.vocab.len() {
        eprintln!(
            "  FATAL: model vocab_size {} != tokenizer vocab {}",
            w.config.vocab_size,
            w.tokenizer.vocab.len()
        );
        std::process::exit(1);
    }
    println!(
        "  align: OK — model embedding rows == tokenizer vocabulary ({})",
        w.config.vocab_size
    );

    if flag(&args, "--check") {
        println!("\n  --check: all three gates passed. No gradients taken.");
        return;
    }

    // ── Run The Descent ───────────────────────────────────────────────────────
    // The shard path trains NATIVELY via `run_tokens`: the packed ids go
    // straight to the driver with a contiguous tail split. The old path
    // decoded every id back to text, chopped it into per-window documents,
    // and split by fingerprint — which scattered one article's windows across
    // train AND validation (an adjacency leak that inflates held-out loss,
    // biasing the Empirical Prose Floor) and re-encoded 127M ids for nothing.
    let documents: Vec<(String, String)> = raw;
    if shard_tokens.is_none() && documents.is_empty() {
        eprintln!("ERROR: no usable documents");
        std::process::exit(1);
    }

    // ── THE ENTROPY FLOOR: what "solved" means, in nats ───────────────────────
    // Reported before training so the operator reads the target before the result.
    // A run is judged against a number computed from the TASK, not from itself.
    //
    // The numerator is `2·ln(n)`: the model reads each equation left to right, so by
    // the time it emits the sum `s = a + b` it has already seen both operands and the
    // sum is a DETERMINISTIC function of context — zero conditional entropy. The only
    // unpredictable parts are the two operands, each a uniform draw from `1..=n`. This
    // is the causal floor, strictly larger than the blind `H(s)` that an earlier
    // version of this gate used (see `synth::task_entropy_floor` for the derivation).
    //
    // The denominator `T̄` (mean tokens per equation) is MEASURED from this run's own
    // documents with this run's tokenizer, never guessed: the chain rule fixes the
    // numerator, but only the tokenizer knows how it split `12 + 7 = 19` into ids.
    let gate = GateArgs {
        max_operand: num(&args, "--max-operand", 50u64),
        examples_per_doc: num(&args, "--examples-per-doc", 8usize),
        tokens_per_equation: measure_tokens_per_equation(&w.tokenizer, &documents).0,
        threshold_ratio: num(&args, "--threshold", 1.1f64),
    };
    let eq_floor = atlas_engine::train::synth::task_entropy_floor(gate.max_operand);
    let token_floor = atlas_engine::train::synth::per_token_entropy_floor(
        gate.max_operand,
        gate.tokens_per_equation,
    );
    println!(
        "  floor: 2ln({}) = {eq_floor:.4} nats/equation (operands 1..={}, {} examples/doc)",
        gate.max_operand, gate.max_operand, gate.examples_per_doc
    );
    println!(
        "  floor: / measured T̄ {:.3} tokens/equation = {token_floor:.4} nats/token target \
         (band {:.2}x => {:.4})",
        gate.tokens_per_equation,
        gate.threshold_ratio,
        token_floor * gate.threshold_ratio
    );
    if gate.tokens_per_equation <= 0.0 {
        eprintln!(
            "  WARNING: no '=' found in the corpus, so T̄ could not be measured and the \
             entropy floor is 0. The gate cannot certify this run."
        );
    }

    // A calibration run often only needs the number, not a training loop.
    if flag(&args, "--floor-only") {
        println!("\n  --floor-only: floor reported; no gradients taken.");
        return;
    }

    if let Some(dir) = Path::new(&cfg.checkpoint_path).parent() {
        let _ = std::fs::create_dir_all(dir);
    }
    // A stale checkpoint from a DIFFERENT run would be picked up by `run`'s resume
    // path, so report whether a resume is about to happen.
    if let Ok(ck) = Checkpoint::load(&cfg.checkpoint_path) {
        println!(
            "  resume: {} exists at step {} — continuing that run",
            cfg.checkpoint_path, ck.step
        );
    }

    println!("\n  ── THE DESCENT ─────────────────────────────────────────────");
    let t0 = Instant::now();
    // The shard path bypasses documents entirely: ids go straight to the
    // driver. The arithmetic floor above measured T̄ over an EMPTY document
    // list on this path and correctly warned that it cannot certify — that
    // is honest: the synthetic floor is an equation instrument, not a
    // prose one. Milestone 2's Empirical Prose Floor comes from `evals`.
    let report = match &shard_tokens {
        Some(ids) => run_tokens(&cfg, ids),
        None => run(&cfg, documents),
    };
    println!("{}", report.summary());
    report.print_curve();
    report.print_velocity();

    if let Some(out) = arg(&args, "--curve-out") {
        #[derive(serde::Serialize)]
        struct Curve<'a> {
            config: &'a TrainRunConfig,
            report: &'a atlas_engine::train::driver::RunReport,
            /// The REFERENCE the run is judged against. Emitted with the curve so a
            /// later reader can reproduce the verdict without re-deriving the maths.
            gate: GateView,
        }
        #[derive(serde::Serialize)]
        struct GateView {
            /// Causal entropy floor of the task, nats per token. The best a perfect
            /// engine can do; `final_val_loss` is compared against this.
            entropy_floor_token: f64,
            /// The floor expressed per EQUATION (`2·ln(n)`), for reference.
            entropy_floor_equation: f64,
            /// MEASURED mean tokens per equation under this run's tokenizer. This is the
            /// denominator that turns the per-equation floor into a per-token floor; it
            /// is measured, not guessed, so the JSON records what was actually observed.
            tokens_per_equation: f64,
            max_operand: u64,
            examples_per_doc: usize,
            /// `final_val_loss / entropy_floor_token`.
            ratio_to_floor: f64,
            /// The certification band the operator asked for.
            threshold_ratio: f64,
        }
        let eq_floor = atlas_engine::train::synth::task_entropy_floor(gate.max_operand);
        let floor = atlas_engine::train::synth::per_token_entropy_floor(
            gate.max_operand,
            gate.tokens_per_equation,
        );
        let gate = GateView {
            entropy_floor_token: floor,
            entropy_floor_equation: eq_floor,
            tokens_per_equation: gate.tokens_per_equation,
            max_operand: gate.max_operand,
            examples_per_doc: gate.examples_per_doc,
            ratio_to_floor: if floor > 0.0 {
                report.final_val_loss as f64 / floor
            } else {
                f64::NAN
            },
            threshold_ratio: gate.threshold_ratio,
        };
        let c = Curve {
            config: &cfg,
            report: &report,
            gate,
        };
        match serde_json::to_string_pretty(&c) {
            Ok(s) => match std::fs::write(&out, s) {
                Ok(()) => println!("  curve -> {out}"),
                Err(e) => eprintln!("  WARN: could not write curve: {e}"),
            },
            Err(e) => eprintln!("  WARN: could not serialize curve: {e}"),
        }
    }

    println!(
        "\n  learned: {} | non-finite: {} | wall {:.1}s (loop {:.1}s)",
        report.learned(),
        report.non_finite_losses,
        t0.elapsed().as_secs_f32(),
        report.wall_seconds
    );
    println!("  checkpoint -> {}", cfg.checkpoint_path);

    // ── CERTIFICATION: the verdict, stated as a ratio to the floor ────────────
    // "Loss fell" is not the question. The question is whether held-out loss reached
    // the task's causal entropy floor — `2·ln(n)` per equation over the measured tokens.
    // A ratio above 1.0 means the model has not yet learned everything learnable. A
    // ratio well BELOW 1.0 on this task is impossible for a leak-free held-out set (the
    // cross-entropy is bounded below by the data's entropy), so it is reported as a
    // leakage signal rather than celebrated.
    if token_floor > 0.0 {
        let ratio = report.final_val_loss as f64 / token_floor;
        println!(
            "  gate: val {:.4} / floor {token_floor:.4} = {ratio:.2}x (band {:.2}x => {})",
            report.final_val_loss,
            gate.threshold_ratio,
            if ratio <= gate.threshold_ratio {
                "CERTIFIED"
            } else {
                "NOT CERTIFIED"
            }
        );
        if ratio < 0.8 {
            println!(
                "  gate: ratio < 0.8 — held-out loss is BELOW the causal entropy floor. \
                 For a leak-free split the loss cannot beat the data's entropy, so check \
                 for validation leakage (operands inside the training range, duplicated \
                 documents) before crediting the engine."
            );
        }
    } else {
        println!(
            "  gate: entropy floor is 0 (no '=' measured in the corpus) — cannot certify."
        );
    }

    if !report.learned() {
        eprintln!(
            "  WARNING: held-out loss did NOT beat the uniform baseline — the engine did not learn."
        );
        std::process::exit(1);
    }
}
