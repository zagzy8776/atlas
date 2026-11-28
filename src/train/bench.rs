// src/train/bench.rs
// Phase 1.0 — throughput benchmark.
//
// WHY THIS EXISTS
// ---------------
// The Transformer is hand-rolled, pure-CPU, with no BLAS and no GPU. Before
// promising any training schedule we must know the actual cost of one
// optimisation step. This measures `train_on_batch` (forward + backward + AdamW)
// and reports ms/step and tokens/second.
//
// Run explicitly (it is `#[ignore]`d so it never slows the normal suite):
//     cargo test -- --ignored --nocapture benchmark_throughput
// and for realistic numbers:
//     cargo test --release -- --ignored --nocapture benchmark_throughput
//
// NOTE ON PROFILES: Cargo.toml sets `[profile.release] lto=true,
// codegen-units=1`, but does NOT set `[profile.dev]`. Debug is therefore
// `opt-level = 0`, which is dramatically slower for this workload. Always quote
// which profile a number came from.

#[cfg(test)]
mod tests {
    use super::super::{train_on_batch, train_on_batch_ref, train_on_batch_segmented_ref, AdamW};
    use crate::neural_network::{TransformerConfig, TransformerWeights};
    use std::time::Instant;

    /// Total number of f32 parameters in a config (for reporting, not for math).
    fn param_count(c: &TransformerConfig) -> usize {
        let d = c.embed_dim;
        let per_layer = 2 * d                       // rms1, rms2
            + 4 * d * d                             // wq, wk, wv, wo
            + 3 * d * c.hidden_dim;                 // w1, w2, w3
        c.vocab_size * d                            // token embeddings
            + c.num_layers * per_layer
            + d                                     // rms_final
            + c.vocab_size * d                      // output projection
    }

    /// A deterministic synthetic batch of next-token examples.
    fn make_batch(vocab: usize, seq: usize, n: usize) -> Vec<(Vec<usize>, usize)> {
        (0..n)
            .map(|i| {
                let ctx: Vec<usize> = (0..seq).map(|j| (i * 31 + j * 7 + 3) % vocab).collect();
                let tgt = (i * 13 + 5) % vocab;
                (ctx, tgt)
            })
            .collect()
    }

    fn bench(
        label: &str,
        cfg: TransformerConfig,
        batch_size: usize,
        seq: usize,
        steps: usize,
    ) {
        let vocab = cfg.vocab_size;
        let params = param_count(&cfg);
        let mut w = TransformerWeights::new(cfg);
        let mut opt = AdamW::new(3e-4).with_weight_decay(0.0);
        let batch = make_batch(vocab, seq, batch_size);

        // One warm-up step so allocator/caches are warm and timing is stable.
        let _ = train_on_batch(&mut w, &mut opt, &batch, 3e-4, 1.0);

        let t0 = Instant::now();
        for _ in 0..steps {
            let r = train_on_batch(&mut w, &mut opt, &batch, 3e-4, 1.0);
            assert!(r.loss.is_finite(), "loss went non-finite during benchmark");
        }
        let secs = t0.elapsed().as_secs_f64();

        let tokens = (steps * batch_size * seq) as f64;
        let ms_per_step = secs * 1000.0 / steps as f64;
        println!(
            "BENCH {label:<10} params≈{params:>9} batch={batch_size:<2} seq={seq:<3} steps={steps:<3} | \
{secs:>7.2}s | {ms_per_step:>9.1} ms/step | {:>8.2} tokens/s | {:>8.3} examples/s",
            tokens / secs,
            (steps * batch_size) as f64 / secs,
        );
    }

    #[test]
    #[ignore = "throughput benchmark — run explicitly with --ignored --nocapture"]
    fn benchmark_throughput() {
        println!("\n=== ATLAS throughput benchmark: train_on_batch (fwd + bwd + AdamW) ===");
        println!("profile: {} (opt-level {})",
            if cfg!(debug_assertions) { "debug" } else { "release" },
            option_env!("OPT_LEVEL").unwrap_or("?"));

        // ── The real model (≈50M params, the one that actually ships) ──────────
        // Small batch/seq deliberately: one step at full 256 context is minutes
        // in a debug build.
        let full = TransformerConfig::default();
        bench("full-50M", full.clone(), 1, 16, 1);
        bench("full-50M", full.clone(), 1, 64, 1);

        // ── A "proof of coherence" candidate (≈1.4M params) ───────────────────
        let small = TransformerConfig {
            vocab_size: 2048,
            embed_dim: 128,
            hidden_dim: 384,
            seq_len: 128,
            num_layers: 4,
            num_heads: 4,
            head_dim: 32,
        };
        bench("small-1.4M", small, 8, 64, 3);

        // ── A mid config, if the full one proves too slow ─────────────────────
        let mid = TransformerConfig {
            vocab_size: 8000,
            embed_dim: 256,
            hidden_dim: 768,
            seq_len: 256,
            num_layers: 6,
            num_heads: 8,
            head_dim: 32,
        };
        bench("mid-12M", mid, 2, 64, 1);

        println!("=== end benchmark ===\n");
    }

    /// PRIORITY 1 PROOF: `forward_loss_only` (eval path) vs `forward_loss_grads`
    /// (train path) on the REAL ≈50M model. The loss-only path skips the
    /// `Grads` allocation (~192 MB) and the entire reverse pass, so it must be
    /// strictly faster for the same sequence.
    ///
    ///     cargo test --release --bin atlas-engine -- --ignored --nocapture bench_loss_only_vs_grads
    #[test]
    #[ignore = "priority-1 speed proof — run explicitly with --ignored --nocapture"]
    fn bench_loss_only_vs_grads() {
        use super::super::{forward_loss_grads, forward_loss_only};
        println!("\n=== PRIORITY 1: loss-only (eval) vs loss+grads (train) ===");
        println!(
            "profile: {} (opt-level {})",
            if cfg!(debug_assertions) { "debug" } else { "release" },
            option_env!("OPT_LEVEL").unwrap_or("?")
        );

        let cfg = TransformerConfig::default();
        let w = TransformerWeights::new(cfg);
        let seq = 64usize;
        let ctx: Vec<usize> = (0..seq).map(|j| (j * 7 + 3) % 256).collect();
        let tgt = 42usize;
        let iters = 7usize;

        // Warm-up (allocator + caches).
        let _ = forward_loss_only(&w, &ctx, tgt);
        let _ = forward_loss_grads(&w, &ctx, tgt);

        let t0 = Instant::now();
        let mut lonly = 0.0f32;
        for _ in 0..iters {
            lonly = forward_loss_only(&w, &ctx, tgt);
        }
        let only = t0.elapsed();

        let t1 = Instant::now();
        let mut lgrads = 0.0f32;
        for _ in 0..iters {
            lgrads = forward_loss_grads(&w, &ctx, tgt).0;
        }
        let grads = t1.elapsed();

        let ms = |d: std::time::Duration| d.as_secs_f64() * 1000.0 / iters as f64;
        println!(
            "seq={seq} iters={iters} | loss_only={:.1} ms/ex | loss+grads={:.1} ms/ex | speedup={:.2}x",
            ms(only),
            ms(grads),
            grads.as_secs_f64() / only.as_secs_f64()
        );
        // Numerically identical losses (sanity).
        assert!(
            (lonly - lgrads).abs() < 1e-6,
            "loss mismatch: only={lonly} grads={lgrads}"
        );
        println!("=== end priority 1 bench ===\n");
    }

    // ── Phase Gamma: Beta (flat mix) vs Gamma (length-bucketed) ───────────────
    //
    //     cargo test --release --bin atlas-engine -- --ignored --nocapture bench_beta_vs_gamma

    /// A realistic *mixed-length* corpus: many short windows, a few long ones,
    /// deterministic. This is what a real distillation corpus looks like — and it
    /// is exactly the shape that a flat shuffle mixes into the same batch.
    fn make_mixed(n: usize, vocab: usize, max_len: usize) -> Vec<(Vec<usize>, usize)> {
        (0..n)
            .map(|i| {
                let len = 4 + ((i * 37 + 11) % (max_len - 3));
                let ctx: Vec<usize> = (0..len).map(|j| (i * 31 + j * 7 + 3) % vocab).collect();
                let tgt = (i * 13 + 5) % vocab;
                (ctx, tgt)
            })
            .collect()
    }

    /// Run one ordering for real and report (seconds, real_tokens, padded_tokens).
    ///
    /// `padded_tokens` is what a fixed-width (pad-to-batch-max) kernel would have
    /// processed for these batches — the work that length bucketing removes.
    ///
    /// Warm-up runs the FIRST batch of this ordering a few times *before* the timed
    /// region; the timed region is then the WHOLE plan. That keeps both orderings
    /// processing exactly the same token multiset (so tokens/s is apples-to-apples)
    /// while still paying the allocator's cold-start only in warm-up.
    fn run_ordering(
        cfg: TransformerConfig,
        examples: &[(Vec<usize>, usize)],
        plan: &[super::super::PlannedStep],
        warmup: usize,
    ) -> (f64, usize, usize) {
        let mut w = TransformerWeights::new(cfg);
        let mut opt = AdamW::new(3e-4).with_weight_decay(0.0);
        let seq = w.config.seq_len;

        if let Some(first) = plan.first() {
            let b0: Vec<&(Vec<usize>, usize)> =
                first.batch.iter().map(|&i| &examples[i]).collect();
            for _ in 0..warmup {
                let _ = train_on_batch_ref(&mut w, &mut opt, &b0, 3e-4, 1.0);
            }
        }

        let t0 = Instant::now();
        let mut real = 0usize;
        let mut padded = 0usize;
        for s in plan {
            let batch: Vec<&(Vec<usize>, usize)> =
                s.batch.iter().map(|&i| &examples[i]).collect();
            let bmax = batch.iter().map(|e| e.0.len().min(seq)).max().unwrap_or(0);
            real += batch.iter().map(|e| e.0.len().min(seq)).sum::<usize>();
            padded += bmax * batch.len();
            let _ = train_on_batch_ref(&mut w, &mut opt, &batch, 3e-4, 1.0);
        }
        (t0.elapsed().as_secs_f64(), real, padded)
    }

    #[test]
    #[ignore = "phase-gamma benchmark — run explicitly with --ignored --nocapture"]
    fn bench_beta_vs_gamma() {
        use super::super::corpus::Corpus;
        use super::super::{plan_epochs, plan_epochs_bucketed};

        println!("\n=== PHASE GAMMA: Beta (flat mix) vs Gamma (length-bucketed) ===");
        println!(
            "profile: {} (opt-level {})",
            if cfg!(debug_assertions) { "debug" } else { "release" },
            option_env!("OPT_LEVEL").unwrap_or("?")
        );

        // A fast but representative model (the shipped 50M one is minutes/step).
        let cfg = TransformerConfig {
            vocab_size: 2048,
            embed_dim: 128,
            hidden_dim: 384,
            seq_len: 64,
            num_layers: 4,
            num_heads: 4,
            head_dim: 32,
        };
        let n = 96usize;
        let bs = 4usize;
        let epochs = 1usize;
        let warm = 2usize;
        let examples = make_mixed(n, cfg.vocab_size, cfg.seq_len);
        let lengths: Vec<usize> = examples.iter().map(|(c, _)| c.len()).collect();

        let beta = plan_epochs(n, bs, epochs, 2026, Corpus::shuffle_indices);
        let gamma = plan_epochs_bucketed(&lengths, bs, epochs, 8, 2026, Corpus::shuffle_indices);

        let (sb, rb, pb) = run_ordering(cfg.clone(), &examples, &beta, warm);
        let (sg, rg, pg) = run_ordering(cfg.clone(), &examples, &gamma, warm);

        // Both arms now time the WHOLE plan, so they process the same token multiset.
        let steps = beta.len() as f64;
        assert_eq!(
            rb, rg,
            "both orderings must process the same real tokens (got {rb} vs {rg})"
        );
        let pad_b = (pb as f64 - rb as f64) / pb as f64 * 100.0;
        let pad_g = (pg as f64 - rg as f64) / pg as f64 * 100.0;

        println!(
            "BETA  (flat mix)   steps={} real_tok={rb:<5} padded_tok={pb:<6} \
pad_overhead={pad_b:>5.1}% | {sb:>6.3}s | {:>8.1} ms/step | {:>8.2} real tok/s",
            beta.len(),
            sb * 1000.0 / steps,
            rb as f64 / sb,
        );
        println!(
            "GAMMA (bucketed)   steps={} real_tok={rg:<5} padded_tok={pg:<6} \
pad_overhead={pad_g:>5.1}% | {sg:>6.3}s | {:>8.1} ms/step | {:>8.2} real tok/s",
            gamma.len(),
            sg * 1000.0 / steps,
            rg as f64 / sg,
        );

        let speedup = (rb as f64 / sb) / (rg as f64 / sg);
        println!(
            "=> wall-clock throughput: Gamma is {speedup:.3}x Beta (same real tokens, same total steps)"
        );
        println!(
            "=> padding a fixed-width kernel would waste: Beta {pad_b:.1}% of tokens, Gamma {pad_g:.1}% \
({:.2}x less wasted work)",
            (pb as f64 / rb as f64) / (pg as f64 / rg as f64)
        );
        println!("=== end phase gamma bench ===\n");
    }

    // ── Phase Delta: sliding window vs contiguous segments ────────────────────
    //
    //     cargo test --release --bin atlas-engine -- --ignored --nocapture bench_sliding_vs_segmented

    /// One full epoch over a plan, returning (seconds, tokens_processed).
    fn run_plan(
        cfg: TransformerConfig,
        examples: &[(Vec<usize>, usize)],
        plan: &[super::super::PlannedStep],
        segmented: bool,
    ) -> (f64, usize) {
        let mut w = TransformerWeights::new(cfg);
        let mut opt = AdamW::new(3e-4).with_weight_decay(0.0);
        let t0 = Instant::now();
        let mut tokens = 0usize;
        for s in plan {
            let batch: Vec<&(Vec<usize>, usize)> =
                s.batch.iter().map(|&i| &examples[i]).collect();
            tokens += batch.iter().map(|e| e.0.len()).sum::<usize>();
            if segmented {
                let _ = train_on_batch_segmented_ref(&mut w, &mut opt, &batch, 3e-4, 1.0);
            } else {
                let _ = train_on_batch_ref(&mut w, &mut opt, &batch, 3e-4, 1.0);
            }
        }
        (t0.elapsed().as_secs_f64(), tokens)
    }

    #[test]
    #[ignore = "phase-delta benchmark — run explicitly with --ignored --nocapture"]
    fn bench_sliding_vs_segmented() {
        use super::super::corpus::Corpus;
        use super::super::{plan_epochs, segments_of};

        println!("\n=== PHASE DELTA: sliding window (O(N·W)) vs segmented (O(N)) ===");
        println!(
            "profile: {}",
            if cfg!(debug_assertions) { "debug" } else { "release" }
        );

        let cfg = TransformerConfig {
            vocab_size: 2048,
            embed_dim: 128,
            hidden_dim: 384,
            seq_len: 64,
            num_layers: 4,
            num_heads: 4,
            head_dim: 32,
        };
        // One 512-token document — the shape where sliding redundancy bites.
        let toks: Vec<usize> = (0..512).map(|i| (i * 17 + 5) % cfg.vocab_size).collect();

        // Sliding window, exactly as `build_examples` builds it (window = seq_len-1).
        let win = cfg.seq_len.saturating_sub(1).max(1);
        let mut sliding: Vec<(Vec<usize>, usize)> = Vec::new();
        for i in 1..toks.len() {
            let start = i.saturating_sub(win);
            sliding.push((toks[start..i].to_vec(), toks[i]));
        }
        // Phase Delta: contiguous segments, each token in exactly one.
        let segmented: Vec<(Vec<usize>, usize)> = segments_of(&toks, cfg.seq_len)
            .into_iter()
            .map(|s| (s, 0usize))
            .collect();

        let bs = 8usize;
        let p_slide = plan_epochs(sliding.len(), bs, 1, 7, Corpus::shuffle_indices);
        let p_seg = plan_epochs(segmented.len(), bs, 1, 7, Corpus::shuffle_indices);

        let (t_slide, tok_slide) = run_plan(cfg.clone(), &sliding, &p_slide, false);
        let (t_seg, tok_seg) = run_plan(cfg.clone(), &segmented, &p_seg, true);

        println!(
            "SLIDING    examples={:<4} steps={:<3} tokens={tok_slide:<7} | {t_slide:>7.3}s | {:>9.1} tok/s | {:>8.1} ms/step",
            sliding.len(),
            p_slide.len(),
            tok_slide as f64 / t_slide,
            t_slide * 1000.0 / p_slide.len() as f64,
        );
        println!(
            "SEGMENTED  examples={:<4} steps={:<3} tokens={tok_seg:<7} | {t_seg:>7.3}s | {:>9.1} tok/s | {:>8.1} ms/step",
            segmented.len(),
            p_seg.len(),
            tok_seg as f64 / t_seg,
            t_seg * 1000.0 / p_seg.len() as f64,
        );
        println!(
            "=> Phase Delta processes {:.1}x fewer tokens and is {:.1}x faster for the SAME document",
            tok_slide as f64 / tok_seg as f64,
            t_slide / t_seg,
        );
        println!("=== end phase delta bench ===\n");
    }

    // ── Phase Epsilon: amortization vs vectorization ──────────────────────────
    //
    //     cargo test --release --bin atlas-engine -- --ignored --nocapture bench_epsilon_amortization

    /// Analytic forward+backward MACs per processed position (excludes attention,
    /// which is small at these lengths). Converts wall time → GFLOP/s.
    fn macs_per_position(cfg: &TransformerConfig) -> f64 {
        let d = cfg.embed_dim as f64;
        let h = cfg.hidden_dim as f64;
        let l = cfg.num_layers as f64;
        let v = cfg.vocab_size as f64;
        (l * (4.0 * d * d + 3.0 * d * h)) + (v * d)
    }

    /// Y[i][j] = Σ_l X[i][l]·W[l][j]. `W[l*d+j]` is contiguous in `j`.
    fn mm_row_inner(x: &[f32], w: &[f32], y: &mut [f32], rows: usize, d: usize) {
        for i in 0..rows {
            for j in 0..d {
                let mut acc = 0.0f32;
                for l in 0..d {
                    acc += x[i * d + l] * w[l * d + j]; // W stride-d (bad for SIMD)
                }
                y[i * d + j] = acc;
            }
        }
    }
    fn mm_weight_amortized(x: &[f32], w: &[f32], y: &mut [f32], rows: usize, d: usize) {
        for v in y.iter_mut() {
            *v = 0.0;
        }
        for l in 0..d {
            for j in 0..d {
                let wv = w[l * d + j]; // loaded ONCE, reused across all rows
                for i in 0..rows {
                    y[i * d + j] += x[i * d + l] * wv; // x stride-d
                }
            }
        }
    }
    fn mm_vec_friendly(x: &[f32], w: &[f32], y: &mut [f32], rows: usize, d: usize) {
        for i in 0..rows {
            for l in 0..d {
                let xv = x[i * d + l];
                for j in 0..d {
                    y[i * d + j] += xv * w[l * d + j]; // W stride-1 (auto-vectorizable)
                }
            }
        }
    }

    #[test]
    #[ignore = "phase-epsilon benchmark — run explicitly with --ignored --nocapture"]
    fn bench_epsilon_amortization() {
        use super::super::corpus::Corpus;
        use super::super::{plan_epochs, segments_of, train_on_batch_segmented_ref};
        use std::hint::black_box;

        println!("\n=== PHASE EPSILON: weight amortization vs vectorization ===");
        let cfg = TransformerConfig {
            vocab_size: 2048, embed_dim: 128, hidden_dim: 384,
            seq_len: 64, num_layers: 4, num_heads: 4, head_dim: 32,
        };

        // (A) Macro: effective GFLOP/s of real segmented training.
        let toks: Vec<usize> = (0..512).map(|i| (i * 17 + 5) % cfg.vocab_size).collect();
        let examples: Vec<(Vec<usize>, usize)> =
            segments_of(&toks, cfg.seq_len).into_iter().map(|s| (s, 0usize)).collect();
        let plan = plan_epochs(examples.len(), examples.len().max(1), 1, 7, Corpus::shuffle_indices);
        let mut w = TransformerWeights::new(cfg.clone());
        let mut opt = AdamW::new(3e-4).with_weight_decay(0.0);
        let batch: Vec<&(Vec<usize>, usize)> =
            plan[0].batch.iter().map(|&i| &examples[i]).collect();
        let positions: usize = batch.iter().map(|e| e.0.len()).sum();
        let _ = train_on_batch_segmented_ref(&mut w, &mut opt, &batch, 3e-4, 1.0); // warm-up
        let t0 = Instant::now();
        let reps = 4;
        for _ in 0..reps {
            let _ = train_on_batch_segmented_ref(&mut w, &mut opt, &batch, 3e-4, 1.0);
        }
        let secs = t0.elapsed().as_secs_f64() / reps as f64;
        let macs = positions as f64 * macs_per_position(&cfg) * 3.0; // ×3 ≈ fwd+bwd
        let gflops = 2.0 * macs / secs / 1e9;
        let params: f64 = cfg.num_layers as f64
            * (2.0 * cfg.embed_dim as f64
                + 4.0 * (cfg.embed_dim as f64).powi(2)
                + 3.0 * cfg.embed_dim as f64 * cfg.hidden_dim as f64)
            + 2.0 * (cfg.vocab_size * cfg.embed_dim) as f64;
        println!(
            "A) SEGMENTED  positions={positions}  {secs:.4}s  {gflops:.2} GFLOP/s  {} tok/s  |  weight {:.1} MB/pos  amortization ratio {positions:.0}:1",
            positions as f64 / secs, params * 4.0 / 1e6
        );

        // (B) Micro: matmul loop orders at production width (d=512).
        let d = 512usize;
        let rows = 256usize;
        let x: Vec<f32> = (0..rows * d).map(|i| ((i * 7 % 97) as f32) * 0.01).collect();
        let wm: Vec<f32> = (0..d * d).map(|i| ((i * 13 % 89) as f32) * 0.01).collect();
        let mut y = vec![0.0f32; rows * d];
        let iters = 20;
        let mut time = |f: fn(&[f32], &[f32], &mut [f32], usize, usize)| -> f64 {
            let t = Instant::now();
            for _ in 0..iters {
                f(black_box(&x), black_box(&wm), &mut y, rows, d);
            }
            t.elapsed().as_secs_f64() / iters as f64
        };
        let (tr, ta, tv) = (time(mm_row_inner), time(mm_weight_amortized), time(mm_vec_friendly));
        let gf = 2.0 * (rows * d * d) as f64;
        println!(
            "B) MATMUL d={d} rows={rows}: row-inner {:.3}ms {:.1}GF/s | amortized {:.3}ms {:.1}GF/s | vec-friendly {:.3}ms {:.1}GF/s",
            tr * 1e3, gf / tr / 1e9, ta * 1e3, gf / ta / 1e9, tv * 1e3, gf / tv / 1e9
        );
        println!(
            "=> {:.0}% of single-core scalar peak (~6 GFLOP/s). amort/row={:.2}x vec/row={:.2}x",
            gflops / 6.0 * 100.0, tr / ta, tr / tv
        );
        println!("=== end phase epsilon bench ===\n");
        black_box(&mut y);
    }
}
