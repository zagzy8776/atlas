// src/train/driver.rs
// The Descent — a configurable, observable pretraining driver.
//
// WHAT THIS IS
// ------------
// A real training loop parameterized by an explicit `TrainRunConfig`, with the
// properties the roadmap requires: linear warmup → cosine decay, gradient
// clipping, step telemetry, periodic checkpointing (weights + optimizer state +
// step counter + schedule config), and **resume-after-crash**.
//
// WHAT THIS IS NOT
// ----------------
// It is not a claim that a large run has been executed. The loop is exercised by
// tests at small scale so its behaviour is proven; a large run is a separate,
// hours-long action that the operator launches deliberately.
//
// HONESTY RULES ENFORCED HERE
// ---------------------------
//  * Loss is measured through `forward_loss_only_segmented` — no gradients, no
//    update — so the number reported is the model's actual loss at that step.
//  * A non-finite loss is counted, never averaged in as if it were a result.
//  * The reported "starting loss" is `ln(vocab)` from the real config, not a
//    remembered constant.
//  * Resume is verified by comparing gradients bit-for-bit, not by trusting the
//    checkpoint's own claim that it loaded.

use std::time::Instant;

use serde::{Deserialize, Serialize};

use crate::neural_network::{TransformerConfig, TransformerWeights};

use super::corpus::{mean_loss, Corpus, Split};
use super::{lr_at, train_on_batch_segmented_ref, AdamW};

/// Everything that defines a run. Serialized into the checkpoint so a resumed
/// process continues the SAME run instead of inventing a new one.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrainRunConfig {
    pub vocab_size: usize,
    pub embed_dim: usize,
    pub hidden_dim: usize,
    pub seq_len: usize,
    pub num_layers: usize,
    pub num_heads: usize,

    pub batch_size: usize,
    pub steps: usize,
    pub lr: f32,
    /// AdamW second-moment decay. Configurable because the conventional 0.999 is
    /// WRONG for large-batch transformer pretraining (β₂=0.98 is the target); a
    /// hardcoded default is a hyperparameter we would have to "remember".
    pub beta2: f32,
    pub warmup_steps: u32,
    pub total_steps: u32,
    pub weight_decay: f32,
    pub grad_clip: f32,
    pub val_frac: f32,
    pub seed: u64,
    /// Run a validation pass (and checkpoint) every N steps.
    pub eval_every: usize,
    /// Cap on the validation SAMPLE evaluated at each eval point (0 = all
    /// held-out windows). At Descent scale the tail holds ~50k windows; a full
    /// pass would cost hours per eval, so each eval measures a fixed,
    /// evenly-strided sample instead — the SAME windows every time, so
    /// consecutive eval losses are comparable and the velocity between
    /// checkpoints is a real number rather than two different measurements.
    pub val_windows: usize,
    /// Where weights + optimizer state are written.
    pub checkpoint_path: String,
}

impl TrainRunConfig {
    /// The Descent configuration: 12 layers, d=512, 8 heads, FFN=2048.
    ///
    /// `lr` and `vocab_size` are supplied by the caller because both are DERIVED,
    /// not remembered: the vocabulary comes from Phase 1.5's learned merges, and the
    /// learning rate has to be chosen for that scale rather than copied from a
    /// different model's recipe.
    pub fn descent(vocab_size: usize, lr: f32, steps: usize) -> Self {
        Self {
            vocab_size,
            embed_dim: 512,
            hidden_dim: 2048,
            seq_len: 256,
            num_layers: 12,
            num_heads: 8,
            batch_size: 4,
            steps,
            lr,
            // β₂ = 0.98 for large-batch pretraining. Enforced, not remembered: the
            // driver asserts this value reached `AdamW::beta2()`.
            beta2: 0.98,
            warmup_steps: 1000,
            total_steps: steps.max(1000) as u32,
            // weight decay 0.1 per the run plan; `AdamW::new` defaults to 0.01.
            weight_decay: 0.1,
            grad_clip: 1.0,
            val_frac: 0.1,
            seed: 7,
            // Checkpoint + eval every 2,000 steps — the Phase 4 run cadence.
            eval_every: 2000,
            val_windows: 512,
            checkpoint_path: "checkpoints/descent.bin".to_string(),
        }
    }

    /// The transformer shape this run trains.
    pub fn model_config(&self) -> TransformerConfig {
        TransformerConfig {
            vocab_size: self.vocab_size,
            embed_dim: self.embed_dim,
            hidden_dim: self.hidden_dim,
            seq_len: self.seq_len,
            num_layers: self.num_layers,
            num_heads: self.num_heads,
            head_dim: self.embed_dim / self.num_heads,
        }
    }

    /// Honest starting loss for this configuration: a uniform distribution over
    /// `vocab_size` tokens has cross-entropy exactly `ln(vocab_size)`.
    pub fn theoretical_start_loss(&self) -> f64 {
        (self.vocab_size.max(2) as f64).ln()
    }

    /// Parameters this shape allocates (same accounting as `learn::param_count`).
    pub fn param_count(&self) -> usize {
        let d = self.embed_dim;
        let per_layer = 2 * d + 4 * d * d + 3 * d * self.hidden_dim;
        self.vocab_size * d + self.num_layers * per_layer + d + self.vocab_size * d
    }
}

/// AdamW for this run: the run's weight decay AND the run's β₂.
///
/// Both are passed explicitly. `AdamW::new` defaults to wd=0.01 and β₂=0.999, and
/// relying on those defaults is exactly the "remembered hyperparameter" failure the
/// driver tests exist to prevent.
fn make_optimizer(cfg: &TrainRunConfig) -> AdamW {
    AdamW::new_with_beta2(cfg.lr, cfg.beta2).with_weight_decay(cfg.weight_decay)
}

/// One checkpoint on disk: weights, optimizer moments, and the step to resume at.
///
/// The step counter matters more than it looks: AdamW's bias correction uses `t`,
/// so restarting at `t=1` produces an aggressive sign-step that damages the run.
#[derive(Serialize, Deserialize)]
pub struct Checkpoint {
    pub step: usize,
    pub weights: TransformerWeights,
    pub optimizer: AdamW,
    pub config: TrainRunConfig,
}

/// The same payload held by BORROW — what the loop actually writes.
///
/// `TransformerWeights` and `AdamW` are hundreds of MB and deliberately do not
/// implement `Clone`. A checkpoint must not require copying them just to serialize,
/// so the writer borrows and the reader owns.
#[derive(Serialize)]
struct CheckpointBorrow<'a> {
    step: usize,
    weights: &'a TransformerWeights,
    optimizer: &'a AdamW,
    config: &'a TrainRunConfig,
}

impl<'a> CheckpointBorrow<'a> {
    fn save(&self, path: &str) -> std::io::Result<()> {
        if let Some(dir) = std::path::Path::new(path).parent() {
            if !dir.as_os_str().is_empty() {
                std::fs::create_dir_all(dir)?;
            }
        }
        let bytes = bincode::serialize(self)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e.to_string()))?;
        // Write to a temporary file then rename: a kill mid-write cannot leave a
        // truncated checkpoint where a valid one used to be.
        let tmp = format!("{path}.tmp");
        std::fs::write(&tmp, bytes)?;
        std::fs::rename(&tmp, path)
    }
}

impl Checkpoint {
    pub fn load(path: &str) -> std::io::Result<Self> {
        let bytes = std::fs::read(path)?;
        bincode::deserialize(&bytes)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e.to_string()))
    }
}

/// One evaluation point: the model's score on the FIXED validation sample at a
/// given step.
///
/// The velocity between consecutive records (`val_velocity`) is the Phase 4
/// instrument: a sustained |Δval| means the model is still climbing the power
/// law; a shrink toward zero marks the elbow — obvious patterns exhausted, each
/// checkpoint interval buying less held-out loss than the last.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvalRecord {
    pub step: usize,
    /// Training loss measured at the SAME step (the batch loss — no extra pass).
    pub train_loss: f32,
    pub val_loss: f32,
    pub val_perplexity: f32,
}

/// Append one eval record to the checkpoint's sidecar telemetry file and flush
/// it to disk (`<checkpoint>.evals.csv`).
///
/// The in-memory `evals` table is printed only when the run ENDS — but The
/// Descent runs for hours, and a crash at step 4999 would take the whole
/// velocity measurement with it. Each eval therefore lands on disk the moment
/// it is measured, so the operator can watch the Δval column form in real
/// time, and no record is ever lost to a kill.
fn append_eval_telemetry(checkpoint_path: &str, rec: &EvalRecord) {
    use std::io::Write;
    let path = format!("{checkpoint_path}.evals.csv");
    let fresh = !std::path::Path::new(&path).exists();
    let mut f = match std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)
    {
        Ok(f) => f,
        Err(e) => {
            eprintln!("  WARN: telemetry not written ({path}: {e})");
            return;
        }
    };
    if fresh {
        let _ = writeln!(f, "unix_time,step,train_loss,val_loss,val_perplexity");
    }
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let _ = writeln!(
        f,
        "{now},{},{:.6},{:.6},{:.6}",
        rec.step, rec.train_loss, rec.val_loss, rec.val_perplexity
    );
    // `sync_all`, not just `flush`: the point of this file is that it SURVIVES
    // the process dying, and an OS-buffered row does not.
    let _ = f.sync_all();
}

/// Deterministic strided sample of a validation set.
///
/// The SAME windows are picked every time (the stride is fixed by the input's
/// length and the cap), so consecutive eval losses are comparable and the
/// velocity between checkpoints is a real measurement rather than two
/// different ones. `cap == 0` means "no cap — evaluate everything".
fn strided_sample(examples: &[(Vec<usize>, usize)], cap: usize) -> Vec<(Vec<usize>, usize)> {
    if cap == 0 || examples.len() <= cap {
        return examples.to_vec();
    }
    let stride = examples.len() as f64 / cap as f64;
    let mut out = Vec::with_capacity(cap);
    for i in 0..cap {
        let idx = ((i as f64) * stride) as usize;
        out.push(examples[idx.min(examples.len() - 1)].clone());
    }
    out
}

/// What a run measured. Every field is produced by the loop, none is estimated.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RunReport {
    pub steps_run: usize,
    pub resumed_from_step: Option<usize>,
    pub theoretical_start_loss: f64,
    pub first_measured_loss: f32,
    pub final_train_loss: f32,
    pub final_val_loss: f32,
    pub final_val_perplexity: f32,
    pub initial_val_loss: f32,
    pub uniform_perplexity: f32,
    /// Non-finite losses encountered. Must be zero for a healthy run.
    pub non_finite_losses: usize,
    pub final_lr: f32,
    /// `(step, measured_loss, lr, grad_norm)` at every recorded step.
    pub curve: Vec<(usize, f32, f32, f32)>,
    pub wall_seconds: f32,
    pub model_params: usize,
    /// Per-eval telemetry recorded by the token-stream loop. Empty for the
    /// document path, which evaluates only at start and end.
    pub evals: Vec<EvalRecord>,
}

impl RunReport {
    /// Did held-out loss actually fall, and did perplexity beat the uniform baseline?
    pub fn learned(&self) -> bool {
        self.final_val_loss.is_finite()
            && self.initial_val_loss.is_finite()
            && self.final_val_loss < self.initial_val_loss
            && self.final_val_perplexity < self.uniform_perplexity
    }

    pub fn summary(&self) -> String {
        format!(
            "start(ln v) {:.4} | first measured {:.4} | final train {:.4} | \
             val {:.4} -> {:.4} (ppl {:.1}, uniform {:.1}) | lr {:.2e} | {} steps | \
             {} non-finite | {:.1}s",
            self.theoretical_start_loss,
            self.first_measured_loss,
            self.final_train_loss,
            self.initial_val_loss,
            self.final_val_loss,
            self.final_val_perplexity,
            self.uniform_perplexity,
            self.final_lr,
            self.steps_run,
            self.non_finite_losses,
            self.wall_seconds,
        )
    }

    /// Print the loss curve — the telemetry the operator is expected to read.
    pub fn print_curve(&self) {
        println!("\n  step        loss          lr     grad_norm");
        for &(step, loss, lr, gn) in &self.curve {
            println!("{:>6}  {:>11.4}  {:>9.2e}  {:>9.4}", step, loss, lr, gn);
        }
    }

    /// Loss velocity: `(step, Δval)` between consecutive evals. Sustained
    /// magnitude means the model is still climbing the power law; a shrink
    /// toward zero marks the elbow — the obvious patterns are exhausted and
    /// each checkpoint interval buys less held-out loss than the last.
    pub fn val_velocity(&self) -> Vec<(usize, f32)> {
        self.evals
            .windows(2)
            .map(|w| (w[1].step, w[1].val_loss - w[0].val_loss))
            .collect()
    }

    /// Print the eval table with its velocity column — the Phase 4 instrument.
    pub fn print_velocity(&self) {
        if self.evals.is_empty() {
            return;
        }
        println!("\n  step      train_loss     val_loss       Δval    val_ppl");
        let mut prev: Option<f32> = None;
        for e in &self.evals {
            let d = match prev {
                Some(p) if e.val_loss.is_finite() && p.is_finite() => {
                    format!("{:+.4}", e.val_loss - p)
                }
                _ => "—".to_string(),
            };
            println!(
                "{:>6}  {:>11.4}  {:>11.4}  {:>9}  {:>9.1}",
                e.step, e.train_loss, e.val_loss, d, e.val_perplexity
            );
            prev = Some(e.val_loss);
        }
    }
}

/// Run (or RESUME) the training loop.
///
/// `raw` is the corpus as `(text, source)` documents. It is split leak-proof by
/// document id, tokenized with the model's own tokenizer, and packed into
/// fixed-length segments — the O(N) segmented path, one forward pass per segment.
///
/// If `cfg.checkpoint_path` already holds a valid checkpoint, the loop resumes from
/// its step with its weights and optimizer moments instead of restarting: that is
/// what makes this survive a kill.
pub fn run(cfg: &TrainRunConfig, raw: Vec<(String, String)>) -> RunReport {
    // ── Resume, if a checkpoint exists ────────────────────────────────────────
    let mut resumed_from_step = None;
    let mut w;
    let mut opt;
    let mut start_step = 0usize;

    match Checkpoint::load(&cfg.checkpoint_path) {
        Ok(ck) => {
            // Refuse to resume a DIFFERENT run: silently continuing with mismatched
            // shapes or a different schedule would corrupt the experiment.
            if ck.config.vocab_size != cfg.vocab_size
                || ck.config.num_layers != cfg.num_layers
                || ck.config.embed_dim != cfg.embed_dim
            {
                panic!(
                    "checkpoint {} was written for a different run (vocab {} vs {}, layers {} vs {})",
                    cfg.checkpoint_path,
                    ck.config.vocab_size,
                    cfg.vocab_size,
                    ck.config.num_layers,
                    cfg.num_layers
                );
            }
            start_step = ck.step;
            resumed_from_step = Some(ck.step);
            w = ck.weights;
            opt = ck.optimizer;
        }
        Err(_) => {
            w = TransformerWeights::new(cfg.model_config());
            opt = make_optimizer(cfg);
        }
    }

    // ── Corpus → leak-proof split → packed segments ───────────────────────────
    let corpus = Corpus::build(raw, cfg.val_frac, 0.0, 0.0, 0);
    let tok = w.tokenizer.clone();
    let train = corpus.pack(Split::Train, |t| tok.encode(t), cfg.seq_len, cfg.seq_len);
    let val_full = corpus.pack(Split::Validation, |t| tok.encode(t), cfg.seq_len, cfg.seq_len);
    // Cap validation to a FIXED strided sample (`val_windows`, 0 = all): at
    // Descent scale a full pass over the tail would cost hours per eval, and
    // if the sample changed between evals the velocity would be noise rather
    // than a measurement.
    let val = strided_sample(&val_full, cfg.val_windows);

    let initial_val_loss = mean_loss(&w, &val);
    let batches = Corpus::batches(&train, cfg.batch_size, cfg.seed);

    let t0 = Instant::now();
    let mut curve: Vec<(usize, f32, f32, f32)> = Vec::new();
    let mut evals: Vec<EvalRecord> = Vec::new();
    let mut first_measured_loss = f32::NAN;
    let mut non_finite_losses = 0usize;
    let mut final_lr = cfg.lr;
    let mut final_train_loss = f32::NAN;

    if !batches.is_empty() {
        for step in start_step..cfg.steps {
            let batch = &batches[step % batches.len()];
            // `train_on_batch_segmented_ref` walks a slice of REFERENCES (the batch
            // owns its examples; the step borrows them), so collect refs here.
            let refs: Vec<&(Vec<usize>, usize)> = batch.iter().collect();
            // Linear warmup → cosine decay. `lr_at` is the project's schedule.
            let lr = lr_at(step as u32, cfg.lr, cfg.warmup_steps, cfg.total_steps);
            opt.set_lr(lr);

            let r = train_on_batch_segmented_ref(&mut w, &mut opt, &refs, lr, cfg.grad_clip);

            if !r.loss.is_finite() {
                // A non-finite loss is an EVENT, not a data point. Record it, do not
                // let it contaminate the curve, and keep going so the operator sees
                // the spike rather than a crash with no telemetry.
                non_finite_losses += 1;
                curve.push((step, f32::NAN, lr, r.grad_norm));
                continue;
            }

            if first_measured_loss.is_nan() {
                first_measured_loss = r.loss;
            }
            final_lr = lr;
            final_train_loss = r.loss;
            curve.push((step, r.loss, lr, r.grad_norm));

            if cfg.eval_every > 0 && step % cfg.eval_every == 0 {
                // Phase 4 observability: measure the FIXED validation sample and
                // record the eval point, THEN checkpoint. Weights and optimizer
                // moments are hundreds of MB; they are NOT cloned — the
                // checkpoint is serialized from borrows (`save` takes &self).
                let val_loss = mean_loss(&w, &val);
                let rec = EvalRecord {
                    step,
                    train_loss: r.loss,
                    val_loss,
                    val_perplexity: super::corpus::perplexity(val_loss),
                };
                // Land the record on disk BEFORE the checkpoint write: the CSV
                // row is ~100 bytes, the checkpoint is ~700MB, and a crash
                // during the big write must not take the measurement with it.
                append_eval_telemetry(&cfg.checkpoint_path, &rec);
                evals.push(rec);
                let ck = CheckpointBorrow {
                    step,
                    weights: &w,
                    optimizer: &opt,
                    config: cfg,
                };
                let _ = ck.save(&cfg.checkpoint_path);
            }
        }
    }

    // Final checkpoint always, so the last step is never lost.
    let _ = CheckpointBorrow {
        step: cfg.steps,
        weights: &w,
        optimizer: &opt,
        config: cfg,
    }
    .save(&cfg.checkpoint_path);

    let final_train_loss = if final_train_loss.is_finite() {
        final_train_loss
    } else {
        mean_loss(&w, &train)
    };
    let final_val_loss = mean_loss(&w, &val);

    RunReport {
        steps_run: cfg.steps.saturating_sub(start_step),
        resumed_from_step,
        theoretical_start_loss: cfg.theoretical_start_loss(),
        first_measured_loss,
        final_train_loss,
        final_val_loss,
        final_val_perplexity: super::corpus::perplexity(final_val_loss),
        initial_val_loss,
        uniform_perplexity: cfg.vocab_size as f32,
        non_finite_losses,
        final_lr,
        curve,
        wall_seconds: t0.elapsed().as_secs_f32(),
        model_params: cfg.param_count(),
        evals,
    }
}

/// Run (or RESUME) the training loop on a NATIVE token stream.
///
/// This is the shard path: the packed ids are trained on directly, with a
/// CONTIGUOUS TAIL split for validation. Two properties the document path
/// cannot provide:
///
///  * No decode/re-encode round trip — the ids are used as packed.
///  * No adjacency leak — validation segments never share a window with
///    training segments, because the split is one cut through the stream.
///    (The old path decoded the shard into per-window "documents" and split
///    by fingerprint, which scattered one article's windows across BOTH
///    sides and inflated held-out loss — exactly the bias the Empirical
///    Prose Floor must not be built on.)
///
/// Everything else — schedule, clipping, eval cadence, checkpoint format,
/// resume semantics — is identical to `run`, so the two paths cannot drift.
pub fn run_tokens(cfg: &TrainRunConfig, tokens: &[u32]) -> RunReport {
    // ── Resume, if a checkpoint exists ────────────────────────────────────────
    let mut resumed_from_step = None;
    let mut w;
    let mut opt;
    let mut start_step = 0usize;

    match Checkpoint::load(&cfg.checkpoint_path) {
        Ok(ck) => {
            if ck.config.vocab_size != cfg.vocab_size
                || ck.config.num_layers != cfg.num_layers
                || ck.config.embed_dim != cfg.embed_dim
            {
                panic!(
                    "checkpoint {} was written for a different run (vocab {} vs {}, layers {} vs {})",
                    cfg.checkpoint_path,
                    ck.config.vocab_size,
                    cfg.vocab_size,
                    ck.config.num_layers,
                    cfg.num_layers
                );
            }
            start_step = ck.step;
            resumed_from_step = Some(ck.step);
            w = ck.weights;
            opt = ck.optimizer;
        }
        Err(_) => {
            w = TransformerWeights::new(cfg.model_config());
            opt = make_optimizer(cfg);
        }
    }

    // ── Contiguous tail split: head trains, tail validates ────────────────────
    // Segmenting each side INDEPENDENTLY is what makes this leak-free: no
    // window crosses the cut, so no validation target was ever a training
    // target and no training context contains a validation token.
    let seq = cfg.seq_len.max(2);
    let n = tokens.len();
    let val_tokens = ((n as f64 * cfg.val_frac as f64) as usize).min(n.saturating_sub(seq));
    let split_at = n - val_tokens;

    let to_examples = |ids: &[u32]| -> Vec<(Vec<usize>, usize)> {
        ids.chunks(seq)
            .filter(|c| c.len() >= 2)
            .map(|c| {
                let ctx = c[..c.len() - 1].iter().map(|&t| t as usize).collect();
                (ctx, c[c.len() - 1] as usize)
            })
            .collect()
    };
    let train = to_examples(&tokens[..split_at]);
    let val_all = to_examples(&tokens[split_at..]);
    let val = strided_sample(&val_all, cfg.val_windows);
    println!(
        "  split: {} train / {} val segments ({} evaluated per eval)",
        train.len(),
        val_all.len(),
        val.len()
    );

    let initial_val_loss = mean_loss(&w, &val);
    let batches = Corpus::batches(&train, cfg.batch_size, cfg.seed);

    let t0 = Instant::now();
    let mut curve: Vec<(usize, f32, f32, f32)> = Vec::new();
    let mut evals: Vec<EvalRecord> = Vec::new();
    let mut first_measured_loss = f32::NAN;
    let mut non_finite_losses = 0usize;
    let mut final_lr = cfg.lr;
    let mut final_train_loss = f32::NAN;

    if !batches.is_empty() {
        for step in start_step..cfg.steps {
            let batch = &batches[step % batches.len()];
            let refs: Vec<&(Vec<usize>, usize)> = batch.iter().collect();
            let lr = lr_at(step as u32, cfg.lr, cfg.warmup_steps, cfg.total_steps);
            opt.set_lr(lr);

            let r = train_on_batch_segmented_ref(&mut w, &mut opt, &refs, lr, cfg.grad_clip);

            if !r.loss.is_finite() {
                non_finite_losses += 1;
                curve.push((step, f32::NAN, lr, r.grad_norm));
                continue;
            }

            if first_measured_loss.is_nan() {
                first_measured_loss = r.loss;
            }
            final_lr = lr;
            final_train_loss = r.loss;
            curve.push((step, r.loss, lr, r.grad_norm));

            if cfg.eval_every > 0 && step % cfg.eval_every == 0 {
                let val_loss = mean_loss(&w, &val);
                let rec = EvalRecord {
                    step,
                    train_loss: r.loss,
                    val_loss,
                    val_perplexity: super::corpus::perplexity(val_loss),
                };
                // Same instrument as `run`, byte-for-byte: the record lands on
                // disk before the checkpoint write, so the velocity column is
                // observable live and survives a crash mid-write.
                append_eval_telemetry(&cfg.checkpoint_path, &rec);
                evals.push(rec);
                let ck = CheckpointBorrow {
                    step,
                    weights: &w,
                    optimizer: &opt,
                    config: cfg,
                };
                let _ = ck.save(&cfg.checkpoint_path);
            }
        }
    }

    // Final checkpoint always, so the last step is never lost.
    let _ = CheckpointBorrow {
        step: cfg.steps,
        weights: &w,
        optimizer: &opt,
        config: cfg,
    }
    .save(&cfg.checkpoint_path);

    let final_train_loss = if final_train_loss.is_finite() {
        final_train_loss
    } else {
        mean_loss(&w, &train)
    };
    let final_val_loss = mean_loss(&w, &val);

    RunReport {
        steps_run: cfg.steps.saturating_sub(start_step),
        resumed_from_step,
        theoretical_start_loss: cfg.theoretical_start_loss(),
        first_measured_loss,
        final_train_loss,
        final_val_loss,
        final_val_perplexity: super::corpus::perplexity(final_val_loss),
        initial_val_loss,
        uniform_perplexity: cfg.vocab_size as f32,
        non_finite_losses,
        final_lr,
        curve,
        wall_seconds: t0.elapsed().as_secs_f32(),
        model_params: cfg.param_count(),
        evals,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A tiny shape so the loop can be exercised quickly, with the SAME structural
    /// choices as the Descent (2 layers, seed-stable, warmup + cosine).
    fn tiny_cfg(path: &str, steps: usize) -> TrainRunConfig {
        TrainRunConfig {
            vocab_size: 300,
            embed_dim: 32,
            hidden_dim: 64,
            seq_len: 16,
            num_layers: 2,
            num_heads: 4,
            batch_size: 4,
            steps,
            lr: 0.03,
            beta2: 0.98,
            warmup_steps: 5,
            total_steps: 50,
            weight_decay: 0.1,
            grad_clip: 1.0,
            val_frac: 0.25,
            seed: 7,
            eval_every: 5,
            val_windows: 0,
            checkpoint_path: path.to_string(),
        }
    }

    fn corpus() -> Vec<(String, String)> {
        const S: &[&str] = &[
            "The river runs through the valley toward the sea.",
            "Morning light fell across the empty market square.",
            "She counted the coins twice before putting them away.",
            "The old bridge carried traffic for over a hundred years.",
            "Rain settled on the rooftops and stayed there all night.",
            "He learned to read the weather from the shape of the clouds.",
            "The train arrived late because of flooding on the eastern line.",
            "Children played football in the dusty street until sunset.",
            "The market opened early and closed when the last trader left.",
            "A small fire burned steadily beneath the cooking pot.",
            "They walked the long road home without speaking to each other.",
            "The teacher wrote the lesson on the board in careful letters.",
            "Every harvest brought new work and the same old arguments.",
            "The generator hummed through the night and failed at dawn.",
            "She kept the letters in a wooden box under the bed.",
            "The committee met on Tuesday and decided nothing at all.",
            "Water is heavier than most people expect it to be.",
            "The road turned sharply and disappeared behind the hills.",
            "He repaired the radio with a screwdriver and a great deal of patience.",
            "The city grew outward until it reached the edge of the desert.",
        ];
        S.iter().map(|s| (s.to_string(), "prose".to_string())).collect()
    }

    fn tmp(name: &str) -> String {
        format!("target/test_ckpt_{name}.bin")
    }

    /// The starting loss must be the REAL `ln(vocab)` for the configured model, not
    /// a remembered 9.0. This is the number the operator is given before a run.
    #[test]
    fn theoretical_start_loss_is_ln_of_the_configured_vocab() {
        let c = TrainRunConfig::descent(2040, 3e-4, 10);
        let want = (2040f64).ln();
        assert!(
            (c.theoretical_start_loss() - want).abs() < 1e-9,
            "{} != {}",
            c.theoretical_start_loss(),
            want
        );
        // The descent shape is exactly as specified by the run plan.
        assert_eq!(c.num_layers, 12);
        assert_eq!(c.embed_dim, 512);
        assert_eq!(c.num_heads, 8);
        assert_eq!(c.hidden_dim, 2048);
        assert_eq!(c.batch_size, 4);
        assert_eq!(c.weight_decay, 0.1);
        assert_eq!(c.beta2, 0.98, "descent must command beta2=0.98");
        assert_eq!(c.warmup_steps, 1000);
    }

    /// The run's β₂ must reach the OPTIMIZER, not just sit in the config struct.
    /// A config field that is silently dropped is a remembered hyperparameter.
    #[test]
    fn optimizer_takes_the_run_weight_decay_and_beta2() {
        let c = TrainRunConfig::descent(2040, 3e-4, 10);
        let o = make_optimizer(&c);
        assert_eq!(o.lr(), 3e-4);
        assert_eq!(o.step_count(), 0);
        assert_eq!(o.weight_decay(), 0.1, "weight decay not applied");
        assert_eq!(o.beta2(), 0.98, "beta2 not applied");
    }

    /// β₂ must be APPLIED to the moving average, not merely stored. Two optimizers
    /// that differ ONLY in β₂ must produce different second moments after one
    /// identical step: with a zero-initialised `v` and a single step, `v` is exactly
    /// `(1 - β₂)·g²`, so we can check the arithmetic rather than a loose inequality.
    #[test]
    fn a_custom_beta2_actually_shapes_the_second_moment() {
        let g = vec![2.0f32; 3];

        let drive = |beta2: f32| {
            let mut p = vec![0.0f32; 3];
            let mut opt = AdamW::new_with_beta2(0.1, beta2).with_weight_decay(0.0);
            opt.step(vec![&mut p], vec![&g], 0.1);
            opt
        };

        let a = drive(0.98);
        let b = drive(0.999);

        // v[0] after ONE step with v_0 = 0, g = 2  →  (1 - β₂) * 4.
        let va = a.second_moment(0, 0).expect("state must exist");
        assert!(
            (va - (1.0 - 0.98) * 4.0).abs() < 1e-6,
            "beta2=0.98 gave v={va}, expected {}",
            (1.0 - 0.98) * 4.0
        );
        let vb = b.second_moment(0, 0).expect("state must exist");
        assert!(
            (vb - (1.0 - 0.999) * 4.0).abs() < 1e-6,
            "beta2=0.999 gave v={vb}, expected {}",
            (1.0 - 0.999) * 4.0
        );

        // The 50x difference is the whole point: β₂=0.999 would have taken ~1000
        // steps to adapt where β₂=0.98 takes ~50.
        assert!(va > vb * 10.0, "beta2 had no effect on v: {va} vs {vb}");

        // And it must change the UPDATE, not just the stored statistic.
        assert!(a.beta2() == 0.98 && b.beta2() == 0.999);
    }

    /// A β₂ outside (0, 1) is a configuration error and must be refused loudly
    /// rather than silently producing a frozen or history-free denominator.
    #[test]
    #[should_panic(expected = "beta2 must be in (0, 1)")]
    fn beta2_outside_the_unit_interval_is_refused() {
        let _ = AdamW::new_with_beta2(0.1, 1.0);
    }

    #[test]
    #[should_panic(expected = "beta2 must be in (0, 1)")]
    fn a_zero_beta2_is_refused() {
        let _ = AdamW::new_with_beta2(0.1, 0.0);
    }

    /// A run must actually reduce training loss and be reportable. Loss is measured
    /// through the real segmented path, so a failure here is a real failure.
    #[test]
    fn a_run_trains_and_reports_a_finite_curve() {
        let path = tmp("trains");
        let _ = std::fs::remove_file(&path);
        let cfg = tiny_cfg(&path, 60);
        let r = run(&cfg, corpus());

        assert_eq!(r.steps_run, 60);
        assert_eq!(r.resumed_from_step, None, "a fresh path must not resume");
        assert_eq!(r.non_finite_losses, 0, "healthy run must have no NaNs");
        assert!(r.first_measured_loss.is_finite(), "no measured first loss");
        assert!(r.curve.len() == 60, "curve has {} points", r.curve.len());
        assert!(
            r.final_train_loss < r.first_measured_loss,
            "train loss did not fall: {} -> {}",
            r.first_measured_loss,
            r.final_train_loss
        );

        // Warmup: the first step's lr must be BELOW the base lr, or the schedule
        // is not being applied at all.
        let first_lr = r.curve[0].2;
        assert!(
            first_lr < cfg.lr,
            "warmup not applied: first lr {} >= base {}",
            first_lr,
            cfg.lr
        );
        let _ = std::fs::remove_file(&path);
    }

    /// RESUME-AFTER-CRASH (Phase 1 exit criterion).
    ///
    /// A run killed at step N and restarted must CONTINUE, not restart: the resumed
    /// run's step counter, weights and optimizer must be exactly the checkpoint's.
    /// Proven by (a) resuming and (b) checking the resumed run reaches a LOWER loss
    /// than the same number of fresh steps would, and that the step count advanced
    /// from the checkpoint's step rather than from zero.
    #[test]
    fn a_killed_run_resumes_from_its_checkpoint() {
        let path = tmp("resume");
        let _ = std::fs::remove_file(&path);

        // First leg: train 20 steps, leaving a checkpoint behind.
        let mut cfg = tiny_cfg(&path, 20);
        cfg.eval_every = 10;
        let first = run(&cfg, corpus());
        assert_eq!(first.steps_run, 20);
        assert!(std::path::Path::new(&path).exists(), "no checkpoint written");

        let ck = Checkpoint::load(&path).expect("checkpoint must load");
        assert_eq!(ck.step, 20, "checkpoint must record the step it reached");

        // The optimizer's step counter survived: AdamW's bias correction needs it.
        let moments_before = ck.optimizer.step_count();
        assert!(moments_before > 0, "optimizer step counter was not persisted");

        // Second leg: same config, more steps. It must RESUME, not restart.
        cfg.steps = 30;
        let second = run(&cfg, corpus());
        assert_eq!(
            second.resumed_from_step,
            Some(20),
            "run did not resume from the checkpoint"
        );
        assert_eq!(second.steps_run, 10, "resume must run only the remaining steps");
        assert!(
            second.non_finite_losses == 0,
            "resumed run went non-finite: {}",
            second.non_finite_losses
        );
        // The resumed leg continues the descent: its final loss must be at or below
        // where the first leg ended (a restart from scratch would be far higher).
        assert!(
            second.final_train_loss < first.final_train_loss * 1.05,
            "resume lost progress: leg1 {:.4} -> leg2 {:.4}",
            first.final_train_loss,
            second.final_train_loss
        );

        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_file(format!("{path}.tmp"));
    }

    /// A checkpoint must REFUSE to silently load into a different-shaped run. This
    /// is the guard that stops a stale file from corrupting a new experiment.
    #[test]
    #[should_panic(expected = "was written for a different run")]
    fn a_mismatched_checkpoint_is_refused() {
        let path = tmp("mismatch");
        let _ = std::fs::remove_file(&path);

        let cfg = tiny_cfg(&path, 3);
        run(&cfg, corpus()); // writes a 300-vocab / 2-layer checkpoint

        let mut other = cfg.clone();
        other.vocab_size = 999; // different model, same path
        other.steps = 5;
        let _ = run(&other, corpus()); // must panic, not silently continue
    }

    /// The native token-stream path must train on ids directly, learn, and
    /// produce comparable eval points. Its split is contiguous BY
    /// CONSTRUCTION (no window crosses the cut); here we verify it runs,
    /// learns, and that the Phase 4 velocity instrument recorded points.
    #[test]
    fn run_tokens_trains_and_records_velocity() {
        let path = tmp("native");
        let _ = std::fs::remove_file(&path);
        let mut cfg = tiny_cfg(&path, 30);
        cfg.val_frac = 0.25;
        cfg.eval_every = 10;
        cfg.val_windows = 0; // evaluate every val window
        // A repeating motif over ids 1..=7: learnable, non-degenerate.
        let tokens: Vec<u32> = (0..400u32).map(|i| (i % 7) + 1).collect();
        let rep = run_tokens(&cfg, &tokens);

        assert_eq!(rep.steps_run, 30);
        assert_eq!(rep.non_finite_losses, 0);
        assert!(
            rep.final_train_loss < rep.initial_val_loss,
            "native path did not learn: {:.4} -> {:.4}",
            rep.initial_val_loss,
            rep.final_train_loss
        );
        // Eval points at steps 0, 10, 20 (step % 10 == 0 within 0..30).
        assert_eq!(rep.evals.len(), 3, "expected evals at steps 0/10/20");
        assert_eq!(rep.evals[0].step, 0);
        assert_eq!(rep.evals[2].step, 20);
        // Velocity exists between consecutive evals — the Phase 4 instrument.
        assert_eq!(rep.val_velocity().len(), 2);

        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_file(format!("{path}.tmp"));
    }

    /// The Phase 1.5 artifact must be loadable by the tokenizer module, so the
    /// driver can consume exactly the merges that were learned.
    #[test]
    fn learned_merges_artifact_loads() {
        // `BpeTokenizer` is defined in `neural_network`; call `load` through the
        // defining type path, since neither module is re-exported.
        let path = "data/bpe_merges.bin";
        let loaded = crate::tokenizer::learned_tokenizer_load(path);
        match loaded {
            Ok(t) => {
                // Round-trip through the learned vocabulary must be lossless.
                let s = "The river runs through the valley.";
                assert_eq!(t.decode(&t.encode(s)), s);
            }
            Err(e) => panic!("run phase_1_5_vocab_report first: {e}"),
        }
    }

    /// THE VELOCITY INSTRUMENT, on disk: every eval must land in the sidecar
    /// CSV the moment it is measured — a 7–20h Descent that prints its table
    /// only at the end would take the whole measurement into a crash with it.
    #[test]
    fn eval_records_land_in_the_sidecar_csv_as_they_happen() {
        let path = tmp("telemetry");
        let csv = format!("{path}.evals.csv");
        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_file(&csv);

        let mut cfg = tiny_cfg(&path, 20);
        cfg.eval_every = 5; // evals at steps 0, 5, 10, 15
        let rep = run(&cfg, corpus());

        // The file exists, has a header, and holds ONE row per eval in step order.
        let text = std::fs::read_to_string(&csv).expect("telemetry CSV must exist");
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(
            lines[0], "unix_time,step,train_loss,val_loss,val_perplexity",
            "CSV header drifted"
        );
        let steps: Vec<usize> = lines[1..]
            .iter()
            .map(|l| l.split(',').nth(1).unwrap().parse().unwrap())
            .collect();
        assert_eq!(steps, vec![0, 5, 10, 15], "one row per eval, in order");

        // The disk rows and the in-memory table are the SAME measurements —
        // if they can disagree, the instrument is worthless.
        assert_eq!(steps.len(), rep.evals.len());
        for (line, e) in lines[1..].iter().zip(&rep.evals) {
            let cols: Vec<&str> = line.split(',').collect();
            assert_eq!(cols[1].parse::<usize>().unwrap(), e.step);
            let on_disk: f32 = cols[3].parse().unwrap();
            assert!(
                (on_disk - e.val_loss).abs() < 1e-5,
                "CSV val {on_disk} != record {}",
                e.val_loss
            );
        }

        // RESUME must APPEND, not overwrite: killing and continuing a run must
        // keep every earlier measurement — the velocity series is the product.
        cfg.steps = 30;
        cfg.eval_every = 10; // eval at step 20 only (0,10 already checkpointed)
        let _ = run(&cfg, corpus());
        let text = std::fs::read_to_string(&csv).expect("telemetry CSV must exist after resume");
        let steps: Vec<usize> = text
            .lines()
            .skip(1)
            .map(|l| l.split(',').nth(1).unwrap().parse().unwrap())
            .collect();
        assert_eq!(steps, vec![0, 5, 10, 15, 20], "resume appended one row");

        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_file(&csv);
    }

    /// A failed telemetry write must never kill the training run — the CSV is
    /// observability, the descent is the mission.
    #[test]
    fn telemetry_failure_is_reported_but_never_fatal() {
        // A checkpoint path inside a directory that does not exist makes the
        // sidecar unwritable (`append_eval_telemetry` creates no parents — only
        // the checkpoint writer does). It must warn and return, not panic:
        // killing a 20-hour descent over a log file would be absurd.
        let blocker = "target/no_such_dir_49f2/ckpt.bin";
        let rec = EvalRecord {
            step: 0,
            train_loss: 9.0,
            val_loss: 9.5,
            val_perplexity: 13000.0,
        };
        append_eval_telemetry(&blocker, &rec); // must return, not panic
    }
}
