// src/train/mod.rs
// Training: real backpropagation + AdamW over the Transformer.
//
// Increment 4 replaces the old `train_step` stub (which computed a loss and
// updated NOTHING) with a full reverse pass. The public entry point is
// `train_on_batch`, which averages gradients over a batch of next-token
// examples, clips them, and applies an AdamW update.

pub mod backprop;
pub mod optimizer;
#[cfg(test)]
pub mod bench;
pub mod corpus;
/// The Descent — a configurable, observable pretraining driver with checkpointing
/// and resume-after-crash.
pub mod driver;
pub mod learn;
/// Foundation #2 — offline-tokenized, memory-mapped `u32` token shards.
pub mod shard;
/// Stream Beta — the synthetic CONTROL. Deterministic generators with a held-out
/// split, so "the model is learning" is falsifiable before real text is involved.
pub mod synth;
/// Foundation #3 — the preallocated activation pool (the arteries).
/// Phase Gamma — deterministic row-parallel dispatch for the GEMM kernels.
pub mod parallel;
/// Foundation #3 — the preallocated activation pool (the arteries).
pub mod pool;

#[allow(unused_imports)]
pub use backprop::{
    forward_loss_grads, forward_loss_grads_into, forward_loss_grads_segmented,
    forward_loss_grads_segmented_into, forward_loss_only, forward_loss_only_segmented,
    param_tensors_mut, Grads,
};
#[allow(unused_imports)]
pub use optimizer::{lr_at, AdamW};

use crate::neural_network::TransformerWeights;
/// Phase Alpha (c7): batch trainers hold ONE `Vec<LayerTrace>` per step so the
/// per-layer activation buffers are allocated once per batch, not once per
/// example/segment.
use backprop::{BwdScratch, HeadScratch, LayerTrace};

/// Result of a single optimisation step.
#[derive(Debug, Clone, Copy)]
pub struct TrainStepResult {
    /// Mean cross-entropy over the batch (BEFORE the update).
    pub loss: f32,
    /// Global gradient norm before clipping.
    pub grad_norm: f32,
    /// L2 norm of the applied parameter update.
    pub update_norm: f32,
    /// Number of examples actually used (empty contexts are skipped).
    pub examples: usize,
}

/// One AdamW step over a batch of `(context, target)` next-token examples.
///
/// `max_grad_norm` clips the averaged gradient by global norm (0 = no clipping).
///
/// Convenience form over an owned slice. It performs **no** example copying: it
/// borrows each element and delegates to [`train_on_batch_ref`]. Hot callers that
/// already hold indices (the `/brain/train` handler) build a
/// `Vec<&(Vec<usize>, usize)>` and call `train_on_batch_ref` directly so not even
/// the pointer vector's element data is touched.
pub fn train_on_batch(
    w: &mut TransformerWeights,
    opt: &mut AdamW,
    batch: &[(Vec<usize>, usize)],
    lr: f32,
    max_grad_norm: f32,
) -> TrainStepResult {
    let refs: Vec<&(Vec<usize>, usize)> = batch.iter().collect();
    train_on_batch_ref(w, opt, &refs, lr, max_grad_norm)
}

/// Phase Gamma: one AdamW step over a batch of **references** to examples.
///
/// The batch is `&[&(Vec<usize>, usize)]`, so a caller moves pointers rather than
/// cloning `Vec<usize>` context windows (each up to `seq_len` usizes). This is the
/// "move pointers, not data" path used by training.
///
/// Numerically identical to [`train_on_batch`]: examples are visited in the same
/// order and gradients accumulated the same way, so convergence behaviour and the
/// finite-difference gradient checks are unchanged.
pub fn train_on_batch_ref(
    w: &mut TransformerWeights,
    opt: &mut AdamW,
    batch: &[&(Vec<usize>, usize)],
    lr: f32,
    max_grad_norm: f32,
) -> TrainStepResult {
    let mut grads = Grads::zeros_like(w);
    let mut loss_sum = 0.0f32;
    let mut count = 0usize;
    // Phase Alpha (c7): ONE activation pool for the whole batch. Every example in
    // the batch borrows the same `Vec<LayerTrace>`, so examples 2..N reuse example
    // 1's heap blocks instead of re-allocating ~11 buffers each.
    let mut traces: Vec<LayerTrace> = Vec::new();
    // Phase Alpha (c1b): ONE reverse-pass scratch for the batch, paired with the
    // forward `traces` above. Its per-layer buffers are allocated on the first
    // example and reused by every example after that, so the reverse pass performs
    // no heap allocation for the rest of the batch.
    let mut scratch = BwdScratch::new();
    // Foundation #5: ONE head scratch for the whole batch. Its `logits`/`dlogits`
    // are VOCAB-sized (2 × 200 KB at v = 50,000) and allocated on the first example
    // only; every example after that overwrites them in place.
    let mut head = HeadScratch::new();

    for ex in batch {
        let (ctx, tgt) = (&ex.0, ex.1);
        if ctx.is_empty() {
            continue;
        }
        // Phase Theta: accumulate IN PLACE — one `Grads` per step, not per example.
        let loss = forward_loss_grads_into(w, ctx, tgt, &mut grads, &mut traces, &mut scratch, &mut head);
        if !loss.is_finite() {
            continue;
        }
        loss_sum += loss;
        count += 1;
    }

    if count == 0 {
        return TrainStepResult { loss: 0.0, grad_norm: 0.0, update_norm: 0.0, examples: 0 };
    }

    grads.scale(1.0 / count as f32);
    let grad_norm = if max_grad_norm > 0.0 {
        grads.clip_global_norm(max_grad_norm)
    } else {
        grads.l2_norm()
    };

    let params = param_tensors_mut(w);
    let gts = grads.tensors();
    let update_norm = opt.step(params, gts, lr);

    TrainStepResult {
        loss: loss_sum / count as f32,
        grad_norm,
        update_norm,
        examples: count,
    }
}

/// Phase Delta: partition a document's token stream into contiguous,
/// non-overlapping segments of at most `seq_len` tokens.
///
/// Every token lands in EXACTLY ONE segment, so each token is processed by
/// exactly one forward pass during training. That is what turns the sliding
/// window's O(N·W) work (each window re-reading the whole prefix) into O(N).
/// A trailing run shorter than 2 tokens is dropped — it admits no next-token
/// prediction.
pub fn segments_of(tokens: &[usize], seq_len: usize) -> Vec<Vec<usize>> {
    let mut out = Vec::new();
    if seq_len < 2 {
        return out;
    }
    let mut i = 0usize;
    while i + 1 < tokens.len() {
        let end = (i + seq_len).min(tokens.len());
        if end - i >= 2 {
            out.push(tokens[i..end].to_vec());
        }
        i = end;
    }
    out
}

/// Phase Delta: one AdamW step over a batch of *segments*.
///
/// Each segment contributes the mean all-position loss/gradient from a SINGLE
/// forward pass (`forward_loss_grads_segmented`). The batch reduction —
/// sum gradients, divide by the number of segments, clip, AdamW — is identical
/// to [`train_on_batch_ref`], so determinism and the optimizer schedule are
/// unchanged; only the per-example forward is different (and far cheaper).
pub fn train_on_batch_segmented_ref(
    w: &mut TransformerWeights,
    opt: &mut AdamW,
    batch: &[&(Vec<usize>, usize)],
    lr: f32,
    max_grad_norm: f32,
) -> TrainStepResult {
    let mut grads = Grads::zeros_like(w);
    let mut loss_sum = 0.0f32;
    let mut count = 0usize;
    // Phase Alpha (c7): ONE activation pool for the whole batch of segments. The
    // `pool.ensure`-style call happens once per BATCH, never once per segment, so a
    // B-segment step allocates the layer buffers a single time.
    let mut traces: Vec<LayerTrace> = Vec::new();
    // Phase Alpha (c1b): ONE reverse-pass scratch for the batch of segments, paired
    // with the forward `traces` above. `BwdScratch::ensure` runs on the first
    // segment and is a no-op for every segment after it.
    let mut scratch = BwdScratch::new();
    // Foundation #5: ONE head scratch for the whole batch of segments, paired with
    // the scratch above.
    let mut head = HeadScratch::new();

    for ex in batch {
        let seg = &ex.0;
        if seg.len() < 2 {
            continue;
        }
        // Phase Theta: accumulate IN PLACE — one `Grads` per step, not per segment.
        let loss =
            forward_loss_grads_segmented_into(w, seg, &mut grads, &mut traces, &mut scratch, &mut head);
        if !loss.is_finite() {
            continue;
        }
        loss_sum += loss;
        count += 1;
    }

    if count == 0 {
        return TrainStepResult { loss: 0.0, grad_norm: 0.0, update_norm: 0.0, examples: 0 };
    }

    grads.scale(1.0 / count as f32);
    let grad_norm = if max_grad_norm > 0.0 {
        grads.clip_global_norm(max_grad_norm)
    } else {
        grads.l2_norm()
    };

    let params = param_tensors_mut(w);
    let gts = grads.tensors();
    let update_norm = opt.step(params, gts, lr);

    TrainStepResult {
        loss: loss_sum / count as f32,
        grad_norm,
        update_norm,
        examples: count,
    }
}

/// One planned optimisation step: the example indices to feed, and which epoch
/// the step belongs to.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlannedStep {
    /// Indices into the example list for this batch.
    pub batch: Vec<usize>,
    /// Zero-based epoch this step falls in.
    pub epoch: usize,
}

/// Plan an epoch-based training run as a flat list of steps.
///
/// WHY THIS IS A PURE FUNCTION
/// ---------------------------
/// Coverage ("did we see the whole corpus?") and determinism ("same seed ⇒ same
/// order") are properties of the *order examples are visited*, which is exactly
/// what this returns. Keeping it pure and side-effect-free makes both properties
/// unit-testable without standing up the server or touching weights.
///
/// Guarantees:
///   * every index in `0..n` appears at least once per `epochs` (full coverage);
///   * the order is re-shuffled at every epoch boundary, deterministically from
///     `seed` mixed with the epoch number;
///   * the final batch of an epoch is short only when `n` is not a multiple of
///     `batch_size` — no index is skipped and none is invented.
///
/// `shuffle` is injected so tests (and callers) can pick the shuffle; production
/// uses [`corpus::Corpus::shuffle_indices`].
pub fn plan_epochs<F>(n: usize, batch_size: usize, epochs: usize, seed: u64, shuffle: F) -> Vec<PlannedStep>
where
    F: Fn(&mut [usize], u64),
{
    let mut out = Vec::new();
    if n == 0 || batch_size == 0 || epochs == 0 {
        return out;
    }
    let batch_size = batch_size.max(1);
    let mut idx: Vec<usize> = (0..n).collect();
    for epoch in 0..epochs {
        shuffle(&mut idx, seed.wrapping_add(epoch as u64));
        let mut start = 0usize;
        while start < n {
            let end = (start + batch_size).min(n);
            out.push(PlannedStep { batch: idx[start..end].to_vec(), epoch });
            start = end;
        }
    }
    out
}

/// Assign every example to one of `n_buckets` length buckets.
///
/// Rank-based (equal-count), not fixed-width: indices are ordered by
/// `(length, index)` and split into contiguous groups of near-equal size, so every
/// bucket holds a similar number of examples and no bucket is left starved. That
/// keeps batches full while keeping each bucket's length range narrow.
///
/// Deterministic: identical `lengths` ⇒ identical assignment. Ties break on the
/// index, so equal-length examples are still ordered reproducibly.
pub fn length_buckets(lengths: &[usize], n_buckets: usize) -> Vec<usize> {
    let n = lengths.len();
    let mut bucket = vec![0usize; n];
    if n == 0 || n_buckets <= 1 {
        return bucket;
    }
    let nb = n_buckets.min(n);
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| lengths[a].cmp(&lengths[b]).then(a.cmp(&b)));
    for (rank, &i) in order.iter().enumerate() {
        bucket[i] = (rank * nb) / n;
    }
    bucket
}

/// Phase Gamma planner: length-bucketed, deterministic, seeded epoch plan.
///
/// Unlike [`plan_epochs`], which shuffles the whole index list (mixing very short
/// and very long sequences into the same batch), this groups examples by token
/// length and emits batches that **never cross a bucket boundary**. Every batch
/// therefore contains sequences of near-equal length, which:
///   * minimises zero padding in any padded/vectorised kernel (a short sequence is
///     never padded up to the longest sequence in the corpus);
///   * hands the allocator same-sized activation buffers batch after batch.
///
/// Guarantees (the same contract as [`plan_epochs`], so convergence proofs hold):
///   * every index in `0..lengths.len()` appears exactly once per epoch;
///   * order is re-shuffled at every epoch boundary and inside every bucket,
///     deterministically from `(seed, epoch, bucket)`;
///   * same inputs ⇒ same plan, across processes and platforms.
///
/// `shuffle` is injected exactly as in [`plan_epochs`]; production passes
/// [`corpus::Corpus::shuffle_indices`].
pub fn plan_epochs_bucketed<F>(
    lengths: &[usize],
    batch_size: usize,
    epochs: usize,
    n_buckets: usize,
    seed: u64,
    shuffle: F,
) -> Vec<PlannedStep>
where
    F: Fn(&mut [usize], u64),
{
    let n = lengths.len();
    let mut out = Vec::new();
    if n == 0 || batch_size == 0 || epochs == 0 {
        return out;
    }
    let batch_size = batch_size.max(1);
    // Bucket-fill guard (Phase Epsilon): a bucket must be able to fill at least
    // one whole batch, otherwise bucketing FRAGMENTS the run into batch-of-1
    // steps — the exact waste we are trying to remove. `n_buckets` is therefore an
    // UPPER bound: if the corpus is too small to honour it with full batches, fewer
    // (larger) buckets are used, collapsing to a single flat bucket when needed.
    let nb = n_buckets.max(1).min((n / batch_size).max(1));
    let bucket = length_buckets(lengths, nb);
    // Group indices by bucket (ascending index), so an unshuffled member list
    // depends only on `lengths`.
    let mut groups: Vec<Vec<usize>> = vec![Vec::new(); nb];
    for (i, &b) in bucket.iter().enumerate() {
        groups[b].push(i);
    }
    for epoch in 0..epochs {
        for (bidx, g) in groups.iter_mut().enumerate() {
            // Mix epoch and bucket into the seed so each (epoch, bucket) is an
            // independent permutation, yet the whole plan is reproducible from one
            // seed. The odd multiplier is the SplitMix64 golden-ratio constant.
            let s = seed
                .wrapping_add(epoch as u64)
                .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                .wrapping_add(bidx as u64);
            shuffle(g, s);
            let mut start = 0usize;
            while start < g.len() {
                let end = (start + batch_size).min(g.len());
                out.push(PlannedStep { batch: g[start..end].to_vec(), epoch });
                start = end;
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::neural_network::TransformerConfig;

    /// A deliberately tiny model so finite differences are fast.
    fn tiny() -> TransformerWeights {
        let cfg = TransformerConfig {
            vocab_size: 24,
            embed_dim: 8,
            hidden_dim: 16,
            seq_len: 8,
            num_layers: 1,
            num_heads: 2,
            head_dim: 4,
        };
        TransformerWeights::new(cfg)
    }

    fn loss_of(w: &TransformerWeights, ctx: &[usize], tgt: usize) -> f32 {
        forward_loss_grads(w, ctx, tgt).0
    }

    /// Read one parameter element (borrow is scoped so `w` stays usable).
    fn get_param(w: &mut TransformerWeights, t: usize, i: usize) -> f32 {
        param_tensors_mut(w)[t][i]
    }

    fn set_param(w: &mut TransformerWeights, t: usize, i: usize, v: f32) {
        param_tensors_mut(w)[t][i] = v;
    }

    #[test]
    fn gradients_are_finite_and_follow_ce_structure() {
        let w = tiny();
        let (loss, g) = forward_loss_grads(&w, &[1, 2, 3, 4], 5);
        assert!(loss.is_finite() && loss > 0.0);
        for t in g.tensors() {
            assert!(t.iter().all(|x| x.is_finite()), "non-finite gradient");
        }
        // Cross-entropy gradients are softmax - onehot, so the logit-space
        // gradient must sum to ~0 over the vocabulary.
        let s: f32 = g.output_proj.iter().sum();
        assert!(s.abs() < 1e-3, "output_proj grad sum = {s}");
    }

    /// The gold-standard correctness check: analytic gradients vs central
    /// finite differences on a sample of parameters across every tensor.
    #[test]
    fn backprop_matches_finite_differences() {
        let ctx = vec![1usize, 5, 3, 7];
        let tgt = 11usize;
        let mut w = tiny();

        // Analytic gradients (cloned so `w` can be mutated below).
        let analytic: Vec<Vec<f32>> = {
            let (_l, g) = forward_loss_grads(&w, &ctx, tgt);
            g.tensors().into_iter().cloned().collect()
        };

        // Sample positions across all parameter tensors.
        let positions: Vec<(usize, usize)> = {
            let pts = param_tensors_mut(&mut w);
            let mut pos = Vec::new();
            for (t, p) in pts.iter().enumerate() {
                let n = p.len();
                let step = (n / 5).max(1);
                let mut i = 0;
                while i < n {
                    pos.push((t, i));
                    i += step;
                }
            }
            pos
        };

        let eps = 1e-3f32;
        let mut max_abs = 0.0f32;
        let mut worst = (0usize, 0usize, 0.0f32, 0.0f32);
        let mut checks = 0usize;
        for (t, i) in positions {
            let orig = get_param(&mut w, t, i);
            set_param(&mut w, t, i, orig + eps);
            let lp = loss_of(&w, &ctx, tgt);
            set_param(&mut w, t, i, orig - eps);
            let lm = loss_of(&w, &ctx, tgt);
            set_param(&mut w, t, i, orig);

            let numeric = (lp - lm) / (2.0 * eps);
            let a = analytic[t][i];
            let abs = (numeric - a).abs();
            if abs > max_abs {
                max_abs = abs;
                worst = (t, i, numeric, a);
            }
            checks += 1;
        }

        assert!(checks >= 20, "too few gradient checks: {checks}");
        // Central differences in f32 carry ~1e-4 absolute noise (loss ≈ ln(chance) ≈ 3).
        // Anything beyond a few 1e-3 indicates a genuine gradient error.
        assert!(
            max_abs < 5e-3,
            "max abs gradient error {max_abs} at tensor={} idx={} (numeric={}, analytic={})",
            worst.0,
            worst.1,
            worst.2,
            worst.3
        );
    }

    /// Phase Delta: segments partition the token stream — contiguous, each token
    /// in exactly one segment, each segment ≤ seq_len and ≥ 2 tokens.
    #[test]
    fn segments_of_partition_the_stream() {
        let tokens: Vec<usize> = (0..100).map(|i| (i * 7) % 30).collect();
        let segs = segments_of(&tokens, 16);
        // Contiguous, order-preserving, lossless.
        let flat: Vec<usize> = segs.iter().flatten().copied().collect();
        assert_eq!(flat, tokens, "segments must reconstruct the stream exactly");
        for s in &segs {
            assert!(s.len() <= 16 && s.len() >= 2, "bad segment length {}", s.len());
        }
        // 100 tokens / 16 ⇒ 6 full segments + a 4-token tail = 7.
        assert_eq!(segs.len(), 7);

        // A trailing single token admits no prediction and is dropped.
        let tail: Vec<usize> = (0..17).collect();
        let segs2 = segments_of(&tail, 16);
        assert_eq!(segs2.len(), 1);
        assert_eq!(segs2[0].len(), 16);

        // Degenerate inputs.
        assert!(segments_of(&[], 16).is_empty());
        assert!(segments_of(&[1], 16).is_empty());
        assert!(segments_of(&[1, 2, 3], 1).is_empty());
    }

    /// Phase Delta gold-standard check: all-position analytic gradients must match
    /// central finite differences of the all-position loss.
    #[test]
    fn segmented_backprop_matches_finite_differences() {
        let seg = vec![1usize, 5, 3, 7, 2, 6];
        let mut w = tiny(); // seq_len = 8, so the whole segment fits in one pass

        let analytic: Vec<Vec<f32>> = {
            let (_l, g) = forward_loss_grads_segmented(&w, &seg);
            g.tensors().into_iter().cloned().collect()
        };

        let positions: Vec<(usize, usize)> = {
            let pts = param_tensors_mut(&mut w);
            let mut pos = Vec::new();
            for (t, p) in pts.iter().enumerate() {
                let n = p.len();
                let step = (n / 5).max(1);
                let mut i = 0;
                while i < n {
                    pos.push((t, i));
                    i += step;
                }
            }
            pos
        };

        let eps = 1e-3f32;
        let mut max_abs = 0.0f32;
        let mut worst = (0usize, 0usize, 0.0f32, 0.0f32);
        let mut checks = 0usize;
        for (t, i) in positions {
            let orig = get_param(&mut w, t, i);
            set_param(&mut w, t, i, orig + eps);
            let lp = forward_loss_only_segmented(&w, &seg);
            set_param(&mut w, t, i, orig - eps);
            let lm = forward_loss_only_segmented(&w, &seg);
            set_param(&mut w, t, i, orig);

            let numeric = (lp - lm) / (2.0 * eps);
            let a = analytic[t][i];
            let abs = (numeric - a).abs();
            if abs > max_abs {
                max_abs = abs;
                worst = (t, i, numeric, a);
            }
            checks += 1;
        }

        assert!(checks >= 20, "too few gradient checks: {checks}");
        assert!(
            max_abs < 5e-3,
            "segmented max abs gradient error {max_abs} at tensor={} idx={} (numeric={}, analytic={})",
            worst.0,
            worst.1,
            worst.2,
            worst.3
        );
    }

    /// Phase Delta: segmented training actually reduces the all-position loss.
    #[test]
    fn segmented_training_reduces_loss() {
        let seg = vec![1usize, 2, 3, 4, 5, 6, 7, 3];
        let mut w = tiny();
        let mut opt = AdamW::new(0.05).with_weight_decay(0.0);
        let first = forward_loss_only_segmented(&w, &seg);
        assert!(first.is_finite() && first > 0.0);

        let ex = (seg.clone(), 0usize);
        let mut last = first;
        for _ in 0..80 {
            let r = train_on_batch_segmented_ref(&mut w, &mut opt, &[&ex], 0.05, 1.0);
            last = r.loss;
        }
        assert!(
            last < first * 0.9,
            "segmented loss did not drop enough: first={first:.4} last={last:.4}"
        );
    }

    /// Phase Delta: the segmented loss must equal the MEAN of the single-position
    /// losses it replaces, so the objective is unchanged — just computed once per
    /// segment instead of once per window.
    #[test]
    fn segmented_loss_is_mean_of_position_losses() {
        let seg = vec![2usize, 4, 6, 1, 3, 5];
        let w = tiny();
        // Reproduce the per-position losses the sliding window would compute.
        let mut sum = 0.0f32;
        for p in 0..seg.len() - 1 {
            sum += forward_loss_only(&w, &seg[..=p], seg[p + 1]);
        }
        let mean = sum / (seg.len() - 1) as f32;
        let seg_loss = forward_loss_only_segmented(&w, &seg);
        assert!(
            (mean - seg_loss).abs() < 1e-5,
            "segmented loss {seg_loss} != mean of position losses {mean}"
        );
    }

    #[test]
    fn training_reduces_loss_on_a_fixed_example() {
        let ctx = vec![1usize, 2, 3];
        let tgt = 9usize;
        let mut w = tiny();
        let mut opt = AdamW::new(0.05).with_weight_decay(0.0);

        let first = forward_loss_grads(&w, &ctx, tgt).0;
        let mut last = first;
        for _ in 0..80 {
            let r = train_on_batch(&mut w, &mut opt, &[(ctx.clone(), tgt)], 0.05, 1.0);
            last = r.loss;
        }
        assert!(
            last < first * 0.75,
            "loss did not drop enough: first={first:.4} last={last:.4}"
        );
    }

    #[test]
    fn training_actually_changes_weights() {
        let ctx = vec![2usize, 4, 6];
        let tgt = 8usize;
        let mut w = tiny();
        let before: Vec<f32> = param_tensors_mut(&mut w)
            .into_iter()
            .map(|p| p.iter().map(|x| x.abs()).sum::<f32>())
            .collect();

        let mut opt = AdamW::new(0.05).with_weight_decay(0.0);
        train_on_batch(&mut w, &mut opt, &[(ctx, tgt)], 0.05, 1.0);

        let after: Vec<f32> = param_tensors_mut(&mut w)
            .into_iter()
            .map(|p| p.iter().map(|x| x.abs()).sum::<f32>())
            .collect();
        assert_ne!(before, after, "no parameter changed after a training step");
    }

    #[test]
    fn empty_batch_is_a_noop() {
        let mut w = tiny();
        let mut opt = AdamW::new(0.05);
        let r = train_on_batch(&mut w, &mut opt, &[], 0.05, 1.0);
        assert_eq!(r.examples, 0);
        assert_eq!(r.loss, 0.0);
    }

    /// HOLDOUT SANITY (requested check), aggressive regime: training hard on
    /// example A must improve A and must NOT corrupt the model (no NaN/inf).
    ///
    /// Note what this test does and does not claim. An AGGRESSIVE single-example
    /// run (lr 0.05 x 60) legitimately makes the model *confidently wrong* on a
    /// disjoint example — that is overfitting/overconfidence, not a gradient bug
    /// (see `backprop_matches_finite_differences`). The requirement here is only
    /// that loss stays FINITE and BOUNDED.
    #[test]
    fn aggressive_training_on_a_keeps_holdout_b_finite() {
        let a_ctx = vec![1usize, 2];
        let a_tgt = 5usize;
        let b_ctx = vec![9usize, 9];
        let b_tgt = 3usize;

        let mut w = tiny();
        let a_before = loss_of(&w, &a_ctx, a_tgt);
        let b_before = loss_of(&w, &b_ctx, b_tgt);
        assert!(b_before.is_finite());

        let mut opt = AdamW::new(0.05).with_weight_decay(0.0);
        for _ in 0..60 {
            train_on_batch(&mut w, &mut opt, &[(a_ctx.clone(), a_tgt)], 0.05, 1.0);
        }

        let a_after = loss_of(&w, &a_ctx, a_tgt);
        let b_after = loss_of(&w, &b_ctx, b_tgt);
        assert!(
            a_after < a_before * 0.5,
            "A did not improve: {a_before:.4} -> {a_after:.4}"
        );
        assert!(b_after.is_finite(), "B became non-finite after training on A");
        // Divergence guard: confident-wrong is bounded, not unbounded.
        assert!(b_after < 100.0, "B diverged: {b_before:.4} -> {b_after:.4}");
    }

    /// HOLDOUT SANITY, PRACTICAL regime: at a realistic learning rate, training
    /// on A must not damage a held-out example B. This is the property that
    /// matters for ATLAS's online learning.
    #[test]
    fn gentle_training_does_not_damage_holdout_b() {
        let a_ctx = vec![1usize, 2];
        let a_tgt = 5usize;
        let b_ctx = vec![9usize, 9];
        let b_tgt = 3usize;

        let mut w = tiny();
        let a_before = loss_of(&w, &a_ctx, a_tgt);
        let b_before = loss_of(&w, &b_ctx, b_tgt);

        let mut opt = AdamW::new(1e-3).with_weight_decay(0.0);
        for _ in 0..30 {
            train_on_batch(&mut w, &mut opt, &[(a_ctx.clone(), a_tgt)], 1e-3, 1.0);
        }

        let a_after = loss_of(&w, &a_ctx, a_tgt);
        let b_after = loss_of(&w, &b_ctx, b_tgt);
        assert!(a_after < a_before, "A did not improve at lr=1e-3: {a_before:.4} -> {a_after:.4}");
        assert!(
            b_after < b_before * 1.5,
            "gentle training damaged holdout B: {b_before:.4} -> {b_after:.4}"
        );
    }

    /// GENERALISATION (the key non-memorisation check): learn the rule
    /// `target = (last_context_token + 1) mod K` on a train split, then verify
    /// UNSEEN contexts of the same rule improve too. Memorising one example
    /// cannot produce this.
    #[test]
    fn learns_a_rule_and_generalises_to_holdout() {
        let k = 8usize;
        let contexts: Vec<Vec<usize>> = (0..64usize)
            .map(|i| vec![(i * 3 + 1) % k, (i * 5 + 2) % k, (i * 7 + 3) % k])
            .collect();
        let rule = |c: &[usize]| (c[c.len() - 1] + 1) % k;

        let mut w = TransformerWeights::new(TransformerConfig {
            vocab_size: k,
            embed_dim: 16,
            hidden_dim: 32,
            seq_len: 8,
            num_layers: 2,
            num_heads: 2,
            head_dim: 8,
        });
        let mut opt = AdamW::new(0.03).with_weight_decay(0.0);

        let train_set: Vec<(Vec<usize>, usize)> = contexts[..48]
            .iter()
            .map(|c| (c.clone(), rule(c)))
            .collect();
        let holdout: Vec<(Vec<usize>, usize)> = contexts[48..]
            .iter()
            .map(|c| (c.clone(), rule(c)))
            .collect();

        let mean = |w: &TransformerWeights, set: &[(Vec<usize>, usize)]| {
            set.iter().map(|(c, t)| loss_of(w, c, *t)).sum::<f32>() / set.len() as f32
        };
        let tr0 = mean(&w, &train_set);
        let ho0 = mean(&w, &holdout);

        for epoch in 0..800 {
            let (c, t) = &train_set[epoch % train_set.len()];
            train_on_batch(&mut w, &mut opt, &[(c.clone(), *t)], 0.03, 1.0);
        }

        let tr1 = mean(&w, &train_set);
        let ho1 = mean(&w, &holdout);
        let uniform = (k as f32).ln();

        assert!(tr1 < tr0, "train loss did not improve: {tr0:.4} -> {tr1:.4}");
        assert!(
            ho1 < ho0 * 0.9,
            "no generalisation to unseen contexts: holdout {ho0:.4} -> {ho1:.4}"
        );
        assert!(
            tr1 < uniform,
            "train loss {tr1:.4} never beat uniform {uniform:.4}"
        );
    }

    /// CHECKPOINT ROUND-TRIP (the "restart the process" check, done at the
    /// serialization boundary): a reloaded checkpoint must reproduce the exact
    /// loss, both before and after training.
    #[test]
    fn checkpoint_round_trip_preserves_and_retains_learning() {
        let path = std::env::temp_dir().join(format!("atlas_ckpt_{}.bin", std::process::id()));
        let p = path.to_str().unwrap().to_string();

        let ctx = vec![1usize, 2, 3];
        let tgt = 7usize;
        let mut w = tiny();
        let before = loss_of(&w, &ctx, tgt);

        // Pre-training checkpoint → fresh deserialize must be identical.
        w.save_to_file(&p).expect("save before");
        let reloaded = TransformerWeights::load_from_file(&p).expect("load before");
        let before2 = loss_of(&reloaded, &ctx, tgt);
        assert!(
            (before2 - before).abs() < 1e-6,
            "pre-train checkpoint mismatch: {before} vs {before2}"
        );

        // Train, then checkpoint again.
        let mut opt = AdamW::new(0.05).with_weight_decay(0.0);
        for _ in 0..40 {
            train_on_batch(&mut w, &mut opt, &[(ctx.clone(), tgt)], 0.05, 1.0);
        }
        let after = loss_of(&w, &ctx, tgt);
        assert!(after < before, "training did not improve loss");
        w.save_to_file(&p).expect("save after");

        // Post-training checkpoint → must RETAIN the improvement exactly.
        let reloaded2 = TransformerWeights::load_from_file(&p).expect("load after");
        let after2 = loss_of(&reloaded2, &ctx, tgt);
        assert!(
            (after2 - after).abs() < 1e-4,
            "checkpoint lost the training: {after:.6} vs {after2:.6}"
        );
        assert!(
            after2 < before,
            "reloaded checkpoint did not retain the improvement"
        );

        let _ = std::fs::remove_file(&p);
    }

    // ── Phase Beta (P2): epoch planning ───────────────────────────────────────

    /// Full coverage: over `epochs` complete passes, EVERY index must be seen.
    /// This is the core Phase Beta guarantee — no example left behind.
    #[test]
    fn plan_epochs_covers_every_index_every_epoch() {
        use crate::train::corpus::Corpus;
        let n = 55usize; // the current corpus size
        let bs = 4usize;
        let epochs = 3usize;
        let plan = plan_epochs(n, bs, epochs, 42, Corpus::shuffle_indices);

        for e in 0..epochs {
            let mut seen = vec![false; n];
            let mut count = 0usize;
            for step in plan.iter().filter(|s| s.epoch == e) {
                for &i in &step.batch {
                    assert!(i < n, "index out of range");
                    seen[i] = true;
                    count += 1;
                }
            }
            assert!(
                seen.iter().all(|&b| b),
                "epoch {e} did not cover every index"
            );
            assert_eq!(count, n, "epoch {e} must visit exactly n examples once");
        }
    }

    /// Determinism: the same seed yields an identical plan; a different seed
    /// yields a different order (it must actually shuffle).
    #[test]
    fn plan_epochs_is_deterministic_in_seed() {
        use crate::train::corpus::Corpus;
        let a = plan_epochs(55, 4, 2, 12345, Corpus::shuffle_indices);
        let b = plan_epochs(55, 4, 2, 12345, Corpus::shuffle_indices);
        assert_eq!(a, b, "same seed must produce an identical plan");

        let c = plan_epochs(55, 4, 2, 999, Corpus::shuffle_indices);
        assert_ne!(
            a.iter().map(|s| s.batch.clone()).collect::<Vec<_>>(),
            c.iter().map(|s| s.batch.clone()).collect::<Vec<_>>(),
            "a different seed should reshuffle"
        );
    }

    /// Epoch boundaries reshuffle: epoch 0 and epoch 1 of a multi-epoch run must
    /// not be the identical sequence (unless n ≤ 1, where there is nothing to
    /// permute).
    #[test]
    fn plan_epochs_reshuffles_at_epoch_boundary() {
        use crate::train::corpus::Corpus;
        let plan = plan_epochs(64, 8, 2, 7, Corpus::shuffle_indices);
        let e0: Vec<usize> = plan.iter().filter(|s| s.epoch == 0).flat_map(|s| s.batch.clone()).collect();
        let e1: Vec<usize> = plan.iter().filter(|s| s.epoch == 1).flat_map(|s| s.batch.clone()).collect();
        assert_ne!(e0, e1, "consecutive epochs must be shuffled differently");
    }

    /// Degenerate inputs must not panic and must produce no steps.
    #[test]
    fn plan_epochs_handles_empty_and_zero_args() {
        use crate::train::corpus::Corpus;
        assert!(plan_epochs(0, 4, 2, 1, Corpus::shuffle_indices).is_empty());
        assert!(plan_epochs(10, 0, 2, 1, Corpus::shuffle_indices).is_empty());
        assert!(plan_epochs(10, 4, 0, 1, Corpus::shuffle_indices).is_empty());
    }

    /// Gamma: same contract as `plan_epochs` — no example left behind.
    #[test]
    fn plan_epochs_bucketed_covers_every_index_every_epoch() {
        use crate::train::corpus::Corpus;
        // Deliberately skewed lengths: many short, a few long.
        let lengths: Vec<usize> = (0..97).map(|i| 1 + (i * i) % 255).collect();
        let bs = 5usize;
        let epochs = 3usize;
        let plan = plan_epochs_bucketed(&lengths, bs, epochs, 8, 2024, Corpus::shuffle_indices);

        for e in 0..epochs {
            let mut got: Vec<usize> = plan
                .iter()
                .filter(|s| s.epoch == e)
                .flat_map(|s| s.batch.iter().copied())
                .collect();
            got.sort_unstable();
            let want: Vec<usize> = (0..lengths.len()).collect();
            assert_eq!(got, want, "epoch {e} must visit every index exactly once");
        }
    }

    /// Gamma: the whole point — batches are length-homogeneous.
    #[test]
    fn plan_epochs_bucketed_batches_are_length_homogeneous() {
        use crate::train::corpus::Corpus;
        let lengths: Vec<usize> = (0..96).map(|i| 1 + (i * 5) % 256).collect();
        let spread = |b: &[usize]| {
            let lo = b.iter().map(|&i| lengths[i]).min().unwrap();
            let hi = b.iter().map(|&i| lengths[i]).max().unwrap();
            hi - lo
        };

        let plan = plan_epochs_bucketed(&lengths, 4, 1, 8, 7, Corpus::shuffle_indices);
        let worst = plan.iter().map(|s| spread(&s.batch)).max().unwrap();

        let global = lengths.iter().max().unwrap() - lengths.iter().min().unwrap();
        // Bucketed batches must be far tighter than the corpus-wide range...
        assert!(worst * 4 < global, "bucket spread {worst} vs global {global}");

        // ...whereas the flat planner mixes short and long into the same batch.
        let flat = plan_epochs(lengths.len(), 4, 1, 7, Corpus::shuffle_indices);
        let flat_worst = flat.iter().map(|s| spread(&s.batch)).max().unwrap();
        assert!(
            worst < flat_worst,
            "bucketed spread {worst} should beat flat spread {flat_worst}"
        );
    }

    /// Phase Epsilon: the bucket-fill guard. Bucketing must not fragment a small
    /// corpus into batch-of-1 steps; it drops to fewer (larger) buckets instead.
    #[test]
    fn plan_epochs_bucketed_fill_guard_avoids_tiny_batches() {
        use crate::train::corpus::Corpus;
        // 6 examples, batch 4, 8 buckets requested: WITHOUT the guard this would
        // be six batch-of-1 steps. The guard collapses to one bucket ⇒ 2 batches.
        let lengths = vec![10usize, 11, 12, 13, 14, 15];
        let plan = plan_epochs_bucketed(&lengths, 4, 1, 8, 5, Corpus::shuffle_indices);
        assert_eq!(plan.len(), 2, "6 examples / batch 4 must be exactly 2 batches");
        let sizes: Vec<usize> = plan.iter().map(|s| s.batch.len()).collect();
        assert_eq!(sizes, vec![4, 2], "first batch full, then the short tail");

        // With plenty of data the requested bucket count is honoured and no batch
        // is a loner: 8 buckets × (8 + 4) = 16 batches, every batch ≥ 2.
        let many: Vec<usize> = (0..96).map(|i| 1 + (i * 5) % 256).collect();
        let plan2 = plan_epochs_bucketed(&many, 8, 1, 8, 5, Corpus::shuffle_indices);
        assert_eq!(plan2.len(), 16);
        assert!(
            plan2.iter().all(|s| s.batch.len() >= 2),
            "the fill guard must leave no batch-of-1 steps"
        );
    }

    /// Gamma: deterministic in the seed, like the flat planner.
    #[test]
    fn plan_epochs_bucketed_is_deterministic_in_seed() {
        use crate::train::corpus::Corpus;
        let lengths: Vec<usize> = (0..80).map(|i| 3 + (i * 7) % 200).collect();
        let a = plan_epochs_bucketed(&lengths, 4, 2, 8, 12345, Corpus::shuffle_indices);
        let b = plan_epochs_bucketed(&lengths, 4, 2, 8, 12345, Corpus::shuffle_indices);
        assert_eq!(a, b, "same seed must produce an identical bucketed plan");

        let c = plan_epochs_bucketed(&lengths, 4, 2, 8, 999, Corpus::shuffle_indices);
        let order = |p: &[PlannedStep]| p.iter().map(|s| s.batch.clone()).collect::<Vec<_>>();
        assert_ne!(order(&a), order(&c), "a different seed must change the order");
    }

    /// Gamma: degenerate inputs must not panic and must produce no steps.
    #[test]
    fn plan_epochs_bucketed_handles_empty_and_zero_args() {
        use crate::train::corpus::Corpus;
        let lens = [4usize, 8, 16];
        assert!(plan_epochs_bucketed(&[], 4, 2, 8, 1, Corpus::shuffle_indices).is_empty());
        assert!(plan_epochs_bucketed(&lens, 0, 2, 8, 1, Corpus::shuffle_indices).is_empty());
        assert!(plan_epochs_bucketed(&lens, 4, 0, 8, 1, Corpus::shuffle_indices).is_empty());
        // A single bucket degenerates to a plain shuffle but still plans steps.
        assert!(!plan_epochs_bucketed(&lens, 2, 1, 1, 1, Corpus::shuffle_indices).is_empty());
    }

    /// Gamma: rank-based buckets are equal-count and deterministic.
    #[test]
    fn length_buckets_are_equal_count_and_deterministic() {
        let lengths: Vec<usize> = (0..40).map(|i| (i * i) % 300).collect();
        let b = length_buckets(&lengths, 5);
        let a = length_buckets(&lengths, 5);
        assert_eq!(a, b, "bucket assignment must be deterministic");
        let mut counts = [0usize; 5];
        for &x in &b {
            counts[x] += 1;
        }
        // 40 items / 5 buckets ⇒ every bucket gets exactly 8.
        assert_eq!(counts, [8, 8, 8, 8, 8], "buckets must be equal-count");
        // Bucket ids must be non-decreasing in length (contiguous ranges).
        let mut order: Vec<usize> = (0..lengths.len()).collect();
        order.sort_by_key(|&i| lengths[i]);
        for w in order.windows(2) {
            assert!(b[w[0]] <= b[w[1]], "buckets must be length-ordered");
        }
    }
}
