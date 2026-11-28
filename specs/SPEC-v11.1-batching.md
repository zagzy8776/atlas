# SPEC v11.1 — Batched training (gradient accumulation + attention rewrite)

Status: EXECUTED & GATED (2026-10-21). Long session v4 running.
Priority: #1. This is the single biggest lever on the campaign wall-clock.

## Verdict log (measured, same slug `atlas-t4-v111-batch-ascent`)

| version | config | ms/step | tok/s | gate |
|---|---|---|---|---|
| v2 smoke | B=32, fused attn kernels | 23,114 | 353 (4.6x) | G3 FAIL — bar was 10x |
| v3 probe | B=32, ATLAS_PROFILE=1 | 22,885 | — | profile: attn_bwd 605 ms/window (84%), attn_fwd 85 (12%), all gemms+FFN+head ~15 (2%) |
| v3 probe | B=32, tiled attn kernels | 1,974 | 4,134 (55x) | **G3 PASS**; XRAY/GRADCHECK green, LOSS_PARITY diff=0.000000, grad_norm 8.5011 & loss identical to fused path |
| v4 | STEPS=20000, MAX_MIN=570, PROFILE=0 | ~1,974 | ~4,134 | THE REAL SESSION (~2.75 epochs ≈ 163M tokens ≈ 11 GPU-h, graceful stop at 9.5 h) |

The spec's "zero kernel changes" premise was wrong: gradient accumulation was
correct immediately (val ahead of B=1 at equal steps) but the fused attention
kernels — one thread per (row,head), per-thread `sc[256]`/`da[256]` local
arrays, ~50M `atomicAdd`s onto ~130K dk/dv addresses — were the actual
throughput wall, not launch overhead. Profiling (ATLAS_PROFILE phase-timing
marks, still in main.rs, off by default) decided it; no kernel was rewritten
on suspicion.

## Goal

Train on `B` windows per optimizer step instead of 1, multiplying tokens/sec
by the batch factor (expected 20–45x, measured — see Gate G3). This is what
turns the ~55 GPU-h full-corpus pass into roughly 5–15 GPU-h.

## Current state (verified)

- `t4_ascent/src/main.rs:1408` — `train_step`: `zero_grads → forward →
  read_loss → backward → grad_clip → adamw`. Exactly ONE 256-token window per
  step = 255 predictions/step. At ~855 ms/step that is ~76 tok/s.
- `:893` `zero_grads`, `:1382` `adamw` — gradients live in `eng.g[i]` and
  accumulate between `zero_grads()` calls. Nothing in `backward` zeroes them.
- `:2564-2586` — the step loop: deterministic epoch walk
  (`epoch_order(nseg, seed, epoch)`), segment picked as
  `train_segs[order[gstep % nseg]]`, one `train_step`, one
  `stream.synchronize()`.
- All CUDA kernels operate on a single window; no batch dimension exists
  anywhere. We are NOT changing that.

## Design

New env `ATLAS_BATCH` (default `1` = today's behaviour bit-for-bit).

1. Per optimizer step, consume `B` segments:
   `for j in 0..B { seg_j = train_segs[order[(gstep*B + j) % nseg]] }`.
   Epoch boundary becomes `(gstep*B) / nseg` instead of `gstep / nseg`.
2. Per step: `zero_grads()` ONCE; then per window `forward(seg_j)` +
   `backward(seg_j)` (sequential pairs — forward of window j+1 may overwrite
   activations only after backward of window j has run); accumulate the
   window losses; then ONE `grad_clip` + `adamw`.
3. Scale-invariance note: each window's grads are d(mean-loss)/dW for that
   window, so the accumulated grad is `B x` the batch-mean grad. AdamW is
   invariant to a constant gradient multiplier (m and v both scale; only
   `eps` and decoupled wd deviate), so no 1/B normalization is needed for
   the update. Log the MEAN of the B window losses as `loss`.
4. Skip `read_loss()` (a DtoH sync) on all but the first window of a batch —
   read it only for logging.
5. Checkpoint/resume unchanged (`ATLASCKPT1` + step + both moments). The
   data replay on resume depends on B, so CHANGING B REQUIRES A FRESH START
   (or persisting B in the ckpt meta). Campaign rule: fix B per model
   generation; never resume across a B change.
6. Determinism preserved: `epoch_order` stays a pure function of
   `(n, seed, epoch)`; consumption is a contiguous `B`-slice of that order.

## Gates (in order, before any long session)

- G1 parity: `ATLAS_BATCH=1` reproduces today's loss trajectory exactly for
  the first 20 steps (same shard, seed 1337, same init).
- G2 correctness at B=2: batch-mean loss vs the CPU scalar forward on both
  windows; grad_norm finite; no NaN over 100 steps.
- G3 microbenchmark: ms/step at B ∈ {1, 8, 32} on the T4. Commit only if
  tokens/sec improves ≥ 10x over B=1. Expect 20–45x; if it lands lower, the
  bottleneck is NOT launch overhead — stop and profile before pushing.
- G4 quality: at EQUAL tokens seen, B=32 val_loss must be ≤ B=1's. Batching
  at same LR may change optimum slightly; if val is clearly worse, drop to
  B=8 before blaming the data.

## Effort / risk

~1–2 h of code, one gated T4 session. Low risk: no kernel math changes.
Main risk is the epoch-boundary bookkeeping (G1 catches it).

## Addendum — the attention rewrite that G3 forced (2026-10-21)

`KERNELS2` in `t4_ascent/src/main.rs` now holds seven tiled atomic-free
kernels replacing the two fused ones. Scratch lives in Engine
(`attn_scr`/`attn_da` = HEADS·s·s, `attn_dot` = HEADS·s; reused across layers,
stream-ordered):

- `attn_scores` — scaled q·k per (i,j,head) into scratch; half the threads
  early-exit on the causal mask; serial hd-dot preserves summation order.
- `attn_softmax_fwd` — block per (row,head): thread 0 replays the exact serial
  max/sum; hd threads accumulate the v-weighted sum per dim, ascending j.
  exp2f is recomputed rather than stored (same input bits ⇒ same bits).
- `attn_softmax_prep` — bwd: writes p = softmax(sc) back over the scratch.
- `attn_da` — d_attn[i]·v[j] per (i,j,head).
- `attn_dotsum` — Σ_j p·da per row (ascending j).
- `attn_dq` — register accumulation in ascending j; identical addition
  sequence to the old atomicAdd-into-zeroed-buffer path (single writer).
- `attn_dkdv` — Σ_{i≥j} into registers, one store. Order changes from the old
  nondeterministic atomic order to deterministic ascending i (gradcheck
  tolerance covers it; measured 7.5e-7 vs 2.1e-7 before).

Consequences: LOSS_PARITY tightened from ~1e-6 to 0.000000; forward is
bit-identical. The kernels are s-generic, but scratch is preallocated at
Engine::new for SEQ — raising SEQ needs the alloc resized (SPEC-v12-ctx512
still applies for the O(s·s·heads) memory). Next throughput target if ever
needed: `sq_acc` in grad_clip, 136 ms/step (~7%).
