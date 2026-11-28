# SPEC v12-CTX — Sequence length 512 (attention rewrite)

Status: DRAFT — implement only after SPEC-v11.1-batching is green.
Priority: #2. Pairs with batching for the real throughput push.

## Goal

Train at SEQ=512 (context 511) instead of 256, doubling the token horizon
per window. Requires removing the hard-coded 256-size stack arrays in the
attention kernels.

## Current state (verified)

- Forward attention kernel: `float sc[256]` at `t4_ascent/src/main.rs:189`
  — per-thread score row with a running max + exp2f softmax over `j <= i`.
- Backward attention kernel: `float sc[256], da[256]` at `:214`.
- Rust fallback + CPU mirror share the same 256 cap (`sc` arrays at `:459`,
  `:599`; `cpu_attention`).
- `SEQ` is a `const` at `:23`. Kernels are NVRTC-compiled from an embedded
  source string. `cpu_forward_loss` is already generic over segment length,
  so the parity gate generalizes for free.
- GRADCHECK gate B expects `distinct(seg[..p])` — SEQ-agnostic, unchanged.

## Design

Option A (recommended): global scratch buffers.
- Allocate a scratch region `2 * HEADS * SEQ * sizeof(f32)` (at SEQ=512:
  2 * 8 * 512 * 4 B = 32 KB total — trivial VRAM).
- Kernels take a `float* scratch` argument; score and delta rows live at
  `scratch[h*SEQ + j]` (forward) and two halves of it (backward).
- Removes the stack arrays entirely; scales to any SEQ without recompiling
  per size; avoids register spill that 512-float locals would cause.

Option B (fallback): NVRTC `-DSEQ=512` const-templating of the same
kernels. Simpler diff, but 512-float local arrays risk local-memory spill
and the recompile-per-value path is a dead end for SEQ experiments.

Additional work either way:
- `SEQ` becomes env-selected (`ATLAS_SEQ`) with the kernel source compiled
  for the chosen value; verify RoPE/positional init has no hidden 256
  assumptions (precomputed tables must be sized to the active SEQ).
- VRAM: activations double (SEQ 512 vs 256) — fine on 16 GB, record
  `vram_peak_mb` in the smoke run.

## Gates

- G1: `LOSS_PARITY` (GPU vs `cpu_forward_loss`) at SEQ=512 on fresh init,
  threshold 1e-3 — the same gate as `:2438`.
- G2: GRADCHECK green at SEQ=512.
- G3: 100-step smoke at SEQ=512: no NaN, `ms/step` recorded. Expect
  ~2–2.5x the SEQ=256 step time; if much worse, attention scratch access
  is the suspect.
- G4: with batching also enabled, re-run the B ∈ {1, 32} microbenchmark —
  the 20–45x claim must be re-measured at the new SEQ.

## Effort / risk

Half a day. MEDIUM risk: this touches attention math — the parity gate is
the protection. Do not raise SEQ without this rewrite (known overflow), and
do not stack it with the batching change in the same push: one variable at
a time.
