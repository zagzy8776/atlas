# Atlas Migration State — Handshake verdict + cold-resume snapshot
Written 10/12/2026, ~power-off. Read this first on next boot.

## KAGGLE HANDSHAKE — ✅ CERTIFIED (kernel amadiisdore/atlas-handshake, COMPLETE)
- HARDWARE: **TWO Tesla T4 GPUs** (dual-GPU kernel worker!), CC 7.5, 40 SMs each,
  15360 MiB VRAM each, driver 580.178.04, CUDA 13.0, 32 GB host RAM, 20 GB /kaggle/working.
- Rust toolchain: rustup minimal installs in-kernel (~1 min), cargo 1.99.0.
- cudarc 0.19.10 dynamic-loading builds in **6 seconds**, zero CUDA libs at build.
- Probe: context init OK, NVRTC compile OK, kernel launched, **1,048,576 elements
  verified EXACT** -> HANDSHAKE_OK. Exit 0.
- Overhead: context init ~105 MB VRAM, ~80 MB host RAM; GPU fully released after exit.
- Internet ON in-kernel (rustup + crates.io both fetched).
- Verdict: the Atlas Rust codebase (cudarc path) runs unmodified deployment shape
  on Kaggle T4. GPU migration is GREEN.

## LOCAL GPU (GTX 1050 Ti) — wedged, deprioritized
- Local probe: CUDA_ERROR_NO_DEVICE despite PnP OK / driver bound / kernel RUNNING.
- Software revival exhausted (container restart, disable/enable). Only cold REBOOT
  remains; blocked while The Descent runs (Zero Interruption Integrity).
- Even if revived: 4GB, Pascal, fp16 1/64 -> inferior to T4. Kaggle is the wing.

## Kaggle auth — LIVE
- CLI 2.2.4 via `python -m kaggle`, token in %USERPROFILE%\.kaggle\access_token
  + KAGGLE_API_TOKEN env (user: amadiisdore).

## The Descent (CPU) — status as of last probe: alive, NO checkpoint yet
- If it died in power-off: relaunch or abandon; Kaggle T4 supersedes it anyway.

## PHASE 5.1 (T4 Ascent) — GPU engine runs end-to-end; LOSS PARITY OPEN
- Kernel `amadiisdore/atlas-t4-ascent` (GPU+internet, dataset atlas-wikitext-chunk attached).
- `t4_ascent/` crate: full CUDA port of `src/train/backprop.rs` (RMSNorm, RoPE, causal
  attention, SwiGLU, all-position CE, AdamW β2=0.98) — cuBLAS GEMMs + NVRTC kernels.
- On T4: builds in-kernel, detects dual T4 (14911 MB), uploads 58,536,448 params
  (upload ~9.4 s, 13738 MB free after), runs forward loss. **Engine is alive.**
- CPU reference `cpu_forward_loss` is correct: 8.986644 ≈ ln(8000)=8.987197 (untrained).
- **ROOT CAUSE FOUND (v8) — `ce_allpos_bwd` carried TWO kernel bugs:**
  1. `float lse = mx + logf(red[0]) / 1.4426950f;` — since `1/1.4426950 = ln 2`, the
     kernel computed `mx + ln(2)·ln(sum)` instead of `mx + ln(sum)`. Predicted loss
     `ln2·lse_true + (1-ln2)·E[max] − E[logit_tgt]` = 0.6931·8.9872 + 0.3069·E[mx]
     = 6.2292 + 0.0131 = **6.2423**, matching `gpu_loss_step0 6.242290` to the last
     digit; the 2.7444 gap = 0.30685·lse_true + 0.30685·E[mx]. FIX: `mx + logf(red[0])`.
  2. `int tgt = targets[row];` (identity) vs the CPU trainer's `tokens[p+1]`
     (`backprop.rs:1249`). FIX: `targets[row + 1]`; the buffer stays the raw segment.
- Layers/GEMMs were NEVER at fault — they matched the mirror to ~1e-7, as before.
- The earlier "identity target matches the GPU" story was an X-RAY artifact:
  `mirror_forward` fed `output_proj` (VOCAB×D) UNTRANSPOSED into `cpu_matmul` (which
  wants (D×VOCAB)), scrambling the mirror head, and `cmp()` short-circuited on
  SIZE_MISMATCH so the head rows were never compared. Both fixed: the mirror transposes
  once into `wout_t`, and `cmp` now diffs the common prefix instead of skipping.
- The "BUFFER AUDIT … corruption" verdict was a FALSE ALARM: the audit read `eng.ids`,
  which `forward` never wrote (it uploaded a throwaway local). `forward` now
  `memcpy_htod`s the segment into `self.ids` and `head_forward(s)` reads that buffer, so
  the audit is honest and should report TARGET_STREAM_OK.
- X-Ray verdict logic is now 3-hypothesis (next-token/ln, identity/ln, next-token/ln2·ln)
  and prints GREEN_LIGHT | STILL_LSE_BUG | STILL_TARGET_ALIGNMENT_BUG | INCONCLUSIVE.
- **Offline gates before EVERY push (no GPU needed):** `nvrtc_check.py` compiles both
  raw kernel strings exactly as `compile_kernels` concatenates them (`KERNELS`+`KERNELS2`)
  with the local CUDA 12.1 DLL at compute_75 → clean log, 84581 B PTX, 19 kernels; and
  `cargo check --offline` (cudarc 0.19.10 is vendored locally) → clean.
- **Log retrieval:** Kaggle CLI 2.2.4 has NO `kernels pull -l` verb. Use
  `kaggle kernels logs <owner>/<name>` (payload is a JSON ARRAY whose entries are
  separated by "\n," → normalise `raw.replace("\n,", ",")` before `json.loads`; a
  per-line parse silently yields 0 chars) plus `kaggle kernels status <slug>`.
  Harness: `t4_ascent/push_logs.py` (push + poll + decode + print verdict region).
- **v8 RESULT — ✅ GREEN on the T4:** `XRAY_VERDICT: GREEN_LIGHT`, `TARGET_STREAM_OK`,
  `final_norm` PASS (5.96e-7) / `logits` PASS (2.61e-8) with the prefix comparator,
  `gpu_loss 8.986642` vs `cpu_loss(next-token,ln) 8.986644` → **|diff| 1.907e-6**, and the
  live parity gate `gpu_loss_step0 8.986643 abs_diff_vs_cpu 0.000001` → `LOSS_PARITY_OK`.
  Discriminator sanity: `cpu_loss(identity,ln) 8.988920` (2.278e-3 away) and
  `cpu_loss(next-token,ln2*ln) 6.240020` (2.747 nats away, i.e. the old bug reproduced).
  5 timed steps ran at **837 ms/step** (~520× the Haswell CPU baseline), 1213 MB VRAM.
  Log preserved as `t4_ascent/_kaggle_log_v8_GREEN.txt`.
- **DEFECT FOUND IN v8 (reporting-only):** the timed-step loss COUNTED UP
  `17.973 / 26.952 / 35.964 / 44.913 / 53.809` = exactly `(k+2) * 8.986644`.
  Cause: `ce_allpos_bwd` accumulates with `atomicAdd` into `self.loss`, and nothing cleared
  it, so `read_loss()` returned the CUMULATIVE sum of every forward since engine creation
  (parity forward + each step forward). Gradients/updates were unaffected.
  FIX: `forward` now launches `vec_zero` on `self.loss` before the CE launch.
- Status: **v9 pushed** with the loss-zero fix (both lse/target fixes retained).
- **v9 RESULT — ✅ GREEN + REAL CURVE:** `XRAY_VERDICT: GREEN_LIGHT`, `TARGET_STREAM_OK`,
  `gpu_loss 8.986639` vs `cpu_loss(next-token,ln) 8.986644`, `gpu_loss_step0 8.986643
  abs_diff_vs_cpu 0.000001` → `LOSS_PARITY_OK`, `T4_ASCENT_OK`. The discriminator now bites
  (`identity 8.988920` = 2.28e-3 away; `ln2*ln 6.240020` = 2.747 nats away).
  Timed steps — the accumulator bug is gone and the curve is meaningful:
  `step 0 8.986641 / step 1 8.978377 / step 2 9.011973 / step 3 8.949456 / step 4 8.896254`
  (hovers at ln(VOCAB)=8.9872 and trends **DOWN 0.090 over 5 steps**; grad_norm 1.18–94.2),
  **840 ms/step, ~519× the Haswell CPU baseline**. Log: `t4_ascent/_kaggle_log_v9_GREEN.txt`.
- **PHASE 5.1 CLOSED:** GPU forward/backward/AdamW are numerically equivalent to the CPU
  trainer (1e-6 on loss), the harness is honest, and the training curve is real.

## POST-MORTEM — "THE LOG CONVERSION SHADOW" (class of error, NVRTC base shifts)
- **Signature:** the loss is a *deterministic, row-agnostic downscale* of the truth — every
  position off by the same coefficient — so it reads as an architecture fault (8.9872 →
  6.2423, a 2.744-nat "entropy gap") instead of a one-token arithmetic slip.
  Closed form: `loss = ln2·LSE + (1-ln2)·E[max] − E[logit_tgt]`; gap `= (1-ln2)(LSE − E[max])`.
- **The three legal forms** (memorise):
  | intent | correct | silent mis-write |
  |---|---|---|
  | e^x   | `exp2f(x * 1.4426950f)` | `expf(x / 1.4426950f)` |
  | ln(x) | `logf(x)` **or** `log2f(x) / 1.4426950f` | **`logf(x) / 1.4426950f` (= ln2·ln x)** ← this bug |
  | log2(x) | `log2f(x)` **or** `logf(x) * 1.4426950f` | `log2f(x) * 1.4426950f` |
  Rule: `1.4426950` may MULTIPLY an exp2 input or DIVIDE a log2 result — never divide `logf`
  (or any natural log) and never divide an `exp2f` input.
- **Why every existing gate missed it:** NVRTC compiles it happily (a type system cannot see a
  base shift); the per-layer X-Ray is downstream-blind (12/12 PASS is consistent with a broken
  head); the head was never compared because `cmp()` short-circuited on SIZE_MISMATCH; the
  identity-vs-next-token test differed by only 0.0009 nats (no discriminating power); and the
  target audit read a buffer the kernel never received.
- **Gates that DO catch it** (all now in the repo): `ce_arith_check.py` (float32 rehearsal of
  the kernel's own tree reduction: FIXED 8.987266 vs 8.987265 = 9.5e-7; BUGGY 6.236155 =
  2.751 nats off), `nvrtc_check.py` (compute_75 compile of the exact concatenated source),
  a stated closed-form prediction before each push (`~8.9866` expected vs `6.2423` if the
  shadow returns), and `cargo check --offline` for host refactors.
- **Harness-integrity rules adopted:** never short-circuit a comparator on length mismatch
  (diff the common prefix); audit only the buffer the kernel actually receives; require that a
  hypothesis separates its alternatives at the tolerance used; when a metric contradicts a
  proven-correct upstream (12/12 layers at 1e-7), suspect the metric first.
- **One-liner:** the T4 was never broken — a log2(e) divisor wearing a base-2 costume sat
  inside the natural-log line, and three soft instruments agreed with it.

## GRADIENT PARITY GATE (v10) — ✅ GREEN. Backprop graded, not assumed.
Rationale: a proven forward pass is NOT evidence of a correct backward. A swapped
backward-GEMM transpose or a missing 1/n still descends — toward the wrong place. So the
DERIVATIVE is graded directly (`ATLAS_GRADCHECK=1`, `t4_ascent/src/main.rs::run_gradcheck`):
- **Short segment** (16 tokens, p=15) on purpose: the engine's own p-row mean CE *is* that
  loss (same parity-verified code path), and it makes the f64 oracle ~100 MFLOP instead of
  ~1 GFLOP, so 39 probes are cheap.
- **Gate A — dlogits identity:** `max|Σ_row dlogits| = 1.826e-7` (must be ~0),
  `max|dlogits − host recomputation| = 1.910e-11` over rows 0..4, `rows with != 1 negative = 0`.
- **Gate B — finite-difference probe:** central differences with eps = 1e-3 (the CPU repo's
  own convention) across 13 weight classes (embed, L0/L11 rms1/wq/wo/w1/w2, rms_final,
  output_proj), 3 top-|g| probes each, graded against an **f64 oracle** — because at init
  |dL/dw| ~ 1e-4, an f32 FD signal of 2e-7 would be swamped by ~1e-6 of loss rounding.
  Result: **39/39 gradable, 0 over-threshold, worst relative error 7.75e-4 (0.078%)**.
  Oracle self-check: `gc_loss_gpu 8.9867096` vs `gc_loss_oracle_f64 8.9867100` (4.2e-7).
- **Embedding structural check:** `embed grad rows 15 == distinct segment tokens 15` — the
  scatter touches exactly the rows whose tokens appear (no aliasing, none dropped).
- **Gate C — AdamW unit test at t=1** (bias correction collapses to m_hat=g, v_hat=g², so the
  update is analytically known: `p -= lr*(g/(|g|+8eps) + wd*p)`): PASS over every element.
- **Gate C2 — clip mechanism:** returned pre-clip norm and the exact
  `max_norm/(norm+1e-6)` scaling: PASS.
- **Doctrinal guard:** `ascent.py` step 3.6 runs the gate *before* the training step and
  `raise SystemExit(1)` if it is not GREEN — unverified math is never trained on.
- Verdict: `GRADCHECK_VERDICT: GREEN_LIGHT` → then the run proceeded:
  `LOSS_PARITY_OK diff=0.000001`, steps `8.986640 / 8.978373 / 9.011971 / 8.949456 / 8.896255`,
  `ASCENT_OK`. Log: `t4_ascent/_kaggle_log_v10_GRADCHECK_GREEN.txt`.
- Watch item for long runs: `grad_norm` spikes to 94.2 at step 2 (clipped at 1.0, loss dips
  then recovers). Not a correctness defect — monitor on real runs.

## MISSION READINESS — ✅ DECLARED (Phase 5.1 closed)
Forward : certified vs an independent CPU reference (1e-6 on loss, 12/12 layers + head).
Backward: certified by finite differences through the real kernels (worst 0.078%).
Optimizer: certified at the analytically-known t=1 step, plus clipping.
Throughput: 835–856 ms/step (~519–521× the Haswell CPU baseline), 1213 MB VRAM after training.


## PHASE 5.2 — ENDURANCE / DEPLOYMENT (open)
From forensics to deployment: the engine is certified, so Kaggle T4 time is now **compute as
raw material** for intelligence rather than for verification.
- **Archive (institutional memory):** `t4_ascent/archive/` — `DOCTRINE.md` (the full verification
  protocol, the Log Conversion Shadow, the harness-integrity rules, the endurance architecture,
  the run ledger, and the standing regression baselines), `_postmortem_log_conversion_shadow.md`,
  the three GREEN Kaggle logs under `logs/`, the analysis/gate scripts, and a MIGRATION_STATE
  snapshot.
- **Pipeline built into the engine** (`ATLAS_*` env contract): streamed epochs over the shard
  using `segments_of`'s exact partitioning (last segment held out for validation), a per-epoch
  shuffle that is a pure function of `(n, seed, epoch)` so resume replays it identically,
  the CPU trainer's `lr_at` schedule (warmup→cosine), `ATLASCKPT1` checkpoints carrying weights
  + BOTH AdamW moments + the global step + an FNV-1a integrity hash (shard-size mismatch is
  refused), `ATLAS_MAX_MINUTES` graceful stop so the final checkpoint survives the worker, and
  telemetry (loss/lr/grad-norm/ms/VRAM/elapsed_min, held-out `val` loss, `nonfinite_losses`,
  `grad_norm_max`, `loss_first/last/best`, `T4_TRAIN_OK`).
- **Resume across sessions:** re-runs attach the previous `/kaggle/working` output as a dataset;
  `ascent.py` walks `/kaggle/input` for `atlas_ckpt.bin` and sets `ATLAS_RESUME`; the resumed
  weights are re-verified against the CPU reference (`RESUME_PARITY_OK`) before training resumes.
- **v11 (RESOLVED — host-timeout forensics):** `ATLAS_STEPS=6000`, `ATLAS_MAX_MINUTES=300`,
  ckpt every 500, val every 250, lr 3e-4 / warmup 200 / cosine to 0 at 6000. Gates were GREEN
  again (`XRAY_VERDICT: GREEN_LIGHT`, `GRADCHECK_VERDICT: GREEN_LIGHT` with GATE_A/B/C/C2 PASS),
  but the run ended in `KernelWorkerStatus.ERROR` — **killed at 3600 s by
  `subprocess.run(timeout=3600)` in `ascent.py`'s `sh()`, a HOST-side wall clock.** Not a GPU
  fault, not an engine fault: the engine had ~4000 steps and a checkpoint on disk when the
  timeout fired. Worse, `capture_output=True` kept the training stdout inside a pipe that died
  with the child, so **the entire curve was lost** — `kaggle kernels logs` returned 34,370 chars
  containing no `step` line at all. Two defects, both fixed:
  * **`sh_run()`** — the endurance job is streamed line-by-line to stdout and the accumulated
    log is rewritten to `/kaggle/working/ascent_output.txt` every 25 lines, so a killed session
    still leaves its evidence on disk. **No host-side timeout at all**: the engine's
    `ATLAS_MAX_MINUTES` is the only stop condition, with Kaggle's session limit as the outer
    bound (which is why the engine checkpoints on every path, including the graceful stop).
  * **`ATLAS_VAL_SEGS`** (engine) — held-out loss now averages the last K segments, weighted by
    predictions, and a `val step <g> loss … pre_training` line is printed BEFORE any update. On
    a fresh run that is the ~ln(8000)=8.987 yardstick; on a resume it is the cheapest possible
    continuity evidence that weights *and* both moments were restored rather than re-initialised.
    Default 1 reproduces the previous behaviour exactly.
  Log: `_kaggle_log_v11_TIMEOUT.txt`.

## PHASE 5.2 — EXECUTION: THE GENERALIZATION LADDER (open)
Command decision: prove the compass, then the slice, then the ocean. **Phase B before Phase C
before Phase D** — no multi-hour investment is made on an unproven pause/resume path.

### Artifacts now on the board
- **`atlas_session.json` (run-definition-as-data):** one small JSON, found anywhere under
  `/kaggle/input`, is merged into `os.environ` (an explicit env var still wins) and echoed as
  `SESSION_PARAMS`. The kernel can therefore play smoke / resume-gate / 3-epoch / long-haul roles
  with no code fork, and every run states the parameters it actually used.
- **2M strided slice — dataset `amadiisdore/atlas-t4-slice-2m-v1`** (8,000,576 bytes,
  CC-BY-SA-4.0, private). Forged by `t4_ascent/slice_shard.py` from the 127,162,547-token 103
  shard: 7,813 × 256-token windows at stride 16,275, header copied verbatim with only
  `token_count` patched, then re-read and verified (`payload_identical vocab_identical
  header_consistent`, fingerprint `fe79f45ee334796d` unchanged). Geometry: 7,813 starts, 7,805
  train segments, held-out 8 segments = 2,048 tokens = 2,040 predictions.
  **1 epoch = 7,805 steps (~1.82 h), 3 epochs = 23,415 steps (~5.47 h).**
- **Dataset `amadiisdore/atlas-session-resume`** — the resume-gate session (35 steps,
  `ATLAS_TOTAL=6000`, val every 5, ckpt every 10).
- **Kernels:** `atlas-t4-resume-gate` (kernel_sources = the v11 run, so its `/kaggle/working`
  becomes the child's `/kaggle/input/.../atlas_ckpt.bin` — no 702 MB round-trip through the
  operator's laptop) and `atlas-t4-generalize` (dataset_sources = the 2M slice).
- **Kaggle mount point moved:** datasets are now mounted at
  `/kaggle/input/datasets/<owner>/<slug>/`. Discovery honours `ATLAS_SHARD` when the path exists,
  otherwise matches its BASENAME during a walk, then falls back to the 100k smoke shard, then to
  the largest shard — so an explicit pick can never silently become a different shard.
- **Ops hardening:** `push_logs.py --dir <kernel dir>` lets one verified poller serve every phase,
  each with its own `push_status_<tag>.txt` ledger and `_kaggle_log_<tag>.txt`.

### Sequencing
1. **Phase B — RESUME GATE** (in flight): resume v11's checkpoint and require `RESUMED … at step N`,
   `RESUME_PARITY_OK` (restored weights against the CPU reference), `val … pre_training`
   continuity, then 35 live steps and a fresh checkpoint. It also re-runs every gate on the
   modified build, so Phase C trains on a binary that has already passed X-Ray + FD gradcheck +
   loss parity once.
### Phase B — THE v11 CHECKPOINT DOES NOT EXIST (and the upgraded re-fixture)
Pushed 19:01 as `amadiisdore/atlas-t4-resume-gate` with `kernel_sources = atlas-t4-ascent`. It sat
QUEUED 45+ minutes while a *second* kernel pushed later went RUNNING in ~2 minutes, so the queue was
never load. The decisive check is metadata-only and cheap:
`kaggle kernels files amadiisdore/atlas-t4-ascent` returns
`ascent_output.txt  862  3:10 pm UTC` — the v10 version's log. **There is no `atlas_ckpt.bin` in the
output at all**, and `kaggle kernels output` produced 0 bytes because there is nothing to produce.
**Kaggle never persisted the killed v11 version's `/kaggle/working`.** So v11's checkpoint does not
exist anywhere retrievable — not a bandwidth problem, not a queue problem, not a checkpoint problem:
the artifact was destroyed with the session that wrote it. "Resume the v11 checkpoint" is therefore
impossible, and Phase B must be re-fixtured from a COMPLETED run.
**Consequence recorded in DOCTRINE: a KILLED run is not evidence and its checkpoint is not a
fixture — `ATLAS_MAX_MINUTES` graceful stops are the only acceptable way to end a session.**

### Phase B (v2) — STRONGER THAN THE ORIGINAL PLAN
The re-fixture resumes **Phase C's own checkpoint at step 23,415** — a real campaign's state with
23k steps of optimizer history, not a 4,000-step smoke artifact — and adds a **moment-integrity
control arm** so the AdamW claim becomes a measurement instead of a promise:
- `ATLAS_MOMENT_CONTROL=1` makes the harness run the checkpoint TWICE: arm A with the moments
  truthfully restored, arm B with `ATLAS_ZERO_MOMENTS=1` (a new engine option that zeroes both
  `m` and `v` immediately AFTER the parity gate). Same weights, same data order, same LR schedule —
  **the only difference between the arms is m and v.** Divergent trajectories ⇒ the persisted
  moments are demonstrably load-bearing; bit-identical trajectories ⇒ the format's claim is false.
- `ATLAS_TOTAL=30000` (longer than C's 23,415 horizon) so the resumed run moves at a NON-ZERO LR
  (~3.4e-5), making continuity measurable instead of a frozen-LR tautology.
- Then `ckpt_info.py --compare` on arm A's and arm B's checkpoints, plus `ckpt_info.py` on C's
  checkpoint for step/shard/moment-sanity and a SHA-256 digest.
Engine change verified: `cargo check --release` clean; `reinject.py` → identical; all three kernel
copies embed `main.rs` byte-for-byte (108,943 chars, sha256 `a8dc0bc9cd54038d`); `PREFLIGHT PASS`.

### Phase C — LAUNCHED (19:44)
Kernel `amadiisdore/atlas-t4-generalize` v1, `PREFLIGHT PASS`: 23,415 steps = exactly 3.00 epochs,
~5.46 h at 840 ms/step, budget 420 min. Launched while Phase B was queued because:
(a) it is authorized and self-verifying — its own X-Ray + gradient gate + loss parity run on the
same byte-identical engine before step 1, exactly as Phase B's would; (b) it shares no dependency
with the resume path; (c) on Kaggle's free tier GPU sessions contend for one slot anyway, so
holding it bought nothing but wall clock.
3. **Phase D — THE OCEAN** (gated on Phase C): the full 127,162,547-token shard, where the data
   exceeds what the model can memorise. 1 epoch = 496,713 steps ≈ 116 h, so it is a multi-session
   campaign that exists only because Phase B proved a checkpoint survives a session boundary.
   Payload pre-staged as dataset `amadiisdore/atlas-t4-103-full-v1` (485 MB shard only — run
   parameters stay in a separate tiny session dataset so the payload is never re-uploaded).

### SESSION STATE — WHAT IS IN FLIGHT, WHAT IS READY (19:50)
**In flight**
- `atlas-t4-generalize` (Phase C): **RUNNING**. 23,415 steps = 3.00 epochs over the 2M slice, budget
  420 min, val over 8 held-out segments every 250 steps, ckpt every 1000. Poller keys on completion
  → `push_status_generalize.txt`, captured log `_kaggle_log_generalize.txt`.
- `atlas-t4-resume-gate` v1: **QUEUED since 19:01**, blocked by its fixture — the ERRORED v11 output
  is not served. Proof it is the fixture and not load: Phase C went RUNNING in ~2 minutes while this
  one had sat 45+ minutes.
**Ready to push** (pre-flighted; push only after Phase C completes)
- `atlas-t4-resume-gate` v2: `kernel_sources = atlas-t4-generalize` (a COMPLETED run, so Kaggle will
  serve its output), datasets = the 2M shard (session-free) + `atlas-session-resume`
  (50 steps, `ATLAS_TOTAL=30000` — deliberately longer than C's horizon so the resumed run moves at a
  NON-ZERO learning rate and continuity is measurable rather than a frozen LR≈0 tautology).
  Expected: `RESUMED … at step 23415`, `RESUME_PARITY_OK`, a `pre_training` held-out loss at the
  previous session's level, 50 smooth steps, a fresh checkpoint.
- Then `ckpt_info.py --compare` on the two checkpoints — the definitive CONTINUATION artefact.
**Datasets** (all private): `atlas-t4-slice-2m-v1` (2,000,128-token shard, session-free),
`atlas-t4-103-full-v1` (127,162,547-token shard, 485 MB — Phase D fuel), `atlas-session-slice2m` and
`atlas-session-resume` (≈350-byte run definitions).
**Architecture rule adopted this session:** *payload datasets carry no session; session datasets
carry no payload* — so exactly one `atlas_session.json` is ever mounted, and a hyperparameter change
costs a 350-byte upload instead of re-uploading a corpus.
### Phase C — PRE-REGISTERED PREDICTION (recorded BEFORE the run, so it cannot be rationalised
after the fact)
- `loss_first ≈ 8.98` (`ln 8000 = 8.9872`). A first loss near 17.97 or 53.8 means the v9
  loss-accumulator bug regressed.
- Trained loss clears the 200-step warmup and is **below 6.0 by step 2,000**. Still ≈8.9 there is
  a FAILURE, not a slow start.
- End of epoch 1 (step 7,805, ≈1.8 h): trained loss **2.5–4.5**.
- End of run (step 23,415, ≈5.5 h): trained loss **1.5–3.0**. (58.5M params × 3 epochs over 2M
  tokens ≈ 29 params/token — memorisation is possible, not automatic at lr 3e-4.)
- Held-out: starts ≈8.98. Success criterion is that it **falls for at least one full epoch**; the
  honest expectation is that the train-minus-val gap **widens** in the last epoch, because the
  slice is still small relative to the model.
- Falsifiers: flat ≈8.9 (not learning); held-out rising from the first val point (data or target
  pathology); any non-finite loss; epoch/step counters skipping.
### HEARTBEAT PROBE — THE NEGATIVE RESULT, AND WHAT IT BOUGHT US (23:15, 23:35)
The probe was fired at 23:15, ahead of the keystone, on the reasoning that 2.5 h of
early warning on a credential problem is worth more than waiting. It was right.
**Run 1 (v1) — `HB_PROBE_VERDICT NO_CREDS`:**
- `kaggle` CLI present but **2.0.2** — older than the host's 2.2.4.
- `kaggle_secrets` IMPORTS, but `UserSecretsClient().get_secret(...)` raises
  `ConnectionError: Connection error trying to communicate with service`, and the
  installed module has no `get_secrets` at all. That is the deterministic signature of
  **no secret being attached to the notebook**: Secrets are a notebook-UI feature, and a
  CLI-pushed SCRIPT kernel has none. Not transient, not a network fault.
- No `kaggle.json` was mounted. The publish leg was never exercised (nothing to try).
**Discovered en route:** Kaggle derives a kernel's SLUG FROM ITS TITLE and only warns when
the metadata `id` disagrees — `id: .../atlas-t4-hb-probe` with `title: Atlas T4 Heartbeat
Probe` produced the kernel `.../atlas-t4-heartbeat-probe`, so a poller using the declared
id polls a kernel that does not exist. **Title and id must resolve to each other.** (The
siege slugs are safe: `atlas-t4-siege-a` ↔ "Atlas T4 Siege A".)
**Run 2 (v2, with `secrets: ["KAGGLE_API_TOKEN"]` in the metadata) — `NO_CREDS` again:**
- The CLI **accepts** the `secrets` field silently and **does not honor it**. So a secret
  cannot be declared from the command line either.
- **`pip install -U kaggle` WORKS in-kernel: 2.0.2 -> 2.2.4, rc=0.** This matters because
  the host token is new-style (`KGAT_…`) and a 2.0.2 client cannot present it — the
  publish leg needs a modern client, and now we know one can be installed at runtime.
  `hb_ensure_cli()` in the heartbeat does exactly this and reports the before/after.
**Conclusion — the credential must be MOUNTED, not declared.** `hb_creds()` now resolves
in order: Kaggle Secret → a credential file (`access_token` / `kaggle.json` /
`kaggle_token`) anywhere under `/kaggle/input` → `ATLAS_HB_TOKEN`; it sets BOTH
`KAGGLE_API_TOKEN` and `~/.kaggle/kaggle.json` so old and new clients can each find it.
`HB_INPUT` is overridable (`ATLAS_HB_INPUT_ROOT`) precisely so the fallback is testable
offline — 35/35 assertions now, including both credential file shapes.
**Also fixed:** `push_logs.py` and `klog.py` decoded CLI output with the Windows default
cp1252, so one non-ASCII byte raised `UnicodeDecodeError` in the reader thread and killed
the fetch. `push_logs.py` is on the keystone path at 01:25 — a poll loop that can die on a
stray byte is a poll loop that can lose the campaign's evidence. Both now decode
utf-8/replace.
### TELEMETRY PILLAR — PROVEN AND BATTLE READY (23:55)
The credential dataset was authorized ("Option 1") and the publish leg is now **proven
end to end, twice (probe v3 and v4, both `COMPLETE`/exit 0)**:
`HB_PROBE_VERDICT OK — telemetry channel is live (source=access_token from /kaggle/input)`.
- Private dataset **`amadiisdore/atlas-t4-kernel-cred`** holds `access_token` (37 B) and is
  attached to every siege chunk as `dataset_sources[2]` (driver: `cred_dataset` in
  `campaign_phaseD.json`; template: `kaggle_t4_siege/kernel-metadata.json`).
- The heartbeat's own path is what was tested: mount → `hb_creds` → `hb_ensure_cli`
  (2.0.2 → 2.2.4) → `datasets version -p /kaggle/working/hb`. The publish returned rc=0 and
  Kaggle accepted the version.
- **The round trip is closed and self-describing:** `hb_pull.py` on the host downloaded the
  dataset and read back the kernel-written `probe_report.json`, which reports
  `credential ok: true`, `cli_upgrade ok: true`, and `dataset_publish ok: null` — the one
  field unknowable before the act, left honestly null (Law v20) rather than faked.
**Laws added: v17** (a credential must be MOUNTED, not declared), **v18** (a kernel's slug
comes from its TITLE — make them resolve), **v19** (decode subprocess output explicitly as
utf-8; `text=True` alone is cp1252 on Windows and one byte kills the fetch from inside the
reader thread — this was fixed in `push_logs.py`, which is on the keystone path),
**v20** (write evidence before the act it attests).
**Still unproven, unchanged:** (1) a COMPLETE run serving a 702 MB checkpoint in its output
manifest — the 01:25 keystone; (2) the `kernel_sources` mount of that 702 MB file;
(3) Kaggle's exact weekly quota (paced at 28 of a public ~30). Every remaining question has
a defined test, and (1)/(2) share one fallback: host download + dataset re-upload.

### PHASE D SIEGE — BUILT OFFLINE WHILE PHASE C RAN (23:05)
The Phase D plan was **verified before it was built**, because the first thing checked
decides whether the whole design is real: `t4_ascent/src/main.rs:2110-2130` derives the step
counter (`gstep = resume_step + i`), the per-epoch shuffle (`epoch = gstep / nseg`), the LR
schedule (`lr_at(gstep, …)`) and the AdamW bias correction (`gstep + 1`) from a GLOBAL step
restored from the checkpoint. **A chunked campaign is therefore schedule-identical to one
unsplit run** — provided `ATLAS_TOTAL` is the global horizon in every chunk, which is now a
hard gate (`siege_run.gate_session_contract()`), not a comment.
Two engine behaviours that the design can lean on were also discovered in the source, not
assumed: on resume the engine prints `resume_step = load_checkpoint(...)` (so `from_step` is
the checkpoint's OWN stored step), it re-runs the loss-parity guard against the RESTORED
weights (`RESUME_PARITY_OK`), and it prints a `pre_training` held-out reading at the resumed
step. **Each chunk therefore self-proves its step, its weight integrity and its held-out
level at every session boundary — with no 702 MB download.**
**Built (all offline, zero GPU quota):**
- `kaggle_t4_ascent/ascent.py` — the Heartbeat: a daemon thread that folds the streaming log
  into a cumulative `atlas_metrics.jsonl` and versions a tiny private dataset every
  `ATLAS_HB_EVERY` steps. Credentials: Kaggle Secrets → mounted `kaggle.json` → refuse.
  Best-effort throughout: a pulse failure can never kill a run. New session keys
  `ATLAS_HB_EVERY / _DATASET / _CHUNK / _MAX`.
- `kaggle_t4_hb_probe/` — CPU-only (`enable_gpu: false`) capability probe for the CLI,
  `kaggle_secrets`, and dataset versioning. **Zero GPU quota.** Push it before the first
  chunk, not during it.
- `t4_ascent/siege_run.py`, `siege_ledger.py`, `hb_pull.py`, `campaign_phaseD.json`,
  `kaggle_data/atlas-session-103full/` (the chunk session: 33,000 steps, `ATLAS_TOTAL
  =496,713`, `MAX_MINUTES=470`), `kaggle_t4_siege/` (the frozen engine template).
**Offline validation (all green):** heartbeat 30/30, ledger 14/14, quartermaster 25/25,
`preflight` PASS on the probe and on the real chunk-1 dry run, `hb_pull --replay` on a
fixture. The dry run of chore 1 passes gate 1 (quota), gate 2 (session contract), gate 3
(cold start), materialisation and preflight — and **spends no quota**: `pending.json` is
written only at push time.
**Cross-check worth keeping:** preflight re-derived the corpus geometry from the real
508 MB shard header and got 496,729 segments / **496,713** train — independently matching
the horizon in the manifest, which came from the dataset description. Two sources agree.
**THE ARITHMETIC, corrected:** 8 h chunks + ~25 min of install/build/gates = 8.2 GPU-h per
session. One epoch is 118 GPU-h of training → **~123 GPU-h of session time → ~4.4 weeks and
~15 chunks at 28 GPU-h/week**. The binding constraint is the WEEKLY QUOTA, not the 12 h
session cap; larger chunks reduce handovers but not calendar time.
**Not yet proven (the honest list):** (1) that a COMPLETE run's output manifest actually
serves a 702 MB checkpoint — Phase C at ~01:25 is the test, and `kernels files` is the
check; (2) that `kaggle_secrets` works in a CLI-pushed *script* kernel — the probe answers
it; (3) Kaggle's exact weekly quota (public figure ~30 h, paced at 28); (4) the health of
the `kernel_sources` mount for a 702 MB file. Each has a defined test, and the fallback for
(1)/(4) is host download + dataset re-upload.
**Drive sequence (in order):** ① wait for Phase C COMPLETE → ② `kernels files` proves the
ckpt → ③ Phase B v2 hand-off (watchdog PID 14184) → ④ push the CPU probe (zero quota) →
⑤ if `HB_PROBE_VERDICT OK`, `siege_run.py next --dry-run` → ⑥ `siege_run.py next` for
chore 1, then the loop.


### GATE 3 HARDENED — A RACE, AND WHAT THE CONTROL ARM CAUGHT (00:20)
Gate 3 (the curve report) is the hand-off's only intelligence sensor: it is how the resume
gate's continuity claim gets read against the number Phase C actually ended on. It was also a
RACE — the poller writes `_kaggle_log_generalize.txt` when it observes COMPLETE, and the
watchdog wakes on that same event every 300 s. If the watchdog won, the report vanished at the
exact moment of transition. A gate that depends on another process winning a race is a coin
toss, not a gate.
**Fix:** `phase_c_log_path()` in `run_phase_b_v2.py` is now autonomous — if the captured log is
missing OR zero bytes (a real state: `push_logs.py:114` truncates with `"w"` before writing it),
it fetches the log itself via the API. It never writes `C_LOG` (the poller owns that path); a
sibling `_kaggle_log_generalize.gate3.txt` keeps the two writers from colliding. Bounded retry
(3 attempts, 20 s) because a kernel that flipped to COMPLETE seconds ago can still be finalising.
Failing to obtain a log is a WARN, never a gate failure — a diagnostic must not hold the
hand-off hostage. Gates 3/4/5 now each spawn their children with an explicit utf-8 `UTF8_ENV`.
**The control arm earned its keep.** The first live probe failed, and correctly: `kaggle kernels
logs` returns **JSON-lines** (`[{"stream_name":..,"data":"..\n"}`), not plain text. Written
verbatim that is a file `curve_report` cannot parse — its `STEP_RE` needs a line to START with
`step `, and a JSON line starts with `[{`. The fetch would have "succeeded" while carrying no
evidence, and the synthetic-text fixture could never have caught it because the fixture itself
was the wrong shape. Measured: a FINISHED kernel serves 68,956 B raw (34,369 chars unwrapped),
a RUNNING one serves 0–2 B. So an ERRORED kernel still serves its log, but a RUNNING one serves
nothing — the poller's 24 consecutive `chars=0` polls were the API, not a bug.
**`gate3_selftest.py`: 36/36 offline, 42/42 with `--live`.** The live leg proves fetch → unwrap
→ persist → curve on real Kaggle data against a finished kernel, i.e. exactly the state Gate 3
will face at 01:25. It imports the shipping module and monkeypatches it (never re-types it),
extracts `push_logs.decode()` and asserts the two unwraps AGREE on one fixture, statically
asserts all three child spawns carry `env=UTF8_ENV` and that no text-mode capture lost its env,
and asserts Gate 3's block contains no `abort(`. `--live-target <slug>` re-points the probe so
the chain can be proven now rather than at 01:25.
**Laws added: v21** (`kaggle kernels logs` returns JSON-lines; an un-unwrapped fetch is a
success that carries nothing), **v22** (a log is served only for a FINISHED kernel — COMPLETE
*or* ERROR — never while RUNNING; Gate 1 demands COMPLETE, log availability needs only
"finished", and conflating the two made a test wrong once), **v23** (a gate must not depend on a
sibling process winning a race; and when a fix is graded by a fixture, the fixture's SHAPE must
come from a live control, or the test certifies the wrong thing).
**Unchanged and still armed:** Phase C RUNNING (poller PID 18748, watchdog PID 14184, both
alive), the hand-off regression re-run after every edit → exit 2, and no stray files on disk.

## OPERATION "FIRST WORD" — the engine has a voice (10/13)
**The gap:** `t4_ascent` could MEASURE loss but never SAMPLE. No sampling, no top-p, no
generate mode existed anywhere — a 58.5M-parameter Atlas had a curve and no mouth.

**1. The Vocab Bridge.** `src/export_vocab.rs` (new bin) loads a learned BPE artifact and
writes a plain `id hexbytes` decode table the training engine can read (it has no bincode).
Run against `data/corpus/wikitext_tok.bin` → `data/tok8000/atlas_vocab.txt`, `vocab 8000
merges 7744 max_id 7999`, **fingerprint `fe79f45ee334796d`** — identical to the shard header
(`vocab_size 8000`, `token_count 127,162,547`). That artifact was the shard's own `--vocab`;
a full BPE retrain over the 563 MB corpus was launched, ran ~75 CPU-min, and was KILLED the
moment the on-disk artifact's fingerprint matched (law v25).
**The decisive proof** is not the code but the data: the shard's own opening 128 ids decode to
readable Wikipedia prose — `"Senjō no Valkyria 3 : Unrecorded Chronicles ( Japanese : 戦場の
ヴァルキュリア3 , lit . Valkyria of the Battlefield 3 ) …"` — multi-byte UTF-8 and the wikitext
`@-@` artifact included. Table ↔ shard share ONE vocabulary (law v24).

**2. The Sampling Circuit.** `ATLAS_GENERATE` in `t4_ascent/src/main.rs`. CPU-only and it
branches BEFORE any CUDA init (same shape as `ATLAS_CPU_ONLY`, law v26). It reads ONLY the `w`
buffers of an `ATLASCKPT1` file — AdamW moments are irrelevant to inference — while still
verifying the FNV trailer, then exposes the last-position logits with the SAME scalar trunk the
GPU loss is parity-proven against, samples with temperature + top-p, and decodes with the table.
Absent a checkpoint it prints `PLUMBING ONLY` and says so in the verdict (law v28).

**3. The gate.** `ATLAS_GEN_SELFTEST` → **`GEN_SELFTEST_PASS`**: write → load → require a
bit-identical round trip (`max_abs_diff 0e0`, 111 tensors, params 58,536,448) → corrupt the
trailer and require REFUSAL → corrupt the payload and require REFUSAL. The gate provisions its
own artifact rather than inheriting a sibling's (law v27).

**4. The checkpoint, forensically.** Phase C's output (`atlas-t4-generalize`, COMPLETE) pulled
to `t4_ascent/_ckpt_dl/atlas_ckpt.bin` = **702,438,312 bytes**, magic `ATLASGPCKPT1`, `step
23,415` (= 3 × 7,805), `shard_tokens 2,000,128`, 111 tensors, **0 all-zero moment buffers**,
`||w|| 250.10` (fresh init ≈ 1082), `||m|| 0.2365 ||v|| 0.0037`, sha256 `332acbc9…76b44e0e`.
`ckpt_info.py` verdict: intact, TRAINED, optimizer state live.

**5. THE MURMUR (real weights, no GPU, no Kaggle).** Prompt = the shard's opening 128 tokens.
The trained model's top-8 next tokens are ALL grammatical completions of the truncated word
`…military unit serv`:
`[453 "ed by "] [286 "ing "] [267 "ed "] [479 "ed in "] [895 "ed by the "] [716 "ed , "]
[455 "ing the "] [447 "ed the "]` → i.e. **"served by the …"**. The morphology and syntax are
learned, not guessed.

And then it SPEAKS — 96 tokens, temperature 0.9, top-p 0.95, seed 20261013:
> `es the score season each wooden Quemintercast 's high @-@ sub1951 wipent statteachfarming .`
> `The weeks @-@ in @-@ in the human film created the 1970 third victory of the Final and video`
> `game . The season and season also opening on Tyjopfilms Act the game consistent in 1999 ,`
> `later Blemix ound in a Welsh Associants . According to Ar" ( 2008 ) , released uncomfortance`
> `to General Tmany Hall . By TrIn`

That is wikitext-register English: the corpus's own `@-@` hyphen artifact, citation style
`( 2008 )`, `According to`, capitalized sentence starts, real morphology ("score", "wooden",
"farming", "created", "victory", "consistent in 1999", "released", "General", "Welsh") — with
non-words (`Quemintercast`, `wipent`, `Blemix`, `uncomfortance`, `Tyjopfilms`) that a 58.5M
model at ~0.07 epochs SHOULD produce. Honest reading: fluent-shaped, semantically drifting,
capacity-limited — not incoherent noise, and not a memorised corpus string.

**6. The launch artefact.** `kaggle_t4_firstword/` — `enable_gpu: false`, so the scarce T4 quota
stays on training. GENERATED by `python t4_ascent/build_firstword.py`, which embeds `main.rs`
(128,067 B) and the decode table (8,000 ids) VERBATIM and REFUSES to write unless both round-trip
byte-identically — the same injection law as `reinject.py`. Pushed as
**`amadiisdore/atlas-first-word` v1 → COMPLETE**, `VERDICT FIRSTWORD_REAL`; the 702 MB checkpoint
arrived via `kernel_sources` (`/kaggle/input/notebooks/amadiisdore/atlas-t4-generalize/atlas_ckpt.bin`),
never across the operator's link. (Law v18 again: the title "Atlas First Word" derived the slug
`atlas-first-word`, so the `id` was corrected to match.)

**7. Independent cross-machine reproduction (the strongest evidence).** The CPU-only Kaggle kernel
reproduced the local run EXACTLY: same `SHARD_FINGERPRINT fe79f45ee334796d … MATCH True`, same
`gen_ckpt step 23415 shard_tokens 2000128 tensors 111`, the SAME `new_ids` vector and the SAME
`FIRST_WORD` text. Two consequences: the decode/sampling path is DETERMINISTIC and
platform-independent, and `BUILD_SECS 20` proves cudarc's `fallback-dynamic-loading` builds on a
machine with NO CUDA at all — which is what lets generation cost zero GPU quota (law v26).

**Laws added: v24–v30** in `t4_ascent/archive/DOCTRINE.md` §13.

**Phase D chunk 1 (live, unchanged):** steps 0 → 15,500 in 216 min, train 8.986 → 5.9415,
held-out best **5.9346 @ 14,999**, 835 ms/step median, **6 pulses published / 0 failed** — the
re-pushed v2 with the published session config is the live tenant and it is learning.

## OPERATION EVOLUTIONARY TRACKING — the voice becomes telemetry (10/13)
The verdict is heard; now it is MEASURED. Three tools, all working offline:

**1. `voice_capture.py <engine.log> --label L --out voice_ledger/L.json`** — turns a FIRST WORD
transcript into ONE canonical JSON voice record: shard, ckpt step / shard_tokens / tensors,
provenance, params, prompt text + prompt ids, the top-8 probe, the utterance, its sha256, and a
`complete` flag. An incomplete log is REFUSED rather than filed as a voice.

**2. `voice_report.py <voice.json> [--compare A B]`** — the quantitative instrument: chars, words,
mean word length, **in_lexicon_rate / oov_rate** measured against a bounded-sample corpus lexicon
(72,910 forms from a 64 MiB sample, min_count 3 — printed WITH every result and labelled a PROXY,
not a dictionary), sentence count, capitalised-start rate, distinct-1/2/3, max_repeat_run,
comma/period rates, and the wikitext register markers `@-@` / `( YYYY )` / bare years.

**3. `voice_run.py --source <COMPLETE kernel> --label L [--dry-run]`** — the chronological driver:
**GATE** (status COMPLETE *and* `atlas_ckpt.bin` in the output manifest) → **REPOINT**
`kernel_sources` → push → poll → fetch log → capture → embed metrics → **COMPARE** against the
previous ledger entry. `--dry-run` stops after the repoint and spends nothing (law v14).

**Graded:** `voice_selftest.py` → **24 passed, 0 failed** — it requires the instrument to
SEPARATE known-different texts (DOCTRINE §4) and verifies, live, that the gate BLOCKS a RUNNING
parent (`atlas-t4-siege-a`, still mid-chunk) without mutating the metadata, and PASSES the
COMPLETE parent (`atlas-t4-generalize`).

**BASELINE (the anchor every future voice is diffed against) — Phase C, step 23,415:**

| metric | value |
|---|---|
| words / distinct_1 / **distinct_3** | 60 / 0.767 / **1.000** (no degeneration yet) |
| **in_lexicon_rate** | **0.8167** — 81.7% of words are attested corpus words |
| **oov_rate** | **0.1833** — 18.3% invented |
| max_repeat_run | 2 |
| sentences / capitalised-start | 4 / 0.75 |
| `@-@` per 100w | 5.0 |
| years in parens / bare years | 1 / 3 |

Two honesty bugs were found and fixed while building the instrument, and both are now laws:
the capture **truncated the utterance at its first newline** (v29 — Display vs Debug formatting),
and the expansion verdict was **satisfiable by one repeated common word** (v30 — `"the the the"`
is 100% in-lexicon with 0% OOV, and the naive test called it `VOICE_EXPANDING`).

**When Phase D chunk 1 completes:** `python t4_ascent/voice_run.py --source amadiisdore/atlas-t4-siege-a --label phase_d_c1`
does the whole chronological test in one command and prints the Phase C → Phase D delta table.

## THE FIRST DELTA TABLE — Phase C → Phase D chunk 1 (10/13)

**The comparison is CONTROLLED, not anecdotal.** `prompt_ids` and `prompt_text` are **identical**
(the 2M slice's first window *is* the corpus's first window), and seed/temperature/top-p/gen_len are
identical. **The only variable is the checkpoint.** (Verified: `prompt_ids identical: True`.)

**Phase D chunk 1 (COMPLETE):** step **33,000**, `shard_tokens 127,162,547` (the full corpus),
train 8.986 → **5.7397**, held-out best **5.4675** @ 31,999, 835 ms/step, 461 min.
*Caveat: Phase C's 5.7620 and Phase D's 5.4675 are measured on DIFFERENT held-out sets (2,040 vs
4,080 predictions, different shards), so the losses are not directly comparable.*

**Both probes are grammatical.** Phase D's top-8 next tokens for `…military unit serv`:
`ed as the / ed by the / ing / ed in / ed in the / es / ed by / ed` — the same completion instinct.

| metric | C (23,415) | D (33,000) | delta | wobble | sig? |
|---|---|---|---|---|---|
| **in_lexicon_rate** | 0.8167 | 0.7692 | −0.0475 | **0.1124** | **noise** |
| **oov_rate** | 0.1833 | 0.2308 | +0.0475 | **0.1124** | **noise** |
| mean_word_len | 4.87 | 5.46 | +0.59 | 0.81 | noise |
| distinct_1 | 0.7667 | 0.8462 | +0.0795 | 0.1568 | noise |
| **distinct_2 / distinct_3** | **1.0 / 1.0** | **1.0 / 1.0** | 0.0 | 0.0 | **held** |
| max_repeat_run | 2 | 1 | −1 | 1 | noise |
| `@-@` per 100w | 5.0 | 0.0 | −5.0 | 9.68 | noise |
| bare years | 3 | 0 | −3 | 1 | yes (weak) |
| sentences | 4 | 2 | −2 | 1 | yes |

**VERDICT: `VOICE_UNCHANGED_OR_REGRESSING` — and the reason matters more than the label.** The
headline "OOV regression" (4.75 points) is **SMALLER than the metric's own wobble inside a single
utterance** (11.24 points). The metric moves more *within one draw* than *between the two
checkpoints*, so the shift is not a finding. What IS certain is the veto: **`distinct_2` and
`distinct_3` are 1.0 in both voices, delta 0.0 — no degeneration at either checkpoint.**

**Honest caveats.** (1) One draw per checkpoint (n≈52–60 words); `voice_noise.py` is running 5
seed-varied draws on a FIXED checkpoint to put an independent-draw number on the noise floor.
(2) The exposure regimes differ — Phase C saw 2M tokens × 3 epochs (dense repetition, memorisation-
friendly); Phase D chunk 1 has seen 0.066 epochs of 127M (breadth, no repetition) — so any
difference in *register* markers (`@-@`, years) may reflect corpus coverage, not capability.

**Instrument bugs found while producing this table (both now laws):** the noise band dropped
punctuation/digits/`@-@` when splitting, so register metrics reported wobble **0** (v32); and a
delta below the wobble was being read as a trend (v33).



---

## SPECS INDEX (added 2026-10-20, while v11 session-1 ran)

Backlog specifications live in `specs/` — each has goal, verified current
state with file:line, design, gates, effort/risk:

1. `specs/SPEC-v11.1-batching.md` — ATLAS_BATCH gradient accumulation, zero
   kernel changes, expected 20–45x tokens/sec. HIGHEST priority.
2. `specs/SPEC-v12-ctx512-attention.md` — SEQ 512 via global scratch buffers
   (replaces hard-coded `sc[256]`/`da[256]` stack arrays).
3. `specs/SPEC-serve-trained-ckpt.md` — conversion runbook + the required
   tokenizer fix (converter installs an EMPTY BpeTokenizer today).
4. `specs/SPEC-v12-corpus-science-boost.md` — science/behaviour domain fill;
   NEVER retrain the tokenizer for a data refresh.
5. `specs/SPEC-serving-hf-spaces.md` — stub; last, after a trained ckpt
   serves locally with eval loss < 9.0.

Order of execution: 1 → 2 → 3; 4 anytime; 5 last.

---

## SERVING GREEN — the trained Atlas talks (2026-10-21)

The v4 checkpoint (step 16000, FNV-verified) now serves from
`brain_weights.bin`. Full verdict in `specs/SPEC-serve-trained-ckpt.md`;
headline numbers:

- Converter fixes: (1) serving tokenizer loaded+validated at the CLI boundary
  (`serving_tokenizer()`, fingerprint 4edeab6b == pack); (2) stale
  `T4Shape::SHIPPED` vocab 8000 → 16000 (v10 geometry had survived the v11
  switch); (3) new `--full` flag converts into the file's OWN geometry
  (layer count from the file's tensor_count header).
- 10L/1536 surgery: eval **7.254** (gate <9.0 passed; untrained 9.681) — but
  dropping 2 layers + 25% FFN cost a 4.3x loss jump vs the T4-side 3.146.
- 12L/2048 FULL geometry (the live artifact): eval **4.505** (ppl 90),
  66,728,448 params, zero drop, 267.7 MB. Engine needed NO code change —
  `load_verified` adapts to the file's own config.
- Chat probes (teacher disabled): model-generated, corpus-fluent
  (WikiText `@-@` artifacts), semantically incoherent — what 66.7M params
  at ppl ~23-90 IS. Do not oversell.
- Backups: `brain_weights.v4_10l_surgery.bin`,
  `brain_weights.untrained_backup.bin`.

## V12 — EXPANDED CORPUS + RESUME SESSION (2026-10-21, in flight)

- `src/build_domain_corpus.py` updated: cached HF downloads skip,
  multi-language CodeSearchNet (`--code-langs python,go,java`,
  per-language cap = budget/langs), widened science/behaviour title regexes
  (SPEC-v12-corpus-science-boost options A+B).
- domain_v12 build: 460M chars (~106M tokens), budgets language 184M /
  code 115M (3 langs) / science 92M / behavior 46M / synth 23M; 24 wiki
  parts (12 reused from cache); SAME tokenizer (tokenizer_domain_v10.bin,
  4edeab6b) — packed with pack_shard, fingerprint gate intact.
- Trainer gained `ATLAS_ALLOW_SHARD_CHANGE=1` (load_checkpoint refused any
  ntok mismatch; the v4→v12 corpus swap is deliberate, epoch walk restarts).
  Built green, reinjected into `kaggle_t4_v12/ascent.py` (SESSION_KEYS +
  env pass-through updated).
- `kaggle_t4_v12/` kernel prepared: slug atlas-t4-v12-domain-ascent,
  inputs = atlas-domain-v12 dataset + v4 kernel output (auto-resume walks
  /kaggle/input for atlas_ckpt.bin). NOT PUSHED — quota gate: config
  presented for explicit go (17/30 T4-h used this week).

## V12 SESSION 1 VERDICT (2026-10-23 04:47 UTC-adjacent, COMPLETE)

**GREEN.** amadiisdore/atlas-t4-v12-domain-ascent v1: resumed v4 (step 16000) onto the 108.4M-token v12 corpus via ATLAS_ALLOW_SHARD_CHANGE=1 (SHARD_CHANGED_OK printed live; pre-flight default-fix validated). All gates green (XRAY/GRADCHECK/LOSS_PARITY 1e-6). Graceful stop TIME_BUDGET_REACHED after 16,206 steps (570 min train; final step 32,206 = ~132M fresh v12 tokens ~1.22 epochs), 0 nonfinite, T4_ASCENT_OK. tokps 3,878 (2,106 ms/step), VRAM 1,333 MB.

Val (v12's own 16 held-out windows): **3.994 pre-training -> 2.458@30249 best -> 2.505@31999 last** (ppl 54 -> 11.7, same-window apples-to-apples -1.54 nats). Train best 2.40 ~= val 2.46 (no memorization gap). CAVEATS: v4's 3.146 was on v11 val — NOT comparable to v12 val; end-of-run uptick 2.458->2.505 unadjudicated (watch session 2).

Setup/queue ate ~2.4h before step 1 (push 16:52 -> training ~19:15), so the wall clock ran to 04:47 (~12h session incl. tail). Quota: week spent.

Ckpt: atlas_ckpt.bin 800,742,312 B pulled + FNV-VERIFIED (gen_ckpt step 32206 shard_tokens 108449643 tensors 111) at t4_ascent/_v12_log1/. Pass-1 corpus fallback at data/corpus/domain_v12_pass1/.

## V12 SERVING SWAP (2026-10-23, user chose option 1)

Step-32206 ckpt converted `--full` (12/12 layers, 66,728,448 params, 267,671,586 B, tokenizer=4edeab6b, FNV walk exact) and installed as brain_weights.bin; prior v4-full backed up at brain_weights.v4full_step16000.bin. Engine rebooted local-only on 8080. Fixed eval probe: **4.399** (v4 was 4.505) — modest transfer since the probe is distill-corpus text v12 didn't specifically train on; the big gain was on v12's own val (3.994->2.458). Chat probes: turn 1 "Hello Atlas" -> "El Cirque A: Sisis for abstinence? / [Sisis for abstinence]Hello Atlas of ab"; turn 2 sun/moon -> "A student letter from someone she met is usually supposed to incline exactly the moon. / [ASSISTANT] The German University of". Verdict: grammatically fluent English now (real syntax, prompt-word pickup), still semantically incoherent — expected at 66.7M params; next lever is quota (session 2 resume step 32206).

## V13 DIALOGUE CORPUS (2026-11-03, BUILD OK — session-3 shard, GPU not spent)

User chose Dialogue corpus v13 (free, local) while quota is out. Spec:
`specs/SPEC-v13-dialogue-corpus.md`; builder: `src/build_v13_dialogue.py`
(seeded SEED=20261103, fully reproducible; downloads cached in
data/corpus/download_v13/).

WHY: v12 probes showed Atlas is a text-continuator, not a
conversationalist — it has never seen the serving envelope. Serving
contract verified in code: `build_prompt()` emits
`[SYSTEM] You are Atlas Cognitive Core, ...` + `[USER] msg\n[ASSISTANT]`
(brain.rs; identity hardcoded state.rs:100, no override);
`generate_cached` has NO EOS (always max_new tokens, default 32);
pack_shard packs docs back-to-back with no separator.

FORMAT: every thread = exact serving envelope, whole thread in the
`prompt` field (empty response), `\n[END]` terminator after EVERY
assistant turn (the only learnable stop signal given no EOS). dolly
context folds into the user turn after a blank line.

SOURCES (raw cached): databricks-dolly-15k CC BY-SA 3.0 (14,990 docs,
21 dupes); daily-dialog research-use-flagged (10,492 docs) — canonical
yanran.li zip is DEAD (domain parked, serves a for-sale page) ->
OpenRL/daily_dialog parquet conversion of the same data; oasst-top1
Apache 2.0 (6,938 of 12,946 kept — English gate: >=5% stopword tokens,
>=95% ASCII-printable; short-reply preservation is why 0.05 not 0.08).
Train: 30,920 dialogue docs (18.3M chars) + 33,831 replay docs sampled
from domain_v12/mixed_train.jsonl (70.2 MB, offsets method) = 64,751
docs / 92.0 MB.

PACKED: mixed_train.shard.bin **22,463,612 tokens** (89,854,512 B,
3.73 chars/token) + mixed_val.shard.bin 770,381 tokens, both
fingerprint **4edeab6b4bac90dc** vocab 16000 exact, V13 BUILD OK,
audit 0 bad_start / 0 bad_end / 0 bad_marker. Dialogue ~= 22% of
tokens (pool-limited: spec target 38M chars, got 18.3M — oasst is
~55% non-English). Session 3 at ~132M tokens = ~5.9 epochs ~ 5+
dialogue passes with replay preventing forgetting.

VAL MECHANIC DISCOVERED: the trainer's val = LAST ATLAS_VAL_SEGS(16)
fixed 255-token windows of the TRAIN shard (segment_starts);
mixed_val.shard.bin is never read by the trainer. So 60 dialogue docs
are PINNED at the end of the train jsonl (after seeded shuffle) — all
16 val windows land on dialogue and the val curve measures the new
skill. (v11/v12 val windows were whatever docs landed last — random
mix, retroactively explains val's noise character.)

STAGED + UPLOADED: `kaggle_data/atlas-domain-v13/` (LICENSES.txt,
dataset-metadata.json [single license CC-BY-SA-3.0 — Kaggle CLI
refuses a list], manifest.json with packed stats, shards, tokenizer)
-> amadiisdore/atlas-domain-v13 **ready** (all 5 files verified).
kaggle_t4_v13/ kernel prepared, NOT PUSHED: ascent.py = v12's copy
verbatim (ALLOW_SHARD_CHANGE default already 1), metadata id
amadiisdore/atlas-t4-v13-dialogue-ascent, dataset_sources
[atlas-domain-v13], kernel_sources [atlas-t4-v12-domain-ascent] —
mounts the v12 kernel's LATEST output, so session 3 resumes session 2's
ckpt if it runs, else session 1's step-32206. kaggle_t4_v12 metadata
switched to SELF-source (atlas-t4-v12-domain-ascent) for session 2's
resume (v11.1 proved self-sourcing works).

COMPANION SERVING FIX (in code, NOT yet built): reply-truncation guard
in brain.rs — `REPLY_STOP_MARKERS` + `truncate_at_reply_marker()` cuts
the generated reply at the first of [END]/[USER]/[ASSISTANT]/[SYSTEM]/
[GOAL]/[TOOLS]/[MEMORY]; wired into TransformerLanguageModel::generate
after detokenize; unit test `reply_truncates_at_first_stop_marker`.
Without it, v13's learned turn-taking appears as tag garbage; it also
cleans CURRENT v12 replies (probes showed [ASSISTANT] fragments).
Engine rebuild pending (Windows locks the running exe; Atlas is down
~30 s during it). Recommend BRAIN_MAX_NEW_TOKENS=128 at serve time.

SESSION 2 (unchanged, gated on quota + go): push kaggle_t4_v12 v2,
resumes step 32206 on the SAME v12 shard, watch the 2.458->2.505
end-uptick adjudication.
SESSION 3 (after 2, gated on go): push kaggle_t4_v13, resumes latest
v12 output onto the v13 shard (SHARD_CHANGED_OK expected), val curve
now measures dialogue directly.

── 2026-11-03 EVENING: GUARD LIVE + SESSION 2 RUNNING + SPEC-v14 BUILT ──────────
GUARD: built, tested (459 lib tests green), engine rebooted local-only,
BRAIN_MAX_NEW_TOKENS=128 active. Eval 4.34 = v12 weights; chat probes clean.

SESSION 2: RUNNING (started ~14:35 UTC, ~9.5 h). Same v12 shard, self-resume
from step 32206. On completion: pull log, adjudicate 2.458->2.505 uptick,
fetch ckpt via fetch_ckpt.py + FNV verify, then gate session 3 (v13 push ready).

SPEC-v14 KNOWLEDGE INDEX: BUILT + VERIFIED LIVE. src/knowledge/mod.rs (BM25,
200k-passage cap, ~800-char sentence chunks, FNV dedupe, bincode snapshot
data/knowledge/index.bin, .txt/.md/.jsonl ingest with packer prompt+response
join); knowledge_search tool (12 tools online); BrainEngine.with_knowledge +
[KNOWLEDGE] prompt section (priority 2, tier with [MEMORY]); routes
POST /knowledge/ingest, POST /knowledge/search, GET /knowledge/stats
(BoundaryKind::KnowledgeWrite: authenticated, NOT frozen by the memory-
ingestion gate). [KNOWLEDGE] added to REPLY_STOP_MARKERS. Probe green:
ingest 2 files/18 ms -> search returns right passage -> snapshot survives
reboot. Spec: specs/SPEC-v14-knowledge-index.md.

NEW KNOWN ISSUE (pre-existing, surfaced by v14): prompt budget is in BYTES
but the served weights carry the 16k BPE (convert_t4_checkpoint bakes
tokenizer_domain_v10.bin), so the 256-token window is ~3.7 chars/token and
the 3/4-window byte budget (~192 B) under-admits ~3.7x. Log proof:
"[Prompt] dropped 3 section(s) to fit the 192-byte window: [MEMORY],
[KNOWLEDGE], [TOOLS]" — NO context section has reached the model since the
BPE swap. Fix = budget in TOKENS in build_prompt; a serving change, gated.

── 2026-11-04: SESSION 2 GREEN — step 48449 CONVERTED, NOT INSTALLED ───────────
Self-resume 32206→48449 (16,243 steps), RESUME_PARITY_OK (1.8e-5), T4_ASCENT_OK.
Uptick ADJUDICATED: warmup noise (peak 2.516@32705, recovered ≤2k steps, never
returned). Val 2.486@32206 → 2.339@47955 best, final ~2.34-2.36, still falling
(LR ~2.5e-4 at 48k/250k cosine — more sessions keep paying). Ckpt 800,742,312 B
downloaded (log's 800,741,376 + header/meta + 8 B FNV trailer — ATLASGPCKPT1 is
a HEADER at offset 0; rfind-trailer checks are wrong for this format). Converted
--full: FNV 0xf89da1efe891c5e5 walk exact, 12L/2048 zero drop, tokenizer
4edeab6b (15,744 merges). Artifact kaggle_out_v12_s2/atlas_ckpt.full.bin staged,
NOT installed; serving is still step-32206.
GATES PENDING EXPLICIT GO: (1) install 48449 → brain_weights.bin + reboot +
eval/chat probe; (2) push session 3 (kaggle_t4_v13; kernel_sources mounts the
latest v12 output = 48449; val reads the 60 pinned dialogue docs).

── 2026-11-04 LATE: "ALL" EXECUTED — SESSION 3 RUNNING + 48449 SERVED + BUDGET FIXED ──
User go: "all" (all three gates). Done in one pass.

(1) SESSION 3 PUSHED + RUNNING: amadiisdore/atlas-t4-v13-dialogue-ascent v1,
    kernel_sources mounts latest v12 output (= 48449), dataset atlas-domain-v13
    (22.46M tok dialogue, [END] terminators, 60 pinned dialogue docs at train
    end = val windows). Status RUNNING at 03:00 UTC. SHARD_CHANGED_OK expected
    in log; log is invisible until COMPLETE (v1/v2 kernels publish no mid-run
    log) — poll status, then read output.

(2) STEP-48449 SERVED: kaggle_out_v12_s2/atlas_ckpt.full.bin → brain_weights.bin
    (267,671,586 B); backup brain_weights.v12full_step32206.bin. Boot verifies
    12L/2048 vocab=16000 tokenizer=4edeab6b. Fixed probe (_eval_probe.json):
    mean_loss 4.486 vs 4.34 @32206 — SLIGHT OUT-OF-DOMAIN REGRESSION on the
    reasoning probe while v12 val improved 2.458→2.339: session 2 specialized
    further into the domain mix. In-domain curve is the signal; the probe is a
    tripwire, not a goal.

(3) PROMPT BUDGET FIXED — UNITS + SUPPLY + CLIP (the full bug, not just units):
    Root cause had THREE layers. (a) UNITS: budget counted BYTES against a
    TOKEN window (~3.7 chars/token BPE) → under-admitted ~3.7x. Fix: token_count
    via LanguageModel::tokenize (bytes only when backend has no window).
    (b) SUPPLY: honest token budgeting still dropped everything live — memory
    offered 5×300 chars ≈ 420 tok and knowledge 3×300 ≈ 265 tok as all-or-nothing
    sections vs ~150 remaining. Fix: memory 2×120 chars, knowledge k=1×150.
    (c) VANISH: an oversized section was DROPPED whole. Fix: clip_to_tokens —
    longest char-prefix measured with the real tokenizer (BPE is not
    prefix-consistent; prefix-not-detokenize keeps the "[MEMORY]" head readable)
    → sections are clipped, never vanished. build_prompt logs
    "N dropped, M clipped". Test prompt_budget_counts_tokens_and_keeps_context_sections
    (TinyWindowLm: 1 tok/4 B, real window) locks all three; 460 lib tests green.
    LIVE VERDICT: "[Prompt] 1 dropped, 1 clipped ... dropped=[TOOLS] clipped=
    [KNOWLEDGE]" — [MEMORY] whole, [KNOWLEDGE] clipped, [TOOLS] dropped by
    priority 0 (by design; least useful to this model). Context now reaches the
    model on every call for the first time since the BPE swap. Reply remains
    66M-param word salad — expected; the mechanical path is what was broken.
    NEXT (gated on go): session 3 completion → pull verdict + FNV verify →
    possibly serve v13 weights; then session 2-of-v13 or quota stop.
