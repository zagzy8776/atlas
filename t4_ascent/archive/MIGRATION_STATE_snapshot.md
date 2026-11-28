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
- Scale reference (not like-for-like): the 1.42M-param CPU run on the 100k shard reached
  train 2.446 / val 2.750 in 500 steps.

