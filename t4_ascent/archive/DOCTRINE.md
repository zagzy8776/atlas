# ATLAS ON T4 — DOCTRINE (institutional memory)

Phase 5.1 (verification) is closed. Phase 5.2 (endurance) is open. This file exists so
that nobody — human or agent — has to rediscover any of it.

## 1. The verification protocol (run BEFORE every push; no GPU required)
| Gate | Command | What it catches |
|---|---|---|
| Host build | `cargo check --offline` (in `t4_ascent/`) | borrow/type errors in Rust host code |
| Kernel compile | `python nvrtc_check.py` (local CUDA 12.1 DLL, compute_75) | kernel syntax/arity; prints the audited CE lines; expects ~84.6 KB PTX / 19 kernels |
| Arithmetic rehearsal | `python ce_arith_check.py` | base-conversion and reduction-order errors in the CE head (simulates the kernel's own 256-thread tree reduction in float32) |
| Injection | `python reinject.py` | must print `identical: True` — `main.rs` must be byte-identical to `MAIN_RS` in `ascent.py` |
| Harness syntax | `python -m py_compile kaggle_t4_ascent/ascent.py` | broken Python after injection |
| Stated prediction | write down the expected number AND the number a suspected bug would produce | a result that lands on neither is a NEW class of failure |

## 2. On-GPU gates (they run every session, in this order)
1. **X-Ray** (`ATLAS_XRAY=1`) — 12/12 layers + `final_norm` + logits vs a scalar CPU mirror.
   The comparator diffs the COMMON PREFIX (never short-circuits on length mismatch).
2. **Gradient Parity Gate** (`ATLAS_GRADCHECK=1`) — the derivative, graded:
   dlogits identity; 39 finite-difference probes (eps=1e-3, f64 oracle) across 13 weight
   classes; embedding-scatter structural check; AdamW at t=1; clip mechanism.
   **A RED gate aborts the run before a single training step (`SystemExit(1)`).**
3. **Loss parity** — GPU loss vs an independent CPU reference, tolerance 1e-3 (achieved 1e-6).
4. **Endurance** — streaming, schedule, checkpoints, validation, telemetry.

## 3. The Log Conversion Shadow (the bug that cost the most time)
`float lse = mx + logf(red[0]) / 1.4426950f;` — since `1/1.4426950 = ln 2`, this computed
`mx + ln2*ln(sum)` instead of `mx + ln(sum)`: loss 6.2423 where truth is 8.9872.
| intent | correct | silent mis-write |
|---|---|---|
| `e^x` | `exp2f(x * 1.4426950f)` | `expf(x / 1.4426950f)` |
| `ln(x)` | `logf(x)` **or** `log2f(x)/1.4426950f` | **`logf(x)/1.4426950f`** <- this bug |
| `log2(x)` | `log2f(x)` **or** `logf(x)*1.4426950f` | `log2f(x)*1.4426950f` |
`1.4426950` may MULTIPLY an exp2 input or DIVIDE a log2 result — never divide `logf`.
Signature of the class: a *deterministic, row-agnostic downscale* of the true value, which
reads as an architecture fault instead of an arithmetic slip. Gradients inherit it silently.

## 4. Harness-integrity rules (learned the hard way)
- A comparator must NEVER short-circuit on length mismatch — diff the common prefix.
- An audit must read the buffer the kernel ACTUALLY receives (the old target audit read
  `eng.ids`, which `forward` never wrote: a dead buffer reported "corruption" that wasn't).
- A hypothesis is only evidence if it SEPARATES its alternatives at the tolerance used
  (identity-vs-next-token differed by 0.0009 nats — no discriminating power).
- When a metric contradicts a proven-correct upstream (12/12 layers at 1e-7), suspect the
  metric first. Our mirror had `output_proj` transposed; the instrument was the liar.
- `atomicAdd` accumulators must be zeroed per pass (`self.loss` was not: reported step
  losses counted up as `(k+2) * 8.986644`).


## 5. Endurance architecture (Phase 5.2)
- **Streaming**: segments partition the shard exactly as `src/train/mod.rs::segments_of`
  (contiguous, non-overlapping, order-preserving). The last segment is HELD OUT for validation.
- **Shuffle**: the per-epoch permutation is a pure function of `(n, seed, epoch)` — so a resumed
  session replays the identical order instead of a fresh one.
- **Schedule**: `lr_at` is a line-for-line port of `src/train/optimizer.rs` (linear warmup then
  cosine decay), so GPU and CPU runs share one schedule definition.
- **Checkpoints**: `ATLASCKPT1` binary = weights + BOTH AdamW moments + global step + an FNV-1a
  integrity hash. Moments are non-negotiable: resuming without them silently restarts the
  second-moment estimate (a fresh warmup masquerading as a continuation). A shard-size mismatch
  is refused, not accepted.
- **Graceful stop**: `ATLAS_MAX_MINUTES` breaks the loop BEFORE the worker is killed so the final
  checkpoint lands on disk; a checkpoint is always written at the end.
- **Telemetry**: loss / lr / grad-norm / ms / VRAM / elapsed_min every `ATLAS_LOG_EVERY`;
  held-out `val step ... loss` every `ATLAS_VAL_EVERY`; final summary carries
  `nonfinite_losses`, `grad_norm_max`, `loss_first/last/best` and `T4_TRAIN_OK`.
- **Env contract**: `ATLAS_STEPS ATLAS_LR ATLAS_WARMUP ATLAS_TOTAL ATLAS_WD ATLAS_CLIP
  ATLAS_LOG_EVERY ATLAS_CKPT_EVERY ATLAS_VAL_EVERY ATLAS_MAX_MINUTES ATLAS_CKPT ATLAS_RESUME
  ATLAS_SEED ATLAS_SHARD ATLAS_GC_SEG ATLAS_VAL_SEGS`.
- **Resume across sessions**: Kaggle re-runs attach the previous `/kaggle/working` output as a
  dataset; `ascent.py` walks `/kaggle/input` for `atlas_ckpt.bin` and sets `ATLAS_RESUME`.
  The cheaper route is `kernel_sources` on a second kernel (the parent's output appears under
  `/kaggle/input/...`, so the 702 MB checkpoint never crosses the operator's link).
- **Run-definition-as-data**: a single `atlas_session.json` found under `/kaggle/input` is merged
  into `os.environ` (explicit env wins) and echoed as `SESSION_PARAMS`, so one kernel slug plays
  every role — smoke, resume gate, 3-epoch slice, long haul — with no code fork.

## 6. Kaggle operational facts
- CLI 2.2.4 has NO `kernels pull -l`. Use `kaggle kernels logs <slug>` (the payload is a JSON
  ARRAY whose entries are separated by `"\n,"` -> normalise before `json.loads`) and
  `kaggle kernels status <slug>`. Token at `%USERPROFILE%\.kaggle\access_token`.
- `kaggle kernels push -p <dir>` DOES trigger a run. Never push blind — pass the gates first.
- Poller (`push_logs.py`) keys on TRUE completion (end markers or status COMPLETE/ERROR), not on
  mid-run markers, and runs with a 12 h window. `--dir <kernel dir>` retargets it per phase.
- **LAW (bought with v11): never put a host-side timeout on a training run.** `sh()`'s default
  `timeout=3600` killed a healthy 85-minute endurance run at 3600 s, mid-step, and because the
  stdout was inside a `capture_output=True` pipe it took the WHOLE curve with it. Long jobs run
  through `sh_run()`: streamed line-by-line to stdout, log rewritten to disk every 25 lines, and
  no host timeout at all — the engine's `ATLAS_MAX_MINUTES` is the only stop condition.
- **LAW: datasets mount at `/kaggle/input/datasets/<owner>/<slug>/`** on current Kaggle. Shard
  discovery honours `ATLAS_SHARD` when the path exists, else matches its basename, else the 100k
  smoke name, else the largest shard — never a silent substitution.
- **LAW: dataset slugs are globally unique, and a private dataset by another user is invisible to
  search.** A "title already in use" error on a brand-new title means the SLUG is taken; change
  the slug, not the title.
- **LAW (bought with v11, paid for twice): a KILLED run's output is not a fixture.** The errored v11
  version persisted NOTHING — `kaggle kernels files amadiisdore/atlas-t4-ascent` lists only the
  previous version's log, so its checkpoint existed only on the dead machine. Two consequences:
  (1) a child kernel that needs a parent's checkpoint must point `kernel_sources` at a COMPLETED
  version, and (2) never trust that a checkpoint is retrievable — confirm it with `kernels files`
  before designing a gate around it. A session must end via the engine's own `ATLAS_MAX_MINUTES`
  graceful stop, which writes the final checkpoint as part of the normal path.
- **Prefer `kaggle kernels files <slug>` over `kaggle kernels output <slug>` for verification.** The
  former is metadata-only (instant, no payload) and answers "does the artifact exist server-side at
  all?" — which is the question that would have saved 45 minutes of queueing.

## 7. Tooling inventory (all offline, no GPU required)
| Tool | What it is for |
|---|---|
| `slice_shard.py` | forge a byte-valid slice of a big shard (header copied verbatim, only `token_count` patched) and re-verify it |
| `preflight.py` | gate a kernel dir BEFORE pushing: metadata, dataset slugs that actually exist locally, session keys `ascent.py` will not ignore, shard fingerprint, and the step/epoch arithmetic |
| `curve_report.py` | turn a captured log into claims: learning / how far / generalizing-or-memorizing / stable, with a pre-registered-scale yardstick |
| `ckpt_info.py` | read an `ATLASCKPT1` file without a GPU: completeness, step, shard, moment sanity, digest, and `--compare` to grade CONTINUATION vs RESTART |
| `ckpt_info_selftest.py` | 13 assertions against synthetic checkpoints (good/resumed/zeroed/truncated) — 13/13 |
| `nvrtc_check.py`, `ce_arith_check.py` | compile the kernels and grade the CE arithmetic offline |
| `reinject.py` | splice `t4_ascent/src/main.rs` into `ascent.py`'s `MAIN_RS`, then assert the round-trip is byte-identical |
| `push_logs.py --dir <k>` | push + poll any phase kernel; keys on TRUE completion, per-phase ledger |
| `hb_selftest.py` | 30 assertions against the REAL heartbeat code, exec'd out of `ascent.py` (never a copy) — 30/30 |
| `hb_pull.py [--replay D]` | read the live curve out of the heartbeat dataset: step range, losses, ms/step, pulse health, GPU-h to horizon; ends in a machine-readable `HB_SUMMARY` |
| `siege_ledger.py` | the campaign's memory: chain arithmetic, quota accounting, the War Journal, and a refusal to record a broken chain — 14/14 selftest |
| `siege_selftest.py` | 25 assertions that grade the QUARTERMASTER's log forensics on synthetic engine logs — 25/25 |
| `siege_run.py` | the Phase D driver: quota/shore gating, chunk materialisation, push, poll, forensics, ledger. `--dry-run` rehearses every gate and spends nothing |
| `kaggle_t4_hb_probe/` | the telemetry probe: CPU-only (`enable_gpu: false`, **zero GPU quota**) proof that the CLI, the credential and dataset versioning all work from inside a script kernel |

## 8. Run ledger
| Run | Purpose | Result |
|---|---|---|
| handshake | dual T4, cudarc dynamic loading, NVRTC | `HANDSHAKE_OK` |
| v7 | first parity attempt | 6.242290 vs 8.986644 -> FAIL (the Shadow) |
| v8 | lse + target fix | `GREEN_LIGHT`, parity diff **1.000e-6** |
| v9 | loss-accumulator fix | real curve, -0.090 over 5 steps |
| v10 | GRADIENT PARITY GATE | `GRADCHECK GREEN_LIGHT`, 39/39 probes, worst **0.078%** |
| v11 | endurance (6000 steps, ckpt, val) | gates `GREEN_LIGHT`; **killed at 3600 s by a host-side `subprocess` timeout** -> curve lost, checkpoint destroyed with the session (`logs/_kaggle_log_v11_TIMEOUT.txt`) |
| v12 | Phase B v1: resume gate against the v11 fixture | **`RESUME_NONE`** — the fixture does not exist (Law of Persisted State). Delivered instead: session-as-data proven (`SESSION_FILE`/`SESSION_PARAMS`), streaming log capture proven (16 step + 14 val lines vs v11's zero), checkpoint size confirmed, 35 smoke steps `8.9875 -> 8.8667` @ 832 ms/step, all gates GREEN (`logs/_kaggle_log_v12_RESUME_GATE_NONE.txt`) |
| v13 | Phase C: 3 epochs over the 2M strided slice | **RUNNING** (launched 19:44) |
| v14 | Phase B v2: resume Phase C's checkpoint + moment-integrity control arm | **staged**, auto-pushed by `watch_handoff.py` the moment v13 completes |
| v15 | Phase D: full 127M-token campaign | gated on v13/v14 |
| v16 | Phase D siege tooling: heartbeat + probe + campaign ledger + driver | built offline; **30/30 + 14/14 + 25/25** assertions green; `siege_run.py next --dry-run` passes every gate and PREFLIGHT against the real 508 MB shard with **zero quota spent** |

## 9. Standing numbers (regression baselines)
`cpu_reference_loss 8.986644` | `gpu_loss 8.986643` (diff 1e-6) | `~837-856 ms/step` |
`~519x Haswell` | `1213 MB` VRAM after training | `58,536,448` params | shard `97,622` tokens |
`SEQ=256`, `p=255` rows/step | beta2=0.98, eps=1e-8, clip=1.0.

**2M slice (`amadiisdore/atlas-t4-slice-2m-v1`):** 2,000,128 tokens | 8,000,576 bytes |
fingerprint `fe79f45ee334796d` (same BPE as the smoke shard) | 7,813 segments | 7,805 train
segments at `ATLAS_VAL_SEGS=8` | held-out 2,048 tokens = 2,040 predictions | 1 epoch = 7,805
steps ~1.82 h | 3 epochs = 23,415 steps ~5.47 h.
**Full corpus (`data/corpus/wikitext103.shard.bin`):** 127,162,547 tokens | 508,650,252 bytes |
1 epoch = 496,728 steps ~116 h at 840 ms/step (496,713 with `ATLAS_VAL_SEGS=16`). 2M slice stride:
16,275 tokens.

**Checkpoint (ATLASCKPT1) — confirmed against a real artifact, v12:** 111 tensors; engine-reported
payload `702,437,376` bytes (= 3 x 58,536,448 x 4); file on disk `702,438,312` bytes
(= 40 header + 888 per-tensor length fields + 8 FNV trailer).
**Smoke shard at `ATLAS_VAL_SEGS=1`:** `segments_per_epoch 381`, held-out 86 tokens.
**LR EXPOSURE** (mean logged lr x steps) is the metric that separates "not learning" from "not yet
given enough learning rate": v12 spent `~9.6e-04` and moved 8.9875 -> 8.8667 — a schedule prefix,
not a result. The CPU yardstick spent `~2.5e-01` over 500 steps.

## 10. The chunked campaign (Phase D) — why it is not just "lots of runs"
A 116 GPU-h epoch cannot fit in one T4 session, so it is cut into ~16 sessions. That is
only legitimate if the cut is invisible to the training dynamics. It is, because four
things are GLOBAL rather than session-local (`t4_ascent/src/main.rs:2110-2130`):

| Invariant | Code | Consequence if it were per-session |
|---|---|---|
| step counter | `let gstep = resume_step + i` | step number restarts at 0 every chunk |
| per-epoch shuffle | `epoch = gstep / nseg`; `order[gstep % nseg]` | each chunk replays the same data order |
| LR schedule | `lr_at(gstep, lr0, warmup, total)` | **a fresh cosine per chunk: the LR never anneals** |
| AdamW bias correction | `(gstep + 1)` | `1/(1-beta^t)` wrong at every boundary |

**Law: `ATLAS_TOTAL` is the GLOBAL horizon in every chunk.** It is the one number whose
mis-setting silently converts the campaign into a sequence of warmup restarts that look
like one run on a loss curve. `siege_run.gate_session_contract()` therefore HARD-FAILS a
chunk whose `ATLAS_TOTAL` is not the campaign horizon. Never infer it; gate it.

**The chain is self-proving at every boundary.** The engine already prints, on resume:
`RESUMED … at step N` (the checkpoint's own stored step), `RESUME_PARITY_OK` (a GPU-vs-CPU
loss parity re-run against the RESTORED weights), and `val step N loss X pre_training` (a
held-out reading taken before any update). So each chunk independently attests that it
loaded the right step, that the weights are intact, and that the held-out loss joined the
previous chunk's level. Three signals, none of which require downloading 702 MB.

**Shape of the chain:** two alternating kernel slugs (`atlas-t4-siege-a` / `-b`) with
`kernel_sources = [the previous chunk's slug]`. Two slugs, not sixteen, because
`kernel_sources` resolves to a slug's LATEST version — so alternately pushing N-1's output
to slug A and N's to slug B leaves A's latest equal to the chunk the next chore needs.
The ledger's continuity refusal (`step_to[n] == step_from[n+1]`) is the second lock.

**The binding constraint is the WEEKLY QUOTA, not the session cap.** 8 h chunks add
~25 min of install/build/gates each: 118 GPU-h of training becomes ~123 GPU-h of session
time, and at 28 GPU-h/week that is **~4.4 weeks and ~15 chunks for ONE epoch**. Larger
chunks buy fewer handovers, not calendar time. Any plan that quotes a shorter epoch is
quoting the wrong number.

## 11. Laws learned in the Phase D build
- **v13 — The chunk must run the engine the gates approved.** Every chunk copies a frozen,
  hashed `ascent.py`; master == template == chunk verified by hash. A chunk that ran a
  different binary would make every upstream gate a lie. Never edit the master after
  freezing a campaign without re-freezing and re-hashing.
- **v14 — A dry run must not consume the once-only push token.** `pending.json` is written
  immediately BEFORE the push, never at materialisation, so the whole flow can be rehearsed
  (gates, preflight, chunk construction) at zero cost and zero blocking. Re-pushing an
  unrecorded chore is refused without `--force`, because the failure it prevents is
  spending the same 8 GPU-h twice.
- **v15 — Telemetry must not be able to stop the heart.** Every heartbeat path is
  exception-swallowing and best-effort; a pulse failure is recorded and the run continues
  fully instrumented except for the pulse. Corollary: publish a CUMULATIVE payload (one
  append-only JSONL) so one download always yields the whole curve, and never leave a
  watcher streaming a 702 MB checkpoint that is written non-atomically.
- **v16 — Prove a capability for ~0.05 GPU-h before betting 8 GPU-h on it.** The
  telemetry channel rested on three untested assumptions about CLI-pushed script kernels
  (the CLI, `kaggle_secrets`, dataset versioning). The probe kernel answers all three with
  `enable_gpu: false`, i.e. for zero GPU quota. The same doctrine as GRADCHECK: gate the
  cheap thing first.
- **v17 — A credential must be MOUNTED, not declared.** Measured in two probe runs:
  `kaggle_secrets.UserSecretsClient().get_secret()` raises `ConnectionError` in a
  CLI-pushed **script** kernel (Secrets are attached in the notebook UI, so there is no
  service to talk to); a `"secrets": [...]` field in `kernel-metadata.json` is **accepted
  silently and never honored**; and a UI attachment would not survive the
  `kaggle kernels push` the campaign performs every ~8 h. The only delivery that survives
  a campaign is a **credential file in a private dataset, mounted read-only**. Corollary:
  when the platform has a gateway you cannot pass, walk around it rather than argue.
- **v18 — A kernel's SLUG comes from its TITLE.** Kaggle only *warns* when the metadata
  `id` disagrees, and creates the kernel under the title-derived slug anyway: `id:
  .../atlas-t4-hb-probe` + `title: Atlas T4 Heartbeat Probe` produced
  `.../atlas-t4-heartbeat-probe`, so a poller using the declared id polls a kernel that
  does not exist. **Make the title resolve to the id**, and confirm the slug from the push
  output before trusting any poller.
- **v19 — Decode subprocess output EXPLICITLY as utf-8.** `text=True` alone uses the
  platform default codec; on Windows that is cp1252, and one non-ASCII byte raises
  `UnicodeDecodeError` **inside the reader thread**, so the fetch returns empty or dies.
  This was caught in `klog.py` and fixed in `push_logs.py`, which is on the keystone path —
  a poll loop that can die on a stray byte is a poll loop that can lose a campaign's
  evidence.
- **v20 — Say `ok: null` rather than reporting a fact you cannot yet know.** The probe's
  report originally said `dataset_publish: ok` only AFTER publishing, so the file never
  travelled with the payload it described. Write the evidence *before* the act it attests;
  fill the unknowable field afterwards from the log and the exit code.

## 12. The telemetry channel — PROVEN (probe run 3, 23:50)
`HB_PROBE_VERDICT OK — telemetry channel is live (source=access_token from /kaggle/input)`,
in one CPU kernel for zero GPU quota:
| Step | Result |
|---|---|
| secret route | `NONE (ConnectionError)` — unusable in a script kernel (v17) |
| mounted credential | `access_token from /kaggle/input` — found, accepted |
| CLI upgrade | `pip rc=0: 2.0.2 -> 2.2.4` — a `KGAT_` token needs a modern client |
| **dataset publish** | **`rc=0` → "Dataset version is being created"** |
| round trip closed | the host downloaded the dataset and read back the kernel-written `atlas_metrics.jsonl` verbatim |
The credential lives in private dataset `amadiisdore/atlas-t4-kernel-cred` (`access_token`,
37 B) and is attached to every siege chunk by the driver. Rotating the token = update
`~/.kaggle/access_token`, then `kaggle datasets version -p kaggle_data/atlas-t4-kernel-cred`.

## 13. Operation FIRST WORD — giving the engine a voice (laws v24–v33)

(v21–v23 are recorded in `MIGRATION_STATE.md` — logs are JSON-lines, a log is served
only for a FINISHED kernel, a gate must not depend on a sibling process winning a race;
this file's §11 stops at v20.)

The training engine could MEASURE loss but never SAMPLE, so a 58.5M-parameter Atlas had a
curve and no voice. The bridge is small; the laws it produced are not.

- **v24 — A decode table is only correct if its FINGERPRINT matches the shard's.** The model
  emits ids in one vocabulary; text exists only in the tokenizer whose `tokenizer_fingerprint`
  equals the shard header's. `export_vocab` prints `fe79f45ee334796d`; the shard header prints
  the same; and the decisive check is that the shard's OWN opening prefix decodes to readable
  corpus text — observed: `"Senjō no Valkyria 3 : Unrecorded Chronicles ( Japanese : 戦場の
  ヴァルキュリア3 , lit . Valkyria of the Battlefield 3 ) …"`, multi-byte UTF-8 and the wikitext
  `@-@` hyphen artifact included. Ids that "look like BPE" prove nothing; a tokenizer mismatch
  must surface as MISSING text, never as confidently-wrong text.
- **v25 — Look for the artifact before re-deriving it.** The 8000-vocab tokenizer already sat
  on disk at `data/corpus/wikitext_tok.bin` (it is the `--vocab` the shard was packed with). A
  full BPE retrain over the 563 MB corpus was launched, ran ~75 CPU-minutes, and was KILLED the
  moment the existing artifact's fingerprint matched. A deterministic pipeline's outputs are
  usually still on disk: grep for the artifact before rebuilding it. (Retraining would also
  have been the slowest possible path to a fact already recorded in the header.)
- **v26 — Generation is a CPU capability; never spend GPU quota to speak.** The sampler reuses
  the SAME scalar forward path the GPU loss is parity-proven against (1e-6) and branches BEFORE
  any CUDA init, exactly like `ATLAS_CPU_ONLY`. So the FIRST WORD kernel is `enable_gpu: false`
  and the scarce T4 quota stays on training. Corollary of v16: prove a capability on the
  cheapest hardware that can express it.
- **v27 — A gate must own its artifact, not inherit a sibling's luck.** `GEN_SELFTEST` writes
  its own checkpoint from a fresh init, loads it back, requires a BIT-IDENTICAL round trip
  (measured `max_abs_diff 0e0`, 111 tensors, 58,536,448 params), then corrupts the trailer and
  the payload and requires BOTH to be refused. A loader that accepts a truncated file does not
  merely fail — it converts corruption into confident nonsense. (Reinforces v13/v16: the gate
  provisions what it grades.)
- **v28 — A capability that cannot be honest about provenance must say so in its own output.**
  With no trained checkpoint mounted, the engine prints `WARN GENERATE_NO_CKPT … PLUMBING ONLY`
  and the harness verdict becomes `FIRSTWORD_PLUMBING_ONLY`. Fresh-init noise must never be
  presented as speech; the log has to carry the doubt, not the operator's hope.
- **v29 — The instrument can truncate the evidence it was built to preserve.** The engine prints
  the utterance with Display formatting (`FIRST_WORD: {text}`), which emits the generated text
  VERBATIM — including raw newlines — while `GENERATE prompt_text {:?}` uses Debug and escapes
  them. A line-at-a-time reader therefore captured a two-line utterance as ONE line, silently
  losing `" According to Ar\" ( 2008 ) , released … By TrIn"` and changing the text's sha256 from
  `d00623fa…` to `8a29ae…`. A reader of a variable-length field must consume until the next known
  marker. (Reinforces §4: when a number disagrees with a proven-correct upstream, suspect the
  instrument first.)
- **v32 — An instrument that cannot wobble certifies anything.** The within-sample noise
  band (split ONE utterance in half, measure both halves, take |a−b|) is the cheapest available
  answer to "is this delta real?" — and building it exposed a lie: reconstructing the halves from
  `[A-Za-z']+` word tokens DROPPED punctuation, digits and the `@-@` marker, so every register
  metric reported a wobble of exactly **0** and the significance test would have called ANY change
  significant. Split the RAW text. (Third instance of §4 in one session: the instrument, not the
  model, was the liar.)
- **v33 — A delta smaller than the within-sample wobble is NOT a finding.** Measured on the first
  C→D comparison: `in_lexicon_rate` wobbled **0.1124** within a single 96-token utterance while the
  checkpoint-to-checkpoint delta was **0.0475** — the apparent regression lives entirely INSIDE the
  noise. Corollary: print a wobble column beside every delta, or the table invites a story the data
  cannot support. (The operator's own word for this quantity — "OOV volatility" — is exactly it.)

  with an unparseable body (`Expecting value: line 1 column 1 (char 0)`) **while the version had
  in fact been created and was RUNNING**. Trusting the exit code made the watcher treat a
  *successful* push as a failure and re-push on every retry — burning quota and spamming versions.
  The only acceptable evidence is the server's own state: after a non-zero push, poll the status
  and accept the act if a version is QUEUED/RUNNING. Corollary of v20 (write evidence *before* the
  act) read from the other side: **verify the act AFTER, against an independent witness.**
  A companion lesson landed in the same hour: the first version of that verification graded itself
  against a stub keyed on `args[0] == "push"` when the real call is `["kernels","push","-p",DIR]`,
  so the stub never fired and the positive test passed for the WRONG reason (v23 again — a
  fixture's shape must come from a live control). The negative test is what exposed it.

  fewer OOV words" is satisfied *perfectly* by collapsing into one repeated common word:
  `"the the the the the"` is 100% in-lexicon with a 0% OOV rate, and the naive two-condition test
  duly called that fixture `VOICE_EXPANDING`. EXPANSION therefore also requires that the voice did
  NOT become less varied (`distinct_3` not falling) or more repetitive (`max_repeat_run` not
  rising); otherwise the verdict is `VOICE_DEGENERATING`. Generalised: any metric that a failure
  mode can improve must carry that failure mode as an explicit veto.

**Verified local evidence (no GPU, no Kaggle):**
| Check | Result |
|---|---|
| tokenizer artifact → table | `vocab 8000 merges 7744 max_id 7999`, fingerprint `fe79f45ee334796d` |
| shard header | `vocab_size 8000 fingerprint fe79f45ee334796d token_count 127,162,547` — MATCH |
| shard prefix decode | readable Wikipedia prose (see v21) — table ↔ shard share ONE vocabulary |
| checkpoint round trip | `max_abs_diff 0e0`, 111 tensors, params 58,536,448 (= 40 + 111·8 + 58,536,448·3·4 + 8 = 702,438,312 B) |
| corruption gate | trailer XOR → refused; payload XOR → refused; `GEN_SELFTEST_PASS` |
| plumbing run | shard 127,162,547 tokens, table 8000/8000, probe top-8 real BPE pieces, `GENERATE_OK` |

**The launch artefact** is `kaggle_t4_firstword/` (`enable_gpu: false`), GENERATED by
`python t4_ascent/build_firstword.py`, which embeds `main.rs` and the decode table VERBATIM and
refuses to write if either blob is not byte-identical — the same injection law as `reinject.py`.
It pairs the 103-full shard with the COMPLETE `atlas-t4-generalize` output mounted via
`kernel_sources`, so the 702 MB checkpoint never crosses the operator's link.
