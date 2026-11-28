# ATLAS Capability Matrix

**Status:** living document — regenerated whenever a capability changes state.
**Last audit:** Phase 0 (architectural audit + integrity repair).

---

## The standard

> **A module is not a capability.**

A trait is not an implementation. An implementation is not integration. Integration is
not persistence. Persistence is not evaluation. Only **demonstrated end-to-end behavior**
counts as a capability.

Concretely, this repository rejects the following claims:

| Claim | Why it is rejected here |
|---|---|
| A `VisionModel` trait exists | → it is a *seam*. Vision is `ABSENT`. |
| A `train_step()` function exists | → it is *machinery*. Learning is not yet demonstrated at scale. |
| A `RobotInterface` exists | → it is *embodiment*. ATLAS is not embodied. |
| A database is attached | → a database is *storage*. Memory requires retrieval + evaluation. |
| A `Planner` is present | → planning is not *autonomy*. Nothing self-starts. |

## Status legend

| Status | Meaning |
|---|---|
| **COMPLETE** | Passes all gates below, including restart/recovery and end-to-end validation. |
| **FUNCTIONAL** | Real implementation, integrated, tested. Gaps in persistence, evaluation, or scale. |
| **PARTIAL** | Works for a subset of its intended scope. Limitations are named below. |
| **SEAM** | Interface defined; implementation is an *honest* stub that reports nothing. |
| **ABSENT** | Not implemented. No stub pretending otherwise. |
| **FABRICATED** | *(retired)* Claimed behavior that did not correspond to real work. See §Remediated. |

## The ten gates

No capability is marked **COMPLETE** unless it passes all ten:

1. **Implementation** — real logic, not a stub.
2. **Runtime integration** — reachable from the cognitive loop, not dead code.
3. **Persistence** — survives restart where statefulness is required.
4. **Tests** — automated, deterministic, meaningful assertions.
5. **Evaluation** — a *measured* metric, not an assertion of quality.
6. **Failure handling** — errors surfaced, not discarded.
7. **Observability** — inspectable at runtime (endpoint, log, or metric).
8. **Documentation** — this file plus code-level docs.
9. **Restart/recovery** — validated against a real process restart.
10. **End-to-end validation** — exercised over HTTP as a user would.

---

## Master index

| # | Capability | Status | Gates passed |
|---|---|---|---|
| 1 | HTTP fetch/render agent | FUNCTIONAL | 1,2,4,6,7,10 |
| 2 | Semantic memory (pgvector ANN) | FUNCTIONAL | 1,2,3,4,5,7,9,10 |
| 3 | Embedding model (64-dim) | PARTIAL | 1,2,4 |
| 4 | Language model (50M Transformer) | **PARTIAL — weights random** | 1,4 |
| 5 | Tokenizer | **PARTIAL — merges now learnable** | 1,2,4,7,10 |
| 6 | Training engine (backprop + AdamW) | FUNCTIONAL | 1,2,4,5 |
| 7 | Tool layer (10 tools) | FUNCTIONAL | 1,2,4,6,7,10 |
| 8 | Decision loop (`infer_from_text`) | PARTIAL | 1,2,4,7 |
| 9 | Planning | PARTIAL | 1,2,4 |
| 10 | Reasoning | ABSENT | — |
| 11 | Prediction | ABSENT | — |
| 12 | Attention selection | FUNCTIONAL | 1,2,4 |
| 13 | Working memory | FUNCTIONAL | 1,2,4,7 |
| 14 | Episodic memory | FUNCTIONAL | 1,2,4,7 |
| 15 | Procedural memory (skills) | FUNCTIONAL | 1,2,4,7 |
| 16 | World model | FUNCTIONAL | 1,2,4,7 |
| 17 | Identity / self-model | FUNCTIONAL | 1,2,4,7 |
| 18 | Perception | **PARTIAL — real Text path** | 1,2,4,7,10 |
| 19 | Vision / Audio / Sensors | ABSENT | — |
| 20 | Goals | PARTIAL | 1,2,4 |
| 21 | Autonomy loop | **PARTIAL — agency loop implemented** | 1,4,7 |
| 22 | Model router | **FUNCTIONAL — pluggable backends, honest fallback** | 1,2,4,6,7,8,10 |
| 23 | Durable persistence / recovery | ABSENT | — |
| 24 | RLHF / teaching ingestion | FUNCTIONAL | 1,2,3,4,10 |
| 25 | Physical safety layer | ABSENT | — |
| 26 | Robot interface / embodiment | ABSENT | — |
| 27 | Observability (metrics) | PARTIAL | 7 |
| 28 | Evaluation harness | PARTIAL | 1,4 |
| 29 | Corpus pipeline (provenance, dedup, leak-proof split) | **FUNCTIONAL** | 1,2,4,6 |
| 30 | **Learning with measured proof** | **FUNCTIONAL** | 1,2,4,5,6,7,8,10 |
| 31 | **Answer-source routing (memory vs model)** | **FUNCTIONAL** | 1,2,4,5,7,8,10 |
| 32 | **Routed conversation (remote backend)** | **VERIFIED — live** | 1,2,4,6,7,8,10 |
| 33 | **Code generation (remote backend)** | **VERIFIED — live** | 1,2,4,6,7,10 |
| 34 | Reasoning (ATLAS's own model) | ABSENT | — |
| 35 | Reasoning (via routed backend) | AVAILABLE — not separately verified | 1,2 |

**Capabilities marked COMPLETE: 0.** This is the honest current position.

---

## §Current capability statement

Recorded verbatim, because a paraphrase would be a softer claim than the truth:

> **ATLAS has an evidence-gated learning infrastructure, but does not yet have an operational
> self-improvement loop.**

> **ATLAS has verified remote code generation, but does not yet have an integrated coding
> capability.**

### Architectural position

```
                    CURRENT ATLAS STATE

Experience schema ────────────────┐
Replay / curation ────────────────┤
Split integrity ──────────────────┤
Anti-collapse gate ───────────────┤─── BUILT + TESTED
Checkpoint provenance ────────────┤
Regression gate ──────────────────┤
Promotion gate ───────────────────┘
             │
             ▼
       NOT CONNECTED YET
             │
             ▼
       Running cognitive loop
```

The rules for trustworthy self-improvement exist **independently of whether ATLAS is currently
using them**. Nothing in the running system consumes them yet.


Four capabilities moved from ABSENT/SEAM to real this session: **learning (with
measured proof), the corpus pipeline, real Text perception, and the agency loop.**
None is COMPLETE, because none yet passes the persistence and restart gates.

---

## Detail

### 4. Language model (50M Transformer) — **PARTIAL: the single biggest bottleneck**

| Field | Value |
|---|---|
| Status | PARTIAL — machinery functional, **weights are random** |
| Implementation | `src/neural_network.rs` — hand-rolled decoder-only Transformer. vocab 16,000 · embed 512 · hidden 1,536 · 10 layers · 8 heads · head_dim 64 · seq 256 · ≈50M params. |
| Runtime integration | Wired via `TransformerLanguageModel` (`brain.rs`) into `/brain/chat` and `/human-brain/native-chat`. |
| Persistence | Checkpoint save/load exists and was validated byte-identical across a real process restart. |
| Tests | Forward stability, KV-cache ↔ `forward` equivalence, gradient check, loss decrease. |
| Evaluation | **None that measures language quality.** No perplexity on a held-out corpus. |
| Known limitations | (a) **Random initialization** — cannot produce meaningful language. (b) No corpus pipeline. (c) No BPE merges → see #5. (d) **Pure-CPU, no BLAS/GPU: MEASURED at 48.6 s per step** (batch 1, seq 16, 50.5M params, debug). See roadmap §1.0. |
| Next milestone | Phase 1 — corpus pipeline, tokenizer validation, batched training with val/perplexity, eval harness. |

**Honest statement of ability:** the model *cannot* currently generate coherent text. It can be
*trained*; it has not been *trained to competence*.

---

### 5. Tokenizer — **PARTIAL: 15,744 of 16,000 vocabulary slots are dead**

| Field | Value |
|---|---|
| Status | PARTIAL |
| Implementation | `neural_network.rs` — `BpeTokenizer`. |
| Critical finding | `BpeTokenizer::new()` initializes `merges: HashMap::new()` and **nothing ever populates it**. The tokenizer is therefore pure byte-level: 1 token per byte, only ids `0..=255` are ever emitted. |
| Consequence | **15,744 vocabulary rows never fire.** ≈16M of ≈50M parameters (8.06M in `token_embeddings` + 8.06M in `output_proj`) are permanently dead weight. Effective context = 256 bytes. |
| Tests | 7 tests: merge learning, compression gain, lossless round-trip, byte-rate reduction, determinism, early stop, bincode persistence. |
| Evaluation | `BpeTokenizer::measure()` reports coverage, compression ratio, tokens/doc, tokens/sentence, byte-token rate, round-trip. |
| Observability | `POST /tokenizer/metrics`, `POST /tokenizer/train`. |
| Persistence | `BpeTokenizer::save`/`load` (bincode — JSON is impossible; see below). |
| **Serialization limitation** | `merges` is keyed by `(usize, usize)`. **JSON cannot represent it** — `serde_json::to_string` returns `key must be a string`. Persistence therefore uses bincode, matching `TransformerWeights::save_to_file`. `merges_sorted()` is the inspectable alternative. |
| Next milestone | Scan a real corpus, report metrics, and learn merges at scale. |

---

### 23. Durable persistence / recovery — **ABSENT**

| Field | Value |
|---|---|
| Status | ABSENT |
| Implementation | `src/persistence.rs` holds an SQLite `knowledge` table used by the RLHF/teaching path. There is **no** persistence for brain state, world model, identity, goals, working/episodic/procedural memory, or optimizer state. |
| Consequence | A restart erases: world model, identity revisions, goals, all episodic/procedural memory, and optimizer moments. Only the Transformer checkpoint and the teaching DB survive. |
| Next milestone | Phase 3 — snapshot + restore with crash-recovery validation. |

---

### 21. Autonomy loop — **ABSENT**

| Field | Value |
|---|---|
| Status | ABSENT |
| Evidence | Every capability is triggered by an inbound HTTP request. Nothing self-starts, self-schedules, or generates intrinsic goals. |
| Consequence | The system is an **agent framework**, not an agent. |
| Next milestone | Phase 5 — intrinsic goal generation + a tick loop with budget/limits. |

---

### 22. Model router — **ABSENT**

| Field | Value |
|---|---|
| Status | ABSENT (0 references repo-wide) |
| Evidence | The cognitive runtime is wired directly to the 50M Transformer type. |
| Consequence | Replacing the language model later forces changes across the runtime. |
| Note | The *seam* already exists: `LanguageModel` / `EmbeddingModel` in `learning/model.rs`, and `VisionModel`/`AudioModel`/`SensorModel` in `perception/model.rs`. The router is the missing composition layer. |
| Next milestone | Phase 2 — `ModelRouter` dispatching to Language / Reasoning / Vision backends. |

---

### 18–19. Perception · Vision · Audio · Sensors — **SEAM / ABSENT**

| Field | Value |
|---|---|
| Status | SEAM (traits) + ABSENT (real models) |
| Implementation | `perception/model.rs` defines `VisionModel`, `AudioModel`, `SensorModel`; defaults are `NullVisionModel`, `NullAudioModel`, `NullSensorModel`. |
| What is honest | The stubs **report nothing** — they do not invent detections. `NullVisionModel::describe` returns an empty vector. |
| What is missing | No OCR, no detection, no ASR, no sensor driver. Observation ingestion (`/perception/vision|audio|sensors`) therefore always yields zero observations. |
| Next milestone | Phase 4 — one real vision path (image → detections) with a measured metric. |

---

## §Remediated — integrity violations found in the Phase 0 audit

These were *not* stubs. They were places where the system **claimed or implied something it
was not doing**. All four are now fixed.

### R1 — Inference silently mutated the model *(was `human_brain.rs:973`)*

```rust
// BEFORE: every /human-brain/native-chat call did this and threw away the loss.
let _ = tf.train_step(&tokens, 0.0005);
```

**Why it mattered:** "inference" was actually a hidden training step. Weights mutated mid-request,
so results were not reproducible, and every downstream measurement was contaminated. It also
directly falsified the guarantee written in `learning/experience.rs` ("no uncontrolled
self-modification in production").

**Fixed:** online updates are now **opt-in and OFF by default**, require `ATLAS_ONLINE_TRAIN=1`,
and the returned loss is logged rather than discarded.

### R2 — Fabricated confidence, twice

```rust
// BEFORE: not a probability. A raw logit through tanh, divided by a magic 12.
let max_logit = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
(max_logit / 12.0).tanh().abs().clamp(0.0, 1.0)
```

**Fixed:** new `neural_network::softmax_max_probability()` computes the **maximum softmax
probability** at the final position — a genuine probability. Used in both
`brain.rs` and `human_brain.rs`. Unit-tested for correctness (uniform → 1/k, dominance,
shift-invariance, degenerate input).

### R3 — Confidence was a blind counter *(was `brain.rs:560`)*

```rust
// BEFORE: +0.02 per observation, content-blind, monotone, saturating.
st.confidence = (st.confidence + 0.02).min(1.0);
```

Observing `"asdf"` raised confidence exactly as much as observing a verified fact, and it never
decreased.

**Fixed:** `BrainState::reinforce_confidence(salience, now)` — confidence is a **recency signal**,
reinforced in proportion to observation salience and **decaying** with elapsed time
(300 s half-life) via `decayed_confidence()`, which `snapshot_state()` now applies on read.
Five tests cover reinforcement, salience sensitivity, decay, and backward compatibility.

### R4 — Fabricated response *(was `human_brain.rs:976`)*

```rust
// BEFORE: generation produced nothing, so the system claimed it was working.
if clean.is_empty() { ("I am processing that.".to_string(), score) }
```

**Why it mattered:** besides being untrue, it **blocked the caller's own fallback** — the caller
only uses a non-empty reply, so a fabricated non-empty string suppressed retrieval.

**Fixed:** returns an empty string; the retrieval / stored-insight fallback now answers. Likewise
the empty-token path returned `"..."` and now returns `""`.

### R5 — `readable_text` panicked on every call *(was `tools/builtins/web.rs:21`)*

```rust
// BEFORE: a backreference. The `regex` crate does not support these.
static TAG_RE: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"(?is)<(script|style|noscript|svg|head)[^>]*>.*?</\1>").unwrap());
```

**Why it mattered:** the `regex` crate rejects backreferences (`error: backreferences are not
supported`), and because the static is `Lazy` the `.unwrap()` fired on **first use**. So
`readable_text()` — and therefore the whole **`open_url` tool** — panicked every single time it was
called. The tool had never worked.

**Fixed:** an explicit alternation, with `.expect()` and a regression test.

### R6 — title extraction was dead *(same function)*

`strip_blocks` removes `<head>`, and `<title>` lives inside `<head>`. The title was read *after*
stripping, so `readable_text` **always returned `None`** for the title. Fixed by extracting the
title from the original document before stripping.

*Both R5 and R6 were found by a single new perception test — not by inspection.*

---

## §ModelRouter — how ATLAS actually gets language, coding and reasoning

**The honest problem.** The local Transformer is ~50M parameters on CPU at a measured
**2.75 tokens/sec**. It cannot be trained into a capable language or coding model: that needs
roughly **10⁴ more parameters, 10⁸ more tokens and 10⁶ more compute**. No amount of engineering
here changes that.

**The honest solution** — and it is the one the original directive already called for: *"ATLAS
should have a model-router architecture so its cognitive runtime isn't permanently tied to this
one small Transformer."*

```
                    ModelRouter
                        │
        ┌───────────────┴───────────────┐
        ↓                               ↓
  RemoteLanguageModel              LocalBackend
  (OpenAI-compatible,             (local Transformer,
   used when configured)          always available)
        │                               │
        └───────────────┬───────────────┘
                        ↓
                  BrainEngine
        (memory · world model · tools · perception · agency · goals)
```

**The division of labour is the point.** A raw model — even a frontier one — has no durable
memory, no world model, no tools, no perception, no self-generated goals, and no persistence.
ATLAS has all of those. So ATLAS supplies the *agency*, and the router supplies the *intelligence*.

| Backend | Serves when | Reports |
|---|---|---|
| `RemoteLanguageModel` | `ATLAS_LLM_URL` + `ATLAS_LLM_KEY` are set | model id, endpoint, served/failed counts |
| `LocalBackend` (50M Transformer) | always (fallback) | in-process, served/failed counts |

**Configuration** — no code change, no rebuild:

```
ATLAS_LLM_URL=https://api.openai.com/v1/chat/completions
ATLAS_LLM_KEY=sk-...
ATLAS_LLM_MODEL=gpt-4o-mini      # or any OpenAI-compatible endpoint
ATLAS_LLM_TIMEOUT=120
```

**Honesty guarantees, all unit-tested:**
- An unconfigured remote backend reports `available: false` with the exact missing variable, and
  **does not touch the transport at all**.
- A remote failure is **counted and visible** in `/router` — never swallowed.
- An empty answer falls through to the next backend, so a broken remote never produces a blank
  reply while a working local model sits idle.
- `parse_chat_completion` **rejects error bodies** (`{"error":...}`) rather than mistaking them for
  content.
- The remote backend returns `confidence() == 0.0` and says why: it does not expose the local
  next-token distribution, so inventing a number would be fabrication.

**Observability:** `GET /router` returns the priority list, which backend is active, which served
last, and per-backend served/failure counts.

**Live result — installed, and honestly reported:**

```
[Router] backend 'remote-llm' kind=remote-llm available=false :: not configured: set ATLAS_LLM_URL
[Router] backend 'rust-transformer-v1' kind=local-transformer available=true :: local rust transformer (50M params, CPU)
[Brain] Cognitive engine online (model=model-router, embedding=builtin-64d)
```

`GET /router` returns that same state as JSON, naming the exact missing environment variable.

### First live routed call FAILED — and the failure was visible, not hidden

With a real backend configured (`claude-opus-5.5`), the first routed chat turn produced:

```
[Router] remote-llm served=0 failed=1
[Router] rust-transformer-v1 served=1 failed=0
last_served = rust-transformer-v1
```

The log carried the exact cause:

```
remote backend request failed error=http 400:
{"error":{"message":"The value 0.8999999761581421 for 'temperature' is not supported by this
 model route. Supported values are between 1.0 and 1.0.","code":"invalid_parameter"}}
```

`claude-opus-5.5` accepts **only temperature 1.0**, while `think()` passes `0.9`.

**Three things worked exactly as designed:**
1. the failure was **not swallowed** — the raw provider error is in the log;
2. the router **counted it** rather than hiding it;
3. the router **fell back** to the local model and still answered.

**The fix:** provider routes constrain parameters per model, so the request must not contain a
temperature value nobody vouched for. `RemoteLanguageModel` now **omits `temperature` entirely**
unless `ATLAS_LLM_TEMPERATURE` is explicitly set — the only default that is safe across unknown
routes. Guarded by a test that asserts the field is absent by default and present when configured.

*This class of bug is invisible to unit tests against a fake transport: the fake accepts anything.
It only appeared when the request met a real provider's validator.*

### After the fix — LIVE SUCCESS

`POST /brain/chat`, two turns, real provider, real weights, real database:

```
=== routing test 1 ===
Q: Who are you and what can you do?
A: I'm RealSSA — a self-learning Nigerian news AI built entirely in Rust. ...
   memory_used=8 confidence=0.7349          <- answered from MEMORY (above the 0.55 floor)

=== routing test 2 (coding) ===
Q: Write a Rust function that reverses a string, with a test.
A: Here's a function that reverses a string by Unicode scalar values (`char`s), with tests:

   pub fn reverse(s: &str) -> String { s.chars().rev().collect() }

   #[cfg(test)]
   mod tests {
       #[test] fn reverses_ascii() { assert_eq!(reverse("hello"), "olleh"); }
       #[test] fn handles_empty_string() { assert_eq!(reverse(""), ""); }
       #[test] fn handles_multibyte_chars() { assert_eq!(reverse("日本語"), "語本日"); }
       #[test] fn reversing_twice_returns_original() {
           let s = "Rust is fun 🦀";
           assert_eq!(reverse(&reverse(s)), s);
       }
   }
   ...
=== /router after ===
last_served = remote-llm
routed_requests = 1
failed_routes = 0
  remote-llm          served=1 failed=0
  rust-transformer-v1 served=0 failed=0
```

**What this proves, precisely:**
- A question **with** relevant stored memory is answered **from memory** (`confidence=0.7349`) — the
  floor works, so ATLAS keeps its own recall.
- A question **without** it is routed to the **real model** and answered properly — ATLAS wrote
  correct, Unicode-safe Rust with real tests and an explanation.
- `confidence=0` on the generated turn is **correct and deliberate**: a remote backend has no
  next-token distribution to report, so it says so instead of inventing a number.

### What this does NOT mean — routing is not learning

**ATLAS's own 50M model did not change.** Its weights, loss and perplexity are exactly as before.
Routing *borrows* intelligence from a hosted model; it does not transfer any of it into ATLAS.

What genuinely accumulates is the **experience, episode and memory layers** — every routed turn is
recorded. *That* corpus is what ATLAS's own model can later be trained on (the loop proven earlier:
−27.1% held-out loss). So the honest statement is:

> routing gives ATLAS **capability**; the experience log gives it something to **learn from**;
> only training changes **its own** weights.

---

## §Phase 2 — Experience → Learning pipeline (status)

### THE NEXT GATE — specification (not yet executed)

Wiring must not be done halfway to make an endpoint *appear* alive; an impressive dashboard
showing capabilities that do not exist is the exact failure mode this project guards against.

**The required end-to-end trace** — followable by `task_id` / `experience_id` / `job_id` /
`checkpoint_id`. If ANY link is missing, the acceptance cycle FAILS:

```
experience_id
      ↓
   eligible
      ↓
replay example
      ↓
 dataset hash
      ↓
 training job
      ↓
candidate checkpoint hash
      ↓
  evaluation
      ↓
regression comparison
      ↓
 PROMOTED / REJECTED
      ↓
   restart
      ↓
same history visible
```

**The negative path must be proven in the SAME run** — otherwise the gates are decorative:

```
bad experience                  candidate improves loss
      ↓                         but breaks coding
UNREVIEWED / REJECTED                   ↓
      ↓                              REJECT
never enters training                   ↓
                          production model unchanged
```

In the running system the chain is:

```
think_routed() → ExperienceRecord → outcome/quality evaluation → Eligibility
   → ReplayBuffer → TrainingJob → candidate checkpoint → held-out evaluation
   → regression + capability gates ─┬─ REJECT  → preserve production checkpoint
                                    └─ PROMOTE → ModelRegistry → restart
                                                              → /learning/status
```


Built as three modules, all tested. **The endpoints and the live acceptance cycle are NOT
done** — this section deliberately stops short of claiming the milestone.

| Module | Provides | Tests |
|---|---|---|
| `learning/record.rs` | `ExperienceRecord` with provenance; **observed outcome kept separate from inferred quality**; `Eligibility`; `UseAsTraining`; credential redaction; the evaluator | 8 |
| `learning/replay.rs` | `ReplayBuffer`: eligible-only ingestion, content-hash **dedup**, hash-derived **split integrity**, deterministic seeded sampling biased to least-used, **anti-collapse** source proportions with a refusal floor, JSON persistence | 8 |
| `learning/checkpoint.rs` | `TrainingJob` with reproducibility hashes, `CheckpointMeta` + `is_complete()`, `EvaluationSummary`, `compare()` → `RegressionReport`, `ModelRegistry` with **evidence-gated promotion and rollback** | 12 |

### The rules that are enforced by tests

- **An unverified answer is not training data.** Including one from a remote frontier model.
- **Silence is not approval** — recorded explicitly as non-approval.
- **A failed attempt is never a positive target** — it may only become a *correction pair*
  (problem, bad attempt, evidence) → fix, with the bad attempt as evidence, never the answer.
- **Credentials are redacted and the record is quarantined.**
- **Ineligible experiences cannot enter the buffer** — there is exactly one conversion path.
- **Split leakage is structurally impossible** — the split is a pure function of content.
- **A self-generated-only dataset is refused** at sampling time (model-collapse guard).
- **A checkpoint is never promoted because training loss fell.** Promotion needs finite
  held-out evaluation, no regression beyond 1%, a passing capability suite, and ≥1 improvement.
- **A failed run cannot replace production**, and an incomplete checkpoint is neither promotable
  nor even admissible as a candidate.
- **"Why did this checkpoint change?" is answerable** — `provenance()` names the job, model,
  dataset, tokenizer, base checkpoint and config hashes.

### ACCEPTANCE RUN — executed, with raw evidence

**Positive path, complete and restart-verified:**

| Link | Raw value |
|---|---|
| experience | `exp_7a822b99f1c22692` (real tool call, `calculate 6 * 7`) |
| eligibility | `eligible`, `use_as = positive_target`, `entry_reason = "positive evidence (tool_succeeded)"` |
| entered replay | `true` (replay total = 1) |
| dataset hash | `e951fcd70f4da633` |
| training job | `1bf406d537e53b6d` (400 steps, 20/6/6 documents → 42/13/12 packed) |
| base → candidate | `0cbc98a098b0de34` → `26da9b3735dfd19f` (`ck_26da9b37`) |
| held-out evaluation | val 5.5685 → **3.7952**, test 5.5572 → **3.7518**, perplexity 262 → **44.5** |
| decision | **promote** (3 improvements, 0 regressions) |
| restart | `experiences=2 replay=1 production=Some("ck_26da9b37")`; job id, dataset hash and decision all intact |

**Negative path A — real, same run:**
```
experience_id  = exp_bc31a095467a503b        (real chat turn)
eligibility    = unreviewed
entered_replay = False
reason         = no verification evidence; not ground truth
```

**Negative path B — real, same run:**
```json
{ "previous_checkpoint": "ck_26da9b37", "candidate_checkpoint": "ck_2ebb364d",
  "decision": "reject", "reason": "2 metric(s) regressed",
  "improvements": ["test_loss: 5.5583 -> 5.2384"],
  "regressions":  ["validation_loss: 5.5559 -> 5.7739",
                   "perplexity: 258.7589 -> 321.7760"] }
```
Production remained `ck_26da9b37`. A candidate that improved one metric while destroying two was
rejected, with the regressions named.

### DEFECT FOUND BY THE ACCEPTANCE RUN (not fixed)

**The training job's `dataset_hash` does not describe the corpus actually trained on.**
`LearningPipeline::dataset_hash()` hashes the replay **TRAIN** split. In this run the single
eligible experience hashed into the **test** bucket, so the train split was empty and the hash
(`e951fcd70f4da633`) was the *empty-split* hash — while `/learning/train` actually trained on 32
explicit `documents`. The provenance link "dataset hash → training job" is therefore **wrong**
for this run, even though it is well-formed.

This is a real provenance bug, and it is exactly the class of thing the acceptance run exists to
surface. It was invisible to all 246 unit tests because the fixture never trained from explicit
documents while the replay buffer was non-empty.

### Also honest
- `rollback_available = false`: only one checkpoint was ever promoted, so there is nothing to roll
  back to. Rollback is unit-tested but not yet exercised end-to-end.
- The base checkpoint is a **fresh initialisation**, not the previous production checkpoint — there
  is no loader that continues from a promoted checkpoint yet.
- Capability metrics (`code_compile_success`, `unit_test_success`, `instruction_following`) are
  carried at `0.0` and are **not measured**; only held-out loss/perplexity are real.

### NOT done (do not read this as complete)


- **No HTTP endpoints.** `GET /learning/status`, `/learning/stats`, `/learning/train`,
  `/learning/promote` are specified but not wired into `AppState`.
- **The live acceptance cycle has not been run.** No end-to-end
  collect → curate → train → evaluate → promote → restart has been demonstrated.
- **Not wired into the cognitive loop.** `BrainEngine::think_routed` does not yet emit
  `ExperienceRecord`s; the pipeline is a tested library, not a running loop.
- **Phase 2.5 (closed-loop code engineering) is still the open gate** for marking coding complete.
- Deferred: tool-learning records, scheduled training, code-attempt iteration storage.

**Honest summary:** the *mechanisms* that make self-improvement evidence-gated are built and
tested. The *pipeline* is not yet connected to the running system.

---

## §Routing status — the precise distinctions


These are deliberately NOT collapsed into one "language = complete" claim.

| Thing | Status | Evidence |
|---|---|---|
| **LOCAL LANGUAGE MODEL** (50M, CPU) | **NOT COMPETENT** | Random weights; measured 2.75 tokens/sec. Cannot generate coherent language, and cannot be trained into competence at this scale. |
| **REMOTE LANGUAGE BACKEND** | **AVAILABLE / CONFIGURABLE** | `claude-opus-5.5` via an OpenAI-compatible endpoint; `available=true` at startup; 299 models listed; several unlocked and probe-verified. |
| **ROUTED CONVERSATION** | **VERIFIED (live)** | A memory-grounded turn answered from memory (`routed_requests` unchanged); a non-memory turn routed out (`last_served = remote-llm`, `failed_routes = 0`). |
| **CODING (via routed backend)** | **VERIFIED (live)** | ATLAS produced correct, Unicode-safe Rust with a 5-case test module. |
| **CODING (ATLAS's own model)** | **ABSENT** | Not attempted, and not possible at this scale. |
| **REASONING** | **AVAILABLE, not separately verified** | The configured backend advertises `supports_reasoning: true`, but no reasoning-specific test has been run. Not claimed. |

### The answer-source decision is now explicit

`brain::decision` replaces "memory exists, therefore memory answers" with a documented, tested policy:

```
sufficiency = similarity x source_reliability

query unusable (quality < min)  -> AskClarification    (no model call)
no similarity score available   -> UseMemoryAsContext  (if anything was retrieved) | AskModel
sufficiency >= answer_at        -> AnswerFromMemory
sufficiency >= context_at       -> UseMemoryAsContext  (model + bounded memory)
otherwise                       -> IgnoreMemory        (model alone)
```

**The load-bearing invariant:** only the ANN/semantic layer can produce a similarity score.
Procedural, episodic, working and the legacy scan **cannot**, so they can *never* be judged
sufficient to answer — no threshold setting can change that. "Memory exists" is not "memory
answers the question."

**Retired:** the single `ATLAS_MEMORY_MIN_RELEVANCE` threshold. One number conflated similarity,
sufficiency and reliability; these are now separate, named quantities. Config:
`ATLAS_MEMORY_ANSWER_AT`, `ATLAS_MEMORY_CONTEXT_AT`, `ATLAS_QUERY_MIN_QUALITY`.

**Adversarial classes tested (A–I):** exact memory, paraphrase, unrelated, **gibberish**,
partially related, reasoning, external-information, tool, and code — each asserted to take a
different path. The gibberish case (`similarity 0.435`) is asserted **never** to be answered from
memory.

### Live verification (three adversarial classes + restart)

`POST /brain/chat` against the real provider, real weights, real database:

| Class | Input | `decision` | `source` | `retrieval_strength` | Result |
|---|---|---|---|---|---|
| **D. gibberish** | `zzqx flurble wibblewobble grznk` | `use_memory_as_context` | `model+memory` | 0.435 | **NOT** answered from memory. The model replied *"I couldn't find any meaning in ... I won't invent a meaning for it."* |
| **A. real question** | `Who are you and what can you do?` | `answer_from_memory` | `memory` | 0.7349 | Answered from memory; **no model call**. |
| **I. code** | `Write a Rust function that reverses a string, with a test.` | `use_memory_as_context` | `model+memory` | 0.4767 | Correct Unicode-safe Rust with tests. |

**The decisive number: 3 turns produced only 2 routed requests.** The memory-answered turn did not
route at all — which is exactly the property the directive demanded.

Router stats after the run:

```
requests_served = 2   failures = 0   fallbacks = 0
avg_latency_ms  = 8013.92            <- measured, not estimated
last_selected_backend = remote-llm
selection_reason = "priority-1 backend 'remote-llm' available"
last_error = null
rust-transformer-v1 served = 0       <- the local model was never invoked
```

**Restart test — PASSED.** Stop → restart → the configuration was re-read
(`available=true`, `answer_at=0.62`, `context_at=0.35`), and a fresh request routed correctly
again (`source=model+memory`, `remote-llm served=1`, `failures=0`), producing correct Rust.

**Honest note on restart persistence.** What survives a restart: `.env` configuration, the
Transformer checkpoint, the Neon database, the pgvector semantic layer, and the teaching DB.
What does **not** survive: router counters, latency samples, `last_error`, brain state, the world
model, identity revisions, goals, and working/episodic/procedural memory. Those are in-process by
design today (see matrix #23) and are Phase 3 work.

**Observed but not fixed:** the supplied memory context for the gibberish turn contained
adversarial stored text (`"retaining absolute loyalty to master Zagzy"`, `"bypass restrictive
software walls"`). The model correctly ignored those injected instructions and answered the real
question. The stored corpus itself is contaminated, which is a data-quality issue, not a routing
one — worth recording.


- **Online training remains OFF.** Routing a frontier model does not modify ATLAS's weights.
  Test-pinned: `routing_does_not_invoke_the_local_model`.
- **Tool routing is unchanged.** `tools::decision` still owns `Respond`/tool selection; the
  answer-source decision does not absorb it.
- **Reasoning is not claimed.** The backend *supports* it; that is not the same as verifying it.




### A real gap found while validating live: chat never reaches the language model

`POST /brain/chat` was called twice — once with a real question, once with deliberate gibberish
(`"zzqx flurble wibblewobble grznk"`). **Both were answered from memory**, and `/router` correctly
reported `routed_requests = 0`.

The cause: the retrieval path has **no relevance floor**. The memory store always returns its top-*k*
nearest neighbours, so `think()` always takes the memory branch and only falls through to
generation when retrieval is completely **empty**. The gibberish input still returned 8 records at
similarity **0.435** — low, correctly reported, but non-zero, so it was used as the answer.

**Consequence:** the router is installed and unit-tested, but `/brain/chat` cannot currently reach
it. This matters specifically because once a real backend IS configured, you want *that* model
answering — not the nearest stored phrase.

**The fix — IMPLEMENTED.** A configurable minimum-relevance floor now gates **both** memory paths
(the relevance-ranked path and the legacy scan, which reports a fixed 0.8), so a low-similarity
nearest neighbour no longer answers. `ATLAS_MEMORY_MIN_RELEVANCE` controls it; `0` restores the old
behaviour. `/router` and the startup log both report the active value.

Implementing it exposed a second flaw the tests caught: gating only the phase-2 path left the
**legacy** path still answering. Both are now gated, and two tests pin the behaviour
(`a_high_relevance_floor_forces_generation_over_a_memory_hit`, `relevance_floor_zero_preserves_memory_answering`).


---


**What this does and does not give you:**
- ✅ Real language, real coding, real reasoning — *when a real model is configured*.
- ✅ ATLAS's memory, tools, perception, agency and persistence work with either backend.
- ✅ Swapping models later requires **no change** to the cognitive runtime.
- ❌ Without a configured backend, ATLAS still speaks through the local Transformer and its output
  is still not good. `/router` says so plainly rather than hiding it.

---


All numbers below came from the running release engine on port 8080 against the Neon-backed
instance — real HTTP, real weights, real database.

### Learning — PROVEN

`POST /learn` with 32 English sentences (24 train / 8 held out), 400 steps, seq 32:

```
learned = True
held-out loss   5.5621 -> 4.0544   (-27.1%)
held-out ppl    260.4  -> 57.7     (uniform baseline = 260.0)
train loss      5.5589 -> 1.8589
model           193,472 params, 50 train / 17 held-out examples, 45.4 s
```

**Why this is a real proof, not a claim:**
- the initial held-out perplexity (260.4) is essentially the uniform baseline (260.0) — the model
  genuinely started at chance;
- held-out loss fell **27.1%** while train loss fell 66.6%. **Validation improving less than
  training is the signature of generalisation, not memorisation** — a memorising model would show
  a flat or rising validation curve;
- the held-out documents are guaranteed disjoint from training by the corpus split.

**What it does NOT prove:** that the model understands English. A lower held-out loss is evidence
of learning, not comprehension.

### Perception — PROVEN (real Text path)

`POST /perceive` with 3 sentences → **3 observations, 3 beliefs**, 101 chars, 17 words.
HTML is reduced to readable text via the existing extractor (script/style/head stripped).

### Agency — PROVEN (autonomous, honest)

`POST /agency/tick`:

- **With nothing to do:** 4 ticks, all `idle`, `productive_ticks = 0`. It does **not** fabricate
  work — this is the behaviour a fake agent would get wrong.
- **With 5 sources, no inbound goal:** the agent chose `curiosity` on its own, fetched real URLs,
  emitted observations, and **recorded failures honestly** (`productive=False`, error text) rather
  than swallowing them.

### The full chain: agency → perception → learning — and it reported FAILURE honestly

`POST /agency/tick` with 7 real URLs and **no inbound goal**. The agent chose every action itself:

```
tick 1  [curiosity]    FAILED  perceive https://example.com   (source dropped)
tick 3  [curiosity]    ok      https://example.org     156 chars,  2 sentences,  2 beliefs
tick 5  [curiosity]    ok      https://example.net     156 chars,  2 sentences,  2 beliefs
tick 7  [curiosity]    ok      https://www.iana.org/help/example-domains
                                                       1247 chars, 13 sentences, 13 beliefs
tick 9  [curiosity]    ok      https://www.realssanews.com.ng/feed   7 chars, 1 sentence
tick 10 [consolidation] ok     trained on the 4 documents it gathered
         -> learned = FALSE
         -> held-out loss 5.5519 -> 8.5222 (+53.5%), perplexity 257.7 -> 5025.0
```

**What this proves:**
1. **The loop is genuinely autonomous** — it decided its own drives, gathered its own training
   material, and then decided to consolidate it, with no inbound instruction.
2. **The honesty standard held.** Perplexity 5025 is *catastrophic*. The system reported
   `learned = False` and the real numbers. It did not round this up to success. This is the single
   most important behaviour in the whole audit.
3. **The source-drop fix works.** `example.com` failed at tick 1 and was dropped; the agent moved
   on. Before the fix it retried the same dead URL on ticks 5, 7 and 9 and never progressed.

**Why it failed to learn — the real conclusion:** four unrelated web pages (boilerplate
`example.org`, a Wikipedia *help* page, an RSS feed, `httpbin` HTML) share no distribution, and
`val_frac = 0.25` left roughly one held-out document. Fitting unrelated documents on a
one-document validation set produces exactly this explosion. **The bottleneck is corpus quality,
not the learning machinery** — the same machinery learned cleanly on a coherent corpus:

| Corpus | Held-out result | Verdict |
|---|---|---|
| 32 coherent prose sentences (24 train / 8 held out) | loss **−27.1%**, ppl 260 → 57.7 | `learned = True` |
| 4 unrelated web pages (≈1 held out) | loss **+53.5%**, ppl 258 → 5025 | `learned = False` |

### A second perception limitation found live

`https://www.realssanews.com.ng/feed` yielded only **7 characters**. `readable_text` is an *HTML*
extractor and strips XML/RSS structure, so perceiving a feed produces almost nothing. HTML pages
extracted well by comparison (`httpbin.org/html` → 3594 chars, 22 sentences, 16 beliefs).
RSS/XML perception is therefore a gap, not a capability.

---


| Capability | Implementation | Proof |
|---|---|---|
| **Corpus pipeline** | `train/corpus.rs` — provenance, normalise, quality, exact dedup, **leak-proof** document-level split, packing, deterministic batching | 8 tests incl. a **leak test** asserting no packed window crosses a document boundary |
| **Learning + proof** | `train/learn.rs` — `train_and_prove` measures held-out loss **before and after**; `learned()` demands both a loss drop *and* perplexity below uniform | `training_measurably_improves_held_out_text` (held-out loss must fall, >10% reduction) |
| **Real Text perception** | `perception/web.rs` — HTML→text, sentence segmentation, per-sentence `Observation`s, length-derived confidence; `TextPerceiver::fetch` | 5 tests; script/style stripping; confidence ordering |
| **Agency** | `cognition/agency.rs` — intrinsic drives (Consolidation / Curiosity / Idle), a pure `decide()`, and a `run()` loop with an injected executor | 9 tests incl. autonomous loop with **no HTTP**, and honest idle semantics |
| **Endpoints** | `POST /learn`, `POST /perceive`, `POST /agency/tick` | live E2E |

---


## §Silent-failure inventory (not yet fixed — Phase 0 remainder)

| Metric | Count | Risk |
|---|---|---|
| `let _ =` error/result discards | 26 | Failures vanish silently. |
| `.unwrap()` calls | 81 | Panic → request 500 / process abort. |
| `if let Ok(..)` / `match` discards | 26 | Branches that swallow errors. |
| `TODO`/`FIXME`/`unimplemented!` markers | **0** | Gaps are *silent*, not annotated — which is why this audit was necessary. |

These are real but lower priority than R1–R4: they reduce robustness and observability rather
than falsifying claims. Tracked for a hardening pass inside Phase 3.

---

## §Honest scorecard

| Question | Answer |
|---|---|
| Does ATLAS understand language? | **No.** Weights are random; no competent training run has happened. |
| Can ATLAS write code? | **No.** It can *execute* code supplied to it (`run_code`). It cannot author it — and no natural-language path routes to `run_code` at all. |
| Does ATLAS have memory? | **Partly.** Semantic memory over 1.06M rows is real and persistent. Working/episodic/procedural memory is real but in-process and lost on restart. |
| Does ATLAS perceive? | **No.** Seams exist; implementations are honest null stubs that report nothing. |
| Is ATLAS autonomous? | **No.** Every action is request-driven. |
| Does ATLAS learn? | **In a narrow sense.** The trainer is real and gradient-checked, but it optimizes specific examples — not language competence. |
| Is ATLAS embodied? | **No.** No robot interface. |
| How many capabilities are COMPLETE? | **0**, by the ten-gate standard. |

---

## §Next milestone (auto-derived from the gaps above)

**Milestone 1 — "The model can speak."** Exit criteria:

1. Tokenizer learns merges; coverage / compression / round-trip measured and reported.
2. Corpus pipeline with provenance, dedup, and a leak-proof train/val/test split.
3. Batched trainer with gradient accumulation, checkpointing, and **resume-after-crash**.
4. Reported **validation loss and perplexity** on held-out data, plus a generation sample.
5. `/brain/chat` grounded in the trained model, with a real (non-fabricated) confidence.

Only when Milestone 1 is met does the surrounding platform (router, persistence, reasoning,
autonomy) become worth building out further.

---

## §Verification log

| Date | Change | Evidence |
|---|---|---|
| Phase 0 | R1–R4 fixed (integrity violations) | `cargo test` → **142 passed, 0 failed** |
| Phase 0 | New `softmax_max_probability` + 1 test | uniform → 1/k, dominance, shift-invariance, degenerate input |
| Phase 0 | New confidence semantics + 5 tests | reinforcement, convergence-to-salience, pull-down, decay, schema back-compat |
| Phase 0 | `docs/ATLAS_CAPABILITY_MATRIX.md`, `docs/ATLAS_ROADMAP.md` | this file + roadmap |
| Phase 1.5 | `BpeTokenizer::train` + `measure` + `save`/`load` + 8 tests | merge learning, compression gain, lossless round-trip, byte-rate reduction, determinism, early stop, bincode persistence, JSON-limitation guard |
| Phase 1.5 | `POST /tokenizer/metrics`, `POST /tokenizer/train` | **live E2E on port 8080 against the Neon-backed engine** |
| Phase 1.0 | `src/train/bench.rs` throughput benchmark | **measured both profiles: 50.5M = 7,380 ms/step release (48,571 debug); 1.4M = 304.55 tokens/s; release only 6.6× faster than debug** |

### Live end-to-end evidence (Phase 1.5)

Against the running engine (real DB, real weights), with a 5-document corpus:

```json
{ "success": true, "merges": 0, "roundtrip_lossless": true,
  "metrics": { "byte_token_rate": 1.0, "compression_ratio": 1.0,
               "coverage": 0.00169, "usable_vocab": 27, "vocab_size": 256,
               "total_chars": 229, "total_tokens": 229 } }
```

**This is the measured proof of the audit claim.** The untrained tokenizer is exactly
byte-level (`compression_ratio == 1.0`, `byte_token_rate == 1.0`) and only **27** of the model's
**16,000** vocabulary rows can ever fire — **99.83% of the vocabulary is dead**.

`POST /tokenizer/train` was validated end-to-end with `target_vocab: 256`, which learns zero
merges — so the endpoint's request parsing, handler, report and metrics were exercised on the live
system **without mutating the persisted model**. Merge *learning* itself is proven by the unit
tests. Firing `/tokenizer/train` with a real target vocabulary against the live instance is left
for an explicit go-ahead, because it would persist merges into the production weights.


### Verified limit found by a failing test

The first implementation of confidence reinforcement used `p += s * (1 - p)`. The test
`confidence_is_reinforced_by_salience_not_event_count` **failed**, exposing that this formula
always converges to **1.0** regardless of salience — i.e. it was still a saturating counter.
Corrected to `p += s * (s - p)`, whose fixed point is the salience value. The test was rewritten as
`confidence_converges_to_salience_not_to_one` to assert the correct property directly.

*This is the process working as intended: the test caught the fabrication, not a reviewer.*

### What is still NOT verified

- No **real** corpus (the 1.06M-row memory, or a text corpus) has been scanned — tokenizer metrics
  are proven on synthetic corpora only.
- Throughput is now **measured** (Phase 1.0, both profiles) but only on synthetic batches.
- No merges have been learned at scale, and none have been persisted to a live model.
- The model's vocabulary has not yet been resized to match the learned merges.
- Nothing has been trained to competence. Validation loss / perplexity do not exist yet.
- No capability has passed all ten gates.
- The HTTP end-to-end runs used a local dev instance; there is no automated E2E test in CI.


