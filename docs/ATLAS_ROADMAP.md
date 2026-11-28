# ATLAS Roadmap — Professionalization

This supersedes the original "Increment 1–6" framing. It is organized by **capability**, not by
count of interfaces. Each phase carries the ten gates from
[`ATLAS_CAPABILITY_MATRIX.md`](./ATLAS_CAPABILITY_MATRIX.md).

> **Rule:** do not claim a capability exists because a trait, endpoint, stub, or module exists.
> Only demonstrated, measured, restart-validated end-to-end behavior counts.

---

## Ordering principle

The model is the bottleneck. Building more interfaces around a randomly-initialized model adds
surface area, not capability. Therefore:

```
Phase 0   audit + integrity repair        ← gates everything (measurements must be trustworthy)
Phase 1   the model can speak             ← the gate
Phase 1.5 tokenizer decision              ← blocks Phase 1
Phase 2   model router                    ← stops the runtime being welded to one model
Phase 3   persistence + recovery          ← the self must survive a restart
Phase 4   perception / reasoning          ← real inputs and real inference
Phase 5   autonomy                        ← self-driven goals
Phase 6   skills → sim → robot → safety   ← embodiment, safety as an independent layer
```

---

## Phase 0 — Architectural audit + integrity repair

**Status: substantially complete.**

| Item | State |
|---|---|
| Full-repo audit for stubs/placeholders/TODOs/unreachable code | **Done** (0 TODO markers; gaps were structural and silent) |
| Silent-error inventory | **Done** (26 `let _ =`, 81 `.unwrap()`, 26 swallowed branches — tracked) |
| Fabricated-confidence inventory | **Done**, and fixed (R2, R3) |
| In-memory-vs-persistent inventory | **Done** (matrix #23) |
| **R1** inference silently mutated weights | **Fixed** — now opt-in, off by default |
| **R2** two fabricated confidence metrics | **Fixed** — real softmax probability |
| **R3** confidence was a blind `+0.02` counter | **Fixed** — salience-reinforced, time-decayed |
| **R4** fabricated "I am processing that." | **Fixed** — honest empty reply, fallback restored |
| `docs/ATLAS_CAPABILITY_MATRIX.md` | **Created** |
| Remaining: unwrap / `let _ =` hardening | Deferred to Phase 3 |

**Exit criteria met:** every place where the system claimed success without verification has been
either fixed or recorded.

---

## Phase 1 — The model can speak *(highest priority)*

### 1.5 — Tokenizer decision — **INSTRUMENTED** (measurement built, scale run pending)

Built and validated:

- `BpeTokenizer::train(corpus, target_vocab)` — deterministic BPE merge learning.
- `BpeTokenizer::measure(corpus, model_vocab_size)` — coverage, compression ratio, tokens/doc,
  tokens/sentence, byte-token rate, round-trip.
- `save`/`load` (bincode) and `merges_sorted()` for inspection.
- `POST /tokenizer/metrics` and `POST /tokenizer/train`, validated live on port 8080.
- 8 unit tests.

**Measured starting position (live):** `compression_ratio = 1.0`, `byte_token_rate = 1.0`,
`coverage = 0.00169` → **27 usable ids of 16,000 = 99.83% of the vocabulary is dead**.

Still to do: run it against a real corpus, learn merges at scale, and report the before/after.

Decision inputs, once the corpus run exists:

| Measurement | Why |
|---|---|
| Vocabulary coverage | How much text is representable beyond raw bytes |
| Byte-fallback frequency | How often we fall back to raw byte tokens |
| Tokens per document / per sentence | Context efficiency |
| Compression ratio (chars ÷ tokens) | The direct win from learning merges |
| Special-token correctness | BOS / EOS / PAD / UNK behaviour |
| Encode→decode round-trip | Lossless reconstruction |

**Known starting point:** `merges` is empty, so only ids `0..=255` are ever used — now *measured*,
not assumed. Decide repair-vs-replace on the numbers.


### 1.0 — Throughput benchmark — **DONE**

The transformer is hand-rolled, pure-CPU, no BLAS, no GPU. `src/train/bench.rs` measures
`train_on_batch` (forward + backward + AdamW) and is `#[ignore]`d so it never slows the suite:

```
cargo test -- --ignored --nocapture benchmark_throughput
cargo test --release -- --ignored --nocapture benchmark_throughput   # realistic numbers
```

**MEASURED — both profiles** (`[profile.dev]` is unset, so debug runs at `opt-level = 0`;
`[profile.release]` is `opt-level=3, lto=true, codegen-units=1`):

| Config | Params | batch | seq | debug ms/step | release ms/step | release tokens/s |
|---|---|---|---|---|---|---|
| full-50M | 50,473,472 | 1 | 16 | 48,571 | 7,380 | 2.17 |
| full-50M | 50,473,472 | 1 | 64 | 162,830 | 23,234 | 2.75 |
| mid-12M | 9,211,136 | 2 | 64 | 48,832 | 4,158 | 30.78 |
| small-1.4M | 1,377,408 | 8 | 64 | 27,737 | 1,681 | **304.55** |

Release is only **≈6.6×** faster than debug — **not** the 10–30× that was assumed before measuring.
Per token, the 1.4M model is **≈111× faster** than the 50M model.

**Measured feasibility (release, single epoch):**

| Config | tokens/s | 10M tokens | 50M tokens | 1B tokens |
|---|---|---|---|---|
| full-50M | 2.75 | ≈ 42 days | not feasible | not feasible |
| mid-12M | 30.78 | ≈ 3.8 days | ≈ 19 days | not feasible |
| small-1.4M | 304.55 | **≈ 9.1 hours** | ≈ 46 hours | ≈ 38 days |


### Conclusion — the fork (now decided on measurements)

- **(A) Small proof-of-coherence on CPU is VIABLE:** a **≈1.4M parameter model** on a
  **~10M-token corpus** runs one epoch in **≈9.1 hours** in release. That is a real, achievable
  next milestone — no new dependencies required.
- **(B) A real compute backend is required** for anything at ≈12M+ parameters (≥3.8 days/epoch) or
  for serious pretraining (1B tokens is ≈38 days even for the tiny model).
  `matrixmultiply`/BLAS, or `candle`/`burn` for GPU.

**Recommendation:** take **Fork A** now to produce a first genuinely-trained model and prove the
pipeline end-to-end (corpus → merges → training → validation loss → perplexity), then take
**Fork B** before attempting anything larger than ~2M parameters.

### The highest-leverage optimisation (data-backed)

The output head is `vocab × d` and is evaluated at **every** position. For the 50M config:
`16000 × 512 = 8.19M` for `output_proj` plus `8.19M` for `token_embeddings` = **16.4M params —
32% of the whole model — in two vocabulary matrices.** And the live tokenizer measurement showed
**99.83% of that vocabulary is dead** (27 of 16,000 ids ever fire).

**So: shrink the model's vocabulary to what the tokenizer actually uses.** Cutting vocab to ~4,096
removes ≈12M parameters and cuts the per-position output matmul ≈4×. Phase 1.5 and Phase 1.0
therefore combine into one concrete action: *learn the merges, then size the vocabulary to the
merges.*

### Still to do
- Learn merges on a real corpus and **size the vocabulary to the learned merges**.
- Decide corpus source, then build the Phase 1.1 pipeline.



### 1.1 — Corpus pipeline

Required capabilities:

1. Corpus ingestion
2. Dataset cleaning
3. Deduplication
4. Document normalization
5. Train / validation / test split **with leak protection**
6. Tokenizer validation
7. Sequence packing
8. Batched dataloader
9. Shuffling
10. Gradient accumulation
11. Checkpointing
12. **Resume-after-crash**
13. Validation loss
14. Perplexity
15. Learning-rate telemetry
16. Gradient telemetry
17. Weight / activation health checks
18. Early stopping + checkpoint selection
19. Evaluation harness
20. Reproducible training configuration

Every corpus record carries: `source · document_id · timestamp · license/provenance · language ·
quality_score · dedup_status · token_count`.

**Hard rule:** evaluation data must never leak into training. The split is enforced by document id;
the test split is written once and never re-shuffled into training.

### Phase 1 exit criteria

- Tokenizer metrics reported (coverage, compression, round-trip).
- A training run that **survives a kill and resumes** without corrupting its checkpoint.
- Reported **validation loss and perplexity** on held-out data.
- A generation sample graded by whether it is *better than the previous checkpoint* — never by
  whether it "seems intelligent".
- `/brain/chat` served by the trained model with a real confidence value.

---

## Phase 2 — Model router

Purpose: keep the cognitive runtime from being permanently welded to one 50M Transformer.

```
                 ModelRouter
                     │
       ┌─────────────┼─────────────┐
       ↓             ↓             ↓
 LanguageModel  ReasoningModel  VisionModel
       │             │             │
       └─────────────┼─────────────┘
                     ↓
               CognitiveRuntime
```

The traits already exist (`learning/model.rs`, `perception/model.rs`). The missing layer is
composition: selection, fallback, and health reporting.

**Exit criteria:** swapping the language backend requires no change to memory, world model,
planner, tools, identity, or perception.

---

## Phase 3 — Persistence + recovery

Persist and validate recovery for: brain state, world model (beliefs + provenance + freshness),
identity + revision history, goals (including the apex goal), working/episodic/procedural memory,
optimizer state, and the training checkpoint.

Also the **hardening pass**: replace the 26 `let _ =` discards and triage the 81 `.unwrap()`s.

**Exit criteria:** kill the process mid-operation, restart, and state is consistent and resumable —
proven by an automated test, not by inspection.

---

## Phase 4 — Perception + reasoning

- **Perception:** at least one *real* path (image → detections, or audio → transcript) with a
  measured metric. Replacing a null stub is not enough; the metric must move.
- **Reasoning:** `cognition/mod.rs` currently states planning only, with reasoning and prediction
  deliberately absent. Add them as *real* components with evaluations — not structs merely named
  `ReasoningEngine`.

---

## Phase 5 — Autonomy

An intrinsic goal generator plus a tick loop, with explicit budgets and limits. Today nothing runs
unless an HTTP request arrives.

**Exit criteria:** with no inbound traffic, ATLAS pursues a self-generated goal and records the
outcome.

---

## Phase 6 — Skills → Simulation → Embodiment → Safety

Order matters: skills and simulation before hardware; **physical safety as an independent layer**
(joint / force / e-stop limits) that is not part of the cognitive runtime and cannot be reasoned
away by the model.

**Exit criteria:** validated in simulation before any hardware interface is enabled.

---

## Standing rules for every phase

1. Audit the existing implementation before changing it.
2. Preserve working functionality; never silently replace a working path.
3. Add tests *with* the change, not after.
4. Implement → integrate → validate → document, in that order.
5. Update `ATLAS_CAPABILITY_MATRIX.md` in the same change.
6. Report honestly: *what exists · what works · what is a stub · what was tested · how ·
   what metric proves it · what failed · what remains.*
