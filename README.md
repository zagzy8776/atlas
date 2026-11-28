# Atlas Engine

General-purpose, domain-agnostic cloud AI engine written in Rust.

## Features

- **HTML Page Parser / Renderer** — Clean article extraction with Readability-style scoring
- **Image Compression Proxy** — On-the-fly WebP conversion + resizing
- **Page Proxy** — Cookie-aware proxy with Cloudflare challenge detection
- **Human Brain** — Distributed vector memory (Neon Postgres + pgvector) + custom Transformer for style/learning
- **Storage GC** — Background cleaner for the learning databases

## Tech Stack

- Axum + Tokio
- scraper (html5ever)
- image crate (WebP)
- tokio-postgres + Neon
- Custom BPE + Transformer (pure Rust)

## Quick Start

```bash
# Local
cargo run --release

# Docker / Fly.io
fly deploy
```

## Environment Variables

```env
PORT=8080
NEON_DB_1=...
NEON_DB_2=...
NEON_DB_3=...
NEON_DB_4=...
NEON_DB_5=...
NEON_DB_6=...
ENGINE_BASE_URL=https://your-engine.fly.dev
RUST_LOG=atlas_engine=info
# Zero-restriction switch. Default is unrestricted (guard OFF). Set to 0 to
# re-arm the SSRF/private-range block (for a public deployment).
ATLAS_UNRESTRICTED=1
# Max tokens generated per cognitive turn (default 32, bound 1..4096).
# Generation now uses a KV cache (cheap per token); raise freely in release.
BRAIN_MAX_NEW_TOKENS=32
# Max tool-calling iterations per /brain/process turn (default 4, bound 1..16).
BRAIN_MAX_TOOL_ITERS=4
```

## Endpoints

### Content & proxy

| Method | Path | Description |
|--------|------|-------------|
| GET | `/health` | Health check |
| GET | `/render-page?url=` | Parse & extract structured content |
| GET | `/img?url=&w=&q=` | Image compression proxy → WebP |
| GET | `/proxy-page?url=` | Full page proxy |

### Human brain (long-term learning)

| Method | Path | Description |
|--------|------|-------------|
| GET | `/human-brain/insights` | Recent learned insights |
| POST | `/human-brain/chat` | Chat with the learned brain |
| POST | `/human-brain/native-chat` | Pure Rust vector + Transformer path |
| POST | `/human-brain/rlhf` | Apply a reward signal to a phrase |
| POST | `/human-brain/teach` | Teach a phrase/context/nuance |
| POST | `/human-brain/conv-pair` | Teach a question→answer pair |

### Cognitive loop (`/brain/*`)

| Method | Path | Description |
|--------|------|-------------|
| GET | `/brain/state` | Current cognitive state + working memory |
| POST | `/brain/chat` | Memory retrieval + attention + generation |
| POST | `/brain/process` | Full perceive → reason → **act (tools)** → learn turn |
| POST | `/brain/train` | **Real gradient descent** (backprop + AdamW) on the Transformer |
| POST | `/brain/observe` | Feed an observation into perception |
| POST | `/brain/goal` | Create + activate a goal, return its plan |
| POST | `/brain/replan` | Re-plan the active goal after a contradiction |
| POST | `/learning/experience` | Record an action result (act → feedback → learn) |

### Tool layer (`/tools/*`, Increments 2–3)

The learned model *decides* when a tool is useful; the runtime *performs* the
operation and feeds the result back. Capabilities are **not** baked into the
weights — they are provided by the architecture around the model.

| Method | Path | Description |
|--------|------|-------------|
| GET | `/tools` | Every registered tool + its JSON-schema |
| POST | `/tools/call` | Execute one tool: `{"tool": "...", "args": {...}}` |

Built-in tools: `web_search`, `open_url`, `read_file`, `write_file`, `list_dir`,
`calculator`, `run_code`, `database_query`, `memory_write`, `memory_search`.

`POST /brain/process` runs the closed loop and returns a full step trace
(`final_decision`, `iterations`, `steps[]`). Each tool call is recorded as an
episode **and** an experience, so the turn is learnable.

### Learning (`/brain/train`, Increment 4)

The Transformer now **actually trains**. `train_step`/`train_batch` perform a
full analytic backward pass (output projection, final RMSNorm, per-layer
Q/K/V/O + W1/W2/W3 + both RMSNorms, and the token-embedding table), optimised
with AdamW (decoupled weight decay + warmup/cosine schedule + global-norm
clipping). Generation uses a **KV cache** (O(1) attention per new token).

| Method | Path | Description |
|--------|------|-------------|
| POST | `/brain/train` | Gradient descent: `{"pairs":[["prompt","completion"]], "corpus":"...", "lr":1e-3, "steps":1, "batch_size":4, "save":true}` |

Returns `first_loss`, `last_loss`, `loss_delta`, `optimizer_steps` and the
per-step `losses`. CPU-bound: it holds the weights lock while training, so keep
`steps` small per call.

Correctness is pinned by a **finite-difference gradient check** in the test
suite (`train::tests::backprop_matches_finite_differences`) plus a
`loss`-decreases test and a KV-cache ↔ batched-forward equivalence test.

### Perception → World model → Identity (`/perception/*`, `/world/*`, `/identity`, Increment 5)

```text
raw bytes → VisionModel / AudioModel / SensorModel → Observation → WorldModel → Cognition
```

Perception converts raw sensor bytes into **structured observations**. The
cognitive layer never interprets arbitrary sensor data itself, so a real vision
or ASR model can be attached later without touching the world model or the
reasoning loop. Models default to **honest NULL stubs** that report *nothing*
rather than inventing detections.

The world model stores beliefs with an explicit **provenance** and **freshness**:

| Concept | Meaning |
|---|---|
| `observed` | direct product of perception/telemetry |
| `inferred` | derived by the system — discounted (×0.85) relative to observed |
| `confidence` | source-stated certainty, 0..1 |
| `freshness` | `0.5^(age / half_life)` — exponential decay (default half-life 6h) |
| `effective_confidence` | `confidence × freshness × provenance_factor` |
| `support` | how many observations have backed the belief |

| Method | Path | Description |
|--------|------|-------------|
| GET | `/perception` | Which perception models are attached (stub vs active) |
| POST | `/perception/vision` | Run the vision model over raw frame bytes → Observation |
| POST | `/perception/audio` | Run the audio model over PCM samples → Observation |
| POST | `/perception/sensors` | Read attached sensors → Observation |
| GET | `/world` | All beliefs with provenance, freshness and effective confidence |
| POST | `/world/observe` | Ingest a structured `observation` |
| POST | `/world/infer` | Record a derived (inferred) belief |
| POST | `/world/forget` | Decay-prune stale beliefs below `min_effective` |
| GET | `/identity` | The self-model / personality layer |
| POST | `/identity/revise` | Update `kind` ∈ {self, preference, value, trait} |

`Identity` is deliberately separate from memory (what ATLAS knows) and from the
world model (what ATLAS believes about its environment): it holds what ATLAS
believes about *itself*, its values, traits and preferences, with a monotonic
`revision` counter.

### Memory architecture (`/memory/*`, Phase 2)

| Method | Path | Description |
|--------|------|-------------|
| POST | `/memory/retrieve` | Relevance-ranked retrieval across every layer |
| POST | `/memory/search` | Kind-restricted long-term search (`kind=semantic\|episodic\|procedural`) |
| POST | `/memory/remember` | Append an episodic event |
| GET | `/memory/layers` | The four layers: bounds, persistence, counts |
| GET | `/memory/status` | Per-shard vector diagnostics |
| GET | `/memory/introspect` | Column types + per-kind row counts |
| GET | `/memory/migrate` | Embedding-migration status: per-shard cursors + counters |
| POST | `/memory/migrate` | Start the re-embedding migration (`async`, `max_batches`) |
| GET | `/memory/integrity` | Fast stored-vs-current embedding and ANN self-match check |
| GET | `/memory/verify` | Post-migration vector distribution + semantic ANN probe |
| GET | `/skills` | Registered procedural skills |
| POST | `/skills/register` | Add/replace a skill |
| POST | `/skills/attempt` | Record a skill outcome |

## Memory Architecture

Long-term memory is four distinct layers, separated at the database level via a
`kind` column on `human_learning_vectors`:

| Layer | Bounded | Persisted | Retrieval |
|-------|---------|-----------|-----------|
| **Working** | yes (64 slots, 10 min TTL) | no | salience-ordered snapshot |
| **Episodic** | yes (512 events, 24 h TTL) | yes (`kind='episodic'`) | summary match, salience then recency |
| **Semantic** | no | yes (`kind='semantic'`) | pgvector cosine ANN |
| **Procedural** | yes (registered skills) | yes (`kind='procedural'`) | trigger match, success-rate ranked |

Retrieval is **relevance-based**: the semantic layer is ranked by pgvector cosine
similarity (`embedding <=> $1::vector`, `ivfflat` index with a row-scaled `lists`).
A proven scan path is retained as an automatic fallback, so retrieval degrades in
*quality* but never in *availability*.

`retrieval_strength` is reported separately from answer confidence: it is the raw
similarity of the best match, not a probability.

### Embedding migration (Phase 2.1)

Rows written before the embedding function was corrected live in a *different*
vector space and are therefore orthogonal to current query vectors — the ANN
index returns cosine distance `1.0` (similarity `0`) for every one of them. No
amount of index tuning fixes this; the stored vectors must be recomputed.

The migration rewrites `embedding` for every legacy row using the current
`compute_embedding`:

* **Batched** — `batch_size` rows per round trip (default 512).
* **Per-shard** — each shard has an independent cursor; a failing shard never
  stalls the others.
* **Resumable** — progress is checkpointed to disk after every batch
  (`memory_migration.json`, atomic write-then-rename). Kill and restart freely.
* **Non-destructive** — the new vector is computed before the `UPDATE`, which is
  guarded by `embedding IS NOT NULL`; the operation is idempotent.

Run it explicitly (it never runs on a normal boot):

```bash
# Trigger via HTTP (returns immediately; poll the same path)
curl -X POST localhost:8080/memory/migrate -H 'content-type: application/json' -d '{}'
curl localhost:8080/memory/migrate        # status: cursors, counters, states
curl localhost:8080/memory/integrity      # fast one-row-per-shard sanity check
curl localhost:8080/memory/verify         # vector distribution + ANN probes

# …or run it during boot, once:
BRAIN_MIGRATE=1 ./atlas-engine
```

Environment overrides: `BRAIN_MIGRATE_CHECKPOINT` (checkpoint path),
`BRAIN_MIGRATE_BATCH` (rows per batch).

The degenerate-result fallback (ANN → scan) stays in place until
`/memory/verify` shows related queries scoring meaningfully above unrelated ones.

## Notes

Atlas is a general-purpose engine: it carries no site-specific domain, feed, or
branding. Ingestion, memory, and identity are configured at runtime and are
domain-agnostic by default.

**Security:** Database credentials currently live in source as fallbacks. Rotate them and move fully to environment variables after first deploy.

## Atlas Scaling Guidelines
- Target ~20 tokens/param for compute-optimal; start with 350-500M on cleaned 2-5B tokens.
- Use atlas_train with shard (preferred) and the entropy-floor gate.
- Keep hybrid router and abstention enabled until local autonomy bar is met.

