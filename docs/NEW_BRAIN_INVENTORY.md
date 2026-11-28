# NEW BRAIN INVENTORY — the cognitive layer

**Scope:** read-only inventory of the `brain` / `memory` / `learning` / `tools` /
`cognition` / `world` / `identity` / `perception` / `perceive` subsystems, taken
before consolidation. Line numbers are pre-consolidation anchors.

**Headline:** the new layer already owns cognition, memory, tools and learning
*as abstractions*. What it does **not** yet own is a small number of concrete
operations that still live in the legacy engine (local generation, RSS ingest)
and a set of *connections* (teaching → experience, checkpoint → weights).

---

## 1. Ownership map

| Concern | Owner | File | Status |
|---|---|---|---|
| Conversation / answer source | `BrainEngine::think_routed` | `brain/brain.rs` | authoritative |
| Agentic turn (perceive→act→learn) | `BrainEngine::process` | `brain/brain.rs` | authoritative |
| Answer-source policy | `RelevancePolicy` | `brain/decision.rs` | authoritative |
| Backend selection | `ModelRouter` | `learning/router.rs` | authoritative |
| Remote backend | `RemoteLanguageModel` | `learning/router.rs` | live-verified |
| Local backend | `LocalBackend<TransformerLanguageModel>` | `learning/router.rs` + `brain/brain.rs` | authoritative |
| Embedding | `BuiltinEmbeddingModel` → `compute_embedding` | `brain/brain.rs` | delegates to legacy fn (correct) |
| Memory facade | `MemoryRetriever` | `memory/retrieval.rs` | authoritative |
| Word memory store | `BrainMemoryStore` | `brain/brain.rs` | `{ engine: Arc<HumanBrainEngine> }` |
| ANN store | `PgVectorStore` | `memory/semantic.rs` | authoritative |
| Schema / `kind` axis | `long_term_column` | `memory/schema.rs` | authoritative |
| Working/Episodic/Procedural | in-process buffers | `memory/*` | authoritative |
| Tools | `ToolRegistry` + 10 builtins | `tools/` | authoritative, unopposed |
| Experience record | `ExperienceRecord` | `learning/record.rs` | authoritative |
| Replay + splits | `ReplayBuffer` | `learning/replay.rs` | authoritative |
| Checkpoints + promotion | `ModelRegistry` | `learning/checkpoint.rs` | authoritative metadata, **incomplete weights** |
| Pipeline | `LearningPipeline` | `learning/pipeline.rs` | authoritative |
| Goals | `Goal` + `Planner` | `brain/goals.rs`, `cognition/planning.rs` | authoritative |
| Intrinsic drive | `AgencyPolicy` + tick loop | `cognition/agency.rs` | authoritative |
| World model | `Belief` store | `world/` | authoritative |
| Identity | self-model | `identity/` | authoritative |
| Perception | real HTML→text | `perception/web.rs` | authoritative |

**Conclusion:** there is exactly one owner per concern *inside the new layer*.
No intra-new-layer duplication was found.

## 2. Structural dependencies on the legacy engine

`BrainEngine` does not "wrap" `HumanBrainEngine` as a temporary shim — it depends
on it at six independent points. This is why deletion is not an option:

| # | Site | Dependency |
|---|---|---|
| 1 | `brain/brain.rs:134` | `BrainMemoryStore { engine: Arc<HumanBrainEngine> }` |
| 2 | `brain/brain.rs:124` | `crate::human_brain::compute_embedding(text)` |
| 3 | `memory/semantic.rs:238,325` | embedding fn + `retrieve_relevant_kind` fallback |
| 4 | `memory/schema.rs:134` | `HumanBrainEngine::pg_column_type` |
| 5 | `tools/builtins/data.rs:38` | `DatabaseQueryTool { engine: Arc<HumanBrainEngine> }` |
| 6 | `main.rs:1317` | `TransformerLanguageModel::new(brain.transformer_handle())` |

After the migration these six become the **declared provider interface** between
the cognitive layer and the infrastructure layer. They stay.

## 3. Route inventory (53 routes)

| Class | Routes | Owner after migration |
|---|---|---|
| A. Canonical cognitive | `/brain/chat`, `/brain/process` | `BrainEngine` |
| B. Legacy compat (delegating) | `/human-brain/chat` | `BrainEngine` (delegates) |
| C. Memory infra | `/memory/{retrieve,search,remember,layers,status,introspect,migrate,integrity,verify}` | memory layer |
| D. Learning infra | `/learning/{status,experiences,train,rollback,experience}` | pipeline |
| E. Training / eval | `/brain/train`, `/brain/eval`, `/learn`, `/tokenizer/{metrics,train}`, `/skills*` | train layer |
| F. Tools | `/tools`, `/tools/call` | tool registry |
| G. Health / status | `/health`, `/router`, `/brain/state` | infra |
| H. Human teaching (kept) | `/human-brain/{teach,rlhf,conv-pair,insights}`, `/brain/{observe,goal,replan}`, `/world*`, `/identity*`, `/perception*`, `/agency/tick`, `/perceive` | mixed, all kept |
| I. Removed | `/human-brain/native-chat` | none — duplicate of `LocalBackend` |
| J. Unrelated to brain | `/render-page`, `/img`, `/proxy-page` | infra |

**Do not remove `/human-brain/{teach,rlhf,conv-pair}`.** They are the only
interface that writes human feedback (`apply_rlhf_feedback`) and the only
human-authored data source. They are **kept and bridged** (Step 5).

## 4. Gaps found (what the new layer lacks)

| Gap | Evidence | Consequence |
|---|---|---|
| Teaching never becomes an `ExperienceRecord` | `/human-brain/teach`, `/conv-pair` only call `record_insight` | ~9,600 human-authored rows never reach the learner |
| Promotion does not persist weights | `CheckpointMeta` holds hashes only; `learning_train_handler` always starts from `TransformerWeights::new` | a promoted checkpoint is not loadable after restart |
| `dataset_hash` mislabels explicit corpora | `pipeline.rs:201` hashes the replay TRAIN split, but `/learning/train` can train on `documents` | job provenance is wrong for that path |
| GC cannot see memory-layer rows | `storage_gc.rs:7` filters on `category` only | auto-ingested rows written with `kind` are unbounded; taught rows are deletable |
| Roadmap note is now stale | `docs/ATLAS_ROADMAP.md` says `think_routed` emits no records | `/brain/chat` and `/brain/process` both emit records |
