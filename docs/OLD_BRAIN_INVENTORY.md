# OLD BRAIN INVENTORY — `human_brain.rs` and its satellites

**Scope:** read-only inventory of everything the "legacy" brain owns, taken before
any consolidation edit. Line numbers are pre-consolidation evidence anchors.

**Headline correction:** there is no second brain. `HumanBrainEngine` is a
**storage + model-host layer**, not a rival cognitive engine. The new brain is
built *on top of it*, not beside it.

---

## 1. What `HumanBrainEngine` actually is

`src/human_brain.rs` (984 lines) is the only file in the legacy subsystem that
holds state. It owns exactly four things:

| Owned resource | Field / constructor | Notes |
|---|---|---|
| 6 sharded Postgres clients | `dbs: [NeonDbClient; 6]` | shard = `get_db_index(phrase)` = byte-sum % 6 |
| The transformer weights | `transformer: Arc<Mutex<TransformerWeights>>` | loaded from `brain_weights.bin` |
| A background ingest loop | `start_silent_worker()` | RSS → `record_insight`, 1800 s cadence |
| Read/write helpers over ONE table | `human_learning_vectors` | see §3 |

It is therefore **infrastructure**. The correct consolidation is to *keep* it and
demote it to a provider layer — not to delete it.

## 2. Method inventory and disposition

Classes: **KEEP** (infrastructure, stays), **MIGRATE** (logic moves upward into
the cognitive layer), **REPLACE** (deleted; a newer implementation exists).

| Method | Line | Call sites | Class | Why |
|---|---|---|---|---|
| `compute_embedding` (fn) | 25 | `brain/brain.rs:124`, `memory/semantic.rs:238` | **KEEP** | the single 64-d embedding; new memory layer reuses it |
| `cosine_similarity` (fn) | 85 | internal | **KEEP** | shared scoring primitive |
| `get_db_index` (fn) | 105 | internal | **KEEP** | shard routing |
| `now_unix` (fn) | 113 | `main.rs`, `memory/*` | **KEEP** | time source |
| `NeonDbClient::get_client` | 120 | all DB work | **KEEP** | connection pool |
| `NeonDbClient::shards` | — | `memory/{semantic,schema,migration}.rs` | **KEEP** | ANN layer needs raw shards |
| `HumanBrainEngine::new` | ~200 | `main.rs:1294` | **KEEP** | composition root for this layer |
| `transformer_handle` | — | `main.rs:646,705,1317` | **KEEP** | THE model handle |
| `pg_column_type` | — | `memory/schema.rs:134` | **KEEP** | live-schema adaptation |
| `chain_err_pub` | 479 | `memory/migration.rs` | **KEEP** | diagnostics |
| `read_embedding` | 491 | retrieval | **KEEP** | pgvector/bytea/array/text tolerance |
| `serialize_embedding` / `deserialize_embedding` | 447/455 | insert + read | **KEEP** | encoding |
| `insert_with_typed_embedding` | ~560 | `record_insight` | **KEEP** | the only write primitive |
| `record_insight` | 633 | teach, rlhf, conv-pair, RSS worker | **KEEP** | sole writer to long-term memory |
| `record_conv_pair` | 661 | `main.rs:492` | **KEEP** | 3-row fan-out (Q, A, Q\|A) |
| `apply_rlhf_feedback` | 682 | `main.rs:491` | **KEEP** | the ONLY human-reward writer |
| `get_stats` | 706 | insights/chat/teach/conv-pair | **KEEP** | observability |
| `retrieve_relevant` | 745 | `chat()`, context renderer | **KEEP** | unfiltered scan |
| `retrieve_relevant_kind` | 755 | `memory/semantic.rs:325` | **KEEP** | ANN scan fallback |
| `retrieve_scored` | 768 | both of the above | **KEEP** | scoring core |
| `get_formatted_human_context` | 875 | `main.rs:488` | **KEEP** | prompt-context renderer |
| `start_silent_worker` | ~370 | `main.rs:1294` | **MIGRATE** | cadence belongs to agency; fetch belongs in a Tool |
| `learn_from_rss` | 397 | only `start_silent_worker` | **MIGRATE** | fetch+extract+store is a *Tool*; feed list is policy |
| **`chat`** | **895** | `main.rs:489` | **REPLACE** | **the real duplication** — §4 |
| **`native_rust_inference`** | **951** | `chat()`, `main.rs:490` | **REPLACE** | **strict duplicate** — §5 |
| `online_train_enabled` (fn) | 1005 | only `native_rust_inference` | **OBSOLETE** | dies with the silent-mutation path |
| `extract_tag` (fn) | — | `learn_from_rss` | **KEEP** | XML helper; moves with the Tool |

## 3. Data ownership — ONE table

`human_learning_vectors` is the single long-term store. `memory/schema.rs:5-7`
states it is *reused rather than replaced*; `memory/schema.rs:39` pins the name as
a constant.

- **Writers:** `record_insight` only — reached via `record_conv_pair`,
  `apply_rlhf_feedback`, the teach/RLHF handlers, and the RSS worker.
- **Readers:** `retrieve_scored` (newest-400 scan) and `PgVectorStore` (ANN, which
  *falls back* to `retrieve_scored`). One source of truth, two strategies.
- **Layers:** Working is in-process only; Semantic / Episodic / Procedural are
  `kind` column values on this same table (`memory/schema.rs:25-33`).

No second memory system exists, and the migration introduces none.

## 4. The one genuine duplicate: `chat()` (line 895)

`chat()` is a **second, weaker conversation loop**: retrieve 12 rows → native
inference → append `"(Related knowledge I hold: A | B | C)"` when
`memory_used >= 3 && score > 0.25`, else fall back to a hardcoded string.

`BrainEngine::think_routed` already does the real thing: retrieval → relevance
policy → `ModelRouter` (remote LLM or local backend) → an answer-source decision
with measurable evidence.

`chat()` cannot be "kept as legacy" without keeping a second oracle. It is
removed, and `/human-brain/chat` delegates to the cognitive engine so the live
clients (`chat.py:6`, `teacher/index.html:251`, `teach.html:254`) keep working.

## 5. The second duplicate: `native_rust_inference` (line 951)

Field-by-field it is the same operation as `brain/brain.rs::TransformerLanguageModel`:

| Step | `native_rust_inference` | `TransformerLanguageModel` |
|---|---|---|
| tokenize | `tf.tokenize` | `w.tokenize` |
| generate | `tf.generate(&tokens, 96, 0.9)` | `tf.generate(&tokens, max_new, temperature)` |
| detokenize | `tf.detokenize(..).trim()` | `tf.detokenize(..).trim()` |
| confidence | `softmax_max_probability(&tf.forward(..))` | `softmax_max_probability(&tf.forward(..))` |
| hidden weight mutation | **`tf.train_step(..)` when `ATLAS_ONLINE_TRAIN` set** | none |

The new implementation is **strictly safer**. The old one was the last code path
that could silently mutate weights during inference — which its own comment
already flags as a defect ("makes every measurement non-reproducible"). Removing
it deletes a hazard *and* a duplicate. Local generation survives inside
`ModelRouter` as `LocalBackend<TransformerLanguageModel>`.

## 6. What the old brain does NOT own

This bounds the migration:

- **No tools.** Zero tool implementations. `src/tools/` is unopposed (10 registered).
- **No planning, world model, identity, or perception.** Those exist only in the
  new layer.
- **No checkpointing.** It can `save_to_file("brain_weights.bin")` and nothing else.
- **No provenance concepts.** Teaching writes rows with no notion of
  observed-vs-inferred, verification, or trainability.

## 7. Dead code and defects in this subsystem's orbit

| Item | Evidence | Verdict |
|---|---|---|
| `src/persistence.rs` | `mod persistence;` is **absent** from `main.rs`; zero callers; not a bin target | **remove** (with the `rusqlite` dep) |
| `seed_conv_pairs` (`main.rs:1356`) | runs on **every boot**; 15 pairs × 3 rows via `record_conv_pair` | **data-integrity bug**: ~45 duplicate rows per restart |
| `src/storage_gc.rs:7` | deletes by `category IN (site_article, site_headline, discovery, user_history)` | **protected-set gap**: a human-taught row is deleted if the caller picked an auto category |
| `record_insight` | returns `()`, so callers cannot tell a write succeeded | **observability gap**: blocks any honest "already seeded" guard |

