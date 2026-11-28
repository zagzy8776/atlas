# INGESTION WRITE SURFACE — every statement that can change memory

**Why this exists:** the incident's first open question was *"who wrote 1,066,500 rows?"*
Answering it needs the set of things that **can** write, derived from the code rather
than from a remembered endpoint list. That set is enumerated here, and every row-level
writer is now reachable only through a gate that demands provenance.

Method: scan of `src/**/*.rs` for `INSERT INTO`, `UPDATE ... SET`, `DELETE FROM`,
`TRUNCATE`, `DROP TABLE`, `ALTER TABLE`, `CREATE TABLE`, `CREATE INDEX`.

> **Line numbers are from the scan and drift as the files change.** They are given to make
> each site findable, not to be authoritative — the statement text is the identifier. The
> structural fact that matters is §2: every *row* write funnels through one of four
> methods on `HumanBrainEngine`, and all four are gated.

## 1. Statements that change `human_learning_vectors`

| # | Site | Statement | Class | Reaches storage via |
|---|---|---|---|---|
| 1 | `human_brain.rs:825` | `INSERT INTO human_learning_vectors (category, phrase, context, human_nuance, frequency_count, last_updated, rl_reward_score, embedding)` | **row write** | `record_insight_ok` |
| 2 | `human_brain.rs:1008` | `UPDATE human_learning_vectors SET rl_reward_score = rl_reward_score + $1, frequency_count = frequency_count + 1, last_updated = $2` | **row write** | `apply_rlhf_feedback` (own bare UPDATE) |
| 3 | `human_brain.rs:365` | `CREATE TABLE IF NOT EXISTS human_learning_vectors (...)` | DDL | `connect()` |
| 4 | `human_brain.rs:383,389` | `CREATE INDEX IF NOT EXISTS idx_hlv_category` / `idx_hlv_updated` | DDL | `connect()` |
| 5 | `memory/schema.rs:82` | `ALTER TABLE human_learning_vectors ADD COLUMN IF NOT EXISTS kind TEXT DEFAULT 'semantic'` | **DDL — schema change** | `ensure_schema` |
| 6 | `memory/schema.rs:90` | `UPDATE human_learning_vectors SET kind = 'semantic' WHERE kind IS NULL` | **row write** | `ensure_schema` backfill |
| 7 | `memory/schema.rs:98,99,113` | `CREATE INDEX IF NOT EXISTS idx_hlv_kind` / `idx_hlv_kind_updated` / `idx_hlv_phrase_trgm` | DDL | `ensure_schema` |
| 8 | `memory/schema.rs:176` | `DROP INDEX IF EXISTS idx_hlv_embedding_ivf; CREATE INDEX idx_hlv_embedding_ivf ...` | **DDL — DROP + CREATE** | `ensure_schema` ivfflat |
| 9 | `memory/schema.rs:188` | `CREATE INDEX IF NOT EXISTS idx_hlv_embedding_hnsw` | DDL | `ensure_schema` |
| 10 | `memory/migration.rs:581` | `UPDATE human_learning_vectors AS t ...` (bulk re-embed) | **row write** | `/memory/migrate` |
| 11 | `storage_gc.rs:114` | `DELETE FROM human_learning_vectors WHERE {predicate}` | **DELETE** | `storage-gc` binary |
| 12 | `storage_gc.rs:136` | `WITH overflow AS (...) DELETE FROM human_learning_vectors WHERE id IN (...)` | **DELETE** | `storage-gc` binary |

**Total: 12 statements in 4 files.** Five are row-level writers (1, 2, 6, 10, and the two
DELETEs). The rest are idempotent DDL, except #8, which drops and rebuilds an index.

## 2. Call sites, and how each reaches the storage layer

Every row write funnels through one of four methods on `HumanBrainEngine`. Those four are
gated at the substrate, so a new caller is covered by default.

| Call site | Method | Mechanism recorded |
|---|---|---|
| `main.rs` `/human-brain/teach` | `record_insight` | `AuthenticatedHttp` |
| `main.rs` `/human-brain/conv-pair` | `record_conv_pair` | `AuthenticatedHttp` |
| `main.rs` `/human-brain/rlhf` | `apply_rlhf_feedback` | `AuthenticatedHttp` |
| **`human_brain.rs` silent RSS worker** | `record_insight_ok` | `ExternalIngest` |
| `main.rs` boot seed | `record_conv_pair` | `BootSeed` |
| `brain/brain.rs::store_kind` | `record_insight` | `InternalInference` |
| `memory/semantic.rs::PgVectorStore::store` | `record_insight` | `InternalInference` |

The RSS worker is the one that was **not** on any endpoint list: it writes `site_article`
rows from the background ingest loop. It was found by enumeration, not by memory. This is
the argument for deriving the surface from the code.

## 3. What is NOT covered by the ingestion gate, and why

- **`memory/schema.rs` DDL** runs on connect for every shard. It is idempotent
  (`IF NOT EXISTS`) except the ivfflat drop/rebuild, which is a deliberate repair of a
  stale index and touches no rows. Out of scope for an *ingestion* boundary, but listed
  so the surface is honest about it.
- **`storage_gc.rs` DELETEs** are a different binary, started by `start.sh`. They are
  dry-run by default and are not covered by the in-process gate — see §4.
- **`memory/migration.rs`** re-embeds existing rows. It is a *transformation*, not an
  acquisition, so `Mechanism::Maintenance` cannot raise trust; the provenance of the row
  it rewrites must be carried forward.

## 4. Open item carried into B.8

`storage_gc`'s only deletion predicate is `rl_reward_score <= 0`. Measured, that matches
**51 of 1,070,757 rows** — so the collector has been effectively inert, and the same
value that promoted rows in ranking was the value shielding them from removal. Reward
must not confer GC immunity, but changing that predicate makes 1,066,500 rows eligible
for deletion, which is the opposite of what this phase is for. It stays as-is and is
recorded here for B.8, alongside quarantine.
