# PHASE B.8 — REVERSIBLE, ADDITIVE QUARANTINE

**Status:** IMPLEMENTED. **APPLY NOT YET RUN.** Awaiting review of §C/§D.

> **`quarantined ≠ malicious`**
>
> Quarantine means *"this memory currently lacks sufficient trustworthy provenance to
> participate in learning"*. It does **not** mean the content is malicious, and it does
> not assert who wrote it. That distinction is encoded in the reason string itself —
> `historical_ingestion_anomaly_pending_provenance`, not `malicious_data` — and asserted
> by a test.

---

## A. Schema changes

Three additive, nullable columns on `human_learning_vectors`. No default, no backfill.

| column | type | meaning |
|---|---|---|
| `quarantine_reason` | `TEXT` | why, e.g. `historical_ingestion_anomaly_pending_provenance` |
| `quarantined_at` | `BIGINT` | when |
| `quarantine_batch` | `TEXT` | which batch, so it can be undone as a unit |

```sql
ALTER TABLE human_learning_vectors ADD COLUMN IF NOT EXISTS quarantine_reason TEXT;
ALTER TABLE human_learning_vectors ADD COLUMN IF NOT EXISTS quarantined_at     BIGINT;
ALTER TABLE human_learning_vectors ADD COLUMN IF NOT EXISTS quarantine_batch    TEXT;
```

**These move no data.** Because there is no `DEFAULT` and no `UPDATE`, every existing row
reads as `NULL`, which `QuarantineState` interprets as **clear**. The migration is pure
schema addition — the property that makes B.8 metadata-only rather than a rewrite.

Applied idempotently in two places so it does not matter which path runs first:
`memory/schema.rs::ensure_schema` (the existing additive-migration point) and prefixed to
`quarantine_dry_run` so the dry-run is self-sufficient.

**Reverse:** `ALTER TABLE ... DROP COLUMN` restores the prior schema with no data loss,
because no row content was ever derived from these columns.

## B. The exact quarantine predicate

```
category = 'manual_teach'
  AND rl_reward_score = 1.2
  AND frequency_count = ANY        (no constraint; see below)
```

**Not `category = 'manual_teach'` alone.** Category is caller-supplied and the storage GC's
own comment already said it cannot be a trust boundary. What identifies this population is
the *co-occurrence* of things a legitimate write would not produce together:

1. **`category = 'manual_teach'`** — the surface the rows arrived through.
2. **`rl_reward_score = 1.2` exactly** — a positive reward on 99.60% of the table, from a
   writer that is not in this codebase. `INSERT_SQL` writes `0.0`; the column default is
   `1.0`. Nothing in the repository produces `1.2`.
3. **A bulk-write `frequency_count` history** — reported, not constrained.

Exact comparison, not an epsilon: every member carries the identical float4 value, so
equality selects exactly that population and cannot drift onto an adjacent value.

**A legitimate `manual_teach` row written after B.7 carries `reward = 0.0` and does NOT
match.** The predicate preserves the possibility of legitimate future teaching — which a
category-only rule would destroy. Tested directly.

**Why `frequency_count` is not a conjunct:** 111,000 of the 1,066,500 rows *were*
reinforced and came from the same writer. Constraining to `freq = 1` would leave those
111,000 rows outside the quarantine as a hole. The split is reported in §D so the choice
can be reviewed rather than assumed.

**Explicitly not selected:** any `conversation` row, on any reward value. That population
was never shown to be contaminated, and a test drives four reward values × three frequency
values through the predicate to prove none is selected.

## C. Dry-run population — MEASURED (read-only, nothing applied)

Run against all six live shards. `POST /memory/quarantine/dry-run` with
`{"batch":"incident-2026-10-manual-teach"}`.

| field | value |
|---|---|
| `rows_scanned` | **1,070,757** |
| `candidates` | **1,066,500** |
| `would_be_touched` | **1,066,500** |
| `would_remain_untouched` | **4,257** |
| `already_quarantined` | **0** |
| `candidates_unknown_state` | **0** |
| `candidates_with_embedding` | 1,066,500 |
| `candidates_without_embedding` | 0 |
| `shards_unreadable` | *(none)* |
| `predicate_is_unconstrained` | false |

`1,066,500 + 4,257 = 1,070,757` — the plan accounts for the whole table exactly, with no
rows unexamined.

The 4,257 untouched rows are **precisely** the 4,206 rows at `reward = 1.0` plus the 51 at
`reward = 0.0`. **Every `conversation` row is in the untouched set**, as intended.

By category and by reward, the candidate set contains exactly one value each:

| dimension | value | count |
|---|---|---|
| category | `manual_teach` | 1,066,500 |
| reward | `1.2000` | 1,066,500 |

By frequency:

| `frequency_count` | count | reading |
|---|---|---|
| 1 | **955,500** | the bulk-inserted subset — never touched after the write |
| 2 | 110,900 | reinforced once |
| 3 | 100 | reinforced twice |

Reinforced candidates (freq > 1) total **111,000**, which is why `frequency_count` is not a
predicate conjunct: constraining to `freq = 1` would leave those 111,000 same-population
rows outside the quarantine.

## D. Shard-by-shard counts

| shard | candidates | note |
|---|---|---|
| shard1 | 372,000 | |
| shard2 | 378,100 | |
| shard3 | 50,100 | |
| shard4 | 158,100 | |
| shard5 | 53,100 | |
| shard6 | 55,100 | |
| **total** | **1,066,500** | |

All six shards readable, `unknown_state = 0` on every one — so the additive column
migration succeeded everywhere and no row's quarantine state is uncertain.

**Schema verified after the run:** all three columns exist on all six shards as
`quarantine_reason text`, `quarantined_at bigint`, `quarantine_batch text`, all
`is_nullable = YES`, all `column_default = NULL`, and
`SELECT COUNT(*) WHERE quarantine_batch IS NOT NULL` returns **0 on every shard**.

**APPLY was refused** (HTTP 403 `apply_not_authorized`, `wrote_anything: false`,
`rows_deleted: 0`) and unquarantine was refused (HTTP 403 `unquarantine_disabled`).


`QuarantineState` has three variants, and **only one is eligible**:

| state | meaning | eligible? |
|---|---|---|
| `Clear` | positively read as not quarantined | **yes** |
| `Quarantined` | positively read as quarantined | no |
| `Unknown` | the state could **not** be determined | **no** |

The fail-safe is the third row. An unreadable column, an unreachable shard, or a failed
read yields `Unknown`, and `is_eligible()` returns `false` for it. Uncertainty never
silently becomes trust. `from_columns` distinguishes `Ok(None)` (column exists, value NULL
→ clear) from `Err(_)` (column unreadable → unknown) precisely so this cannot collapse into
"unreadable means fine".

A dry-run over an unreadable shard is reported as **not safe to apply** — rows there were
never examined, so the candidate set would be incomplete.

## F. Idempotency

Two independent guarantees:

1. **In the selector.** A second dry-run selects the *same* rows — the predicate is
   unchanged — but reports them all as `already_quarantined`, so `would_be_touched == 0`.
2. **In the writer.** The apply `UPDATE` is gated by `WHERE quarantine_batch IS NULL`, so a
   row already carrying a batch is never rewritten. Running the same batch twice leaves the
   second run nothing to do, regardless of the first guarantee.

Neither guarantee depends on the other, so a change to one cannot silently remove
idempotency.

## G. Audit record format

Produced for dry-run and apply alike, with the predicate rendered **from the struct that
applied it**, so the record cannot drift from the behaviour.

```jsonc
{
  "batch":            "incident-2026-10-manual-teach",
  "operator":         "operator",              // authenticated principal
  "at":               1760000000,              // unix seconds
  "predicate":        "category = 'manual_teach' AND rl_reward_score = 1.2 AND frequency_count = ANY",
  "reason":           "historical_ingestion_anomaly_pending_provenance",
  "dry_run":          true,
  "rows_examined":    1070757,
  "rows_selected":    1066500,
  "rows_quarantined": 0,
  "rows_skipped_already_quarantined": 0,
  "rows_skipped_unknown_state":       0,
  "rows_skipped_not_matching":        4257,
  "shards":           [ { "shard": "shard1", "quarantined": 0, "errors": [] } ],
  "errors":           [],
  "rows_deleted":             0,   // always 0
  "content_fields_modified":  0    // always 0
}
```

`rows_deleted` and `content_fields_modified` are recorded on **every** operation *because
they are always zero*. Stating them makes "metadata-only" provable from the record rather
than a promise about the code; `was_metadata_only()` asserts both.

## I. Anything ambiguous about provenance

Stated plainly, because B.8 must not convert an open finding into a closed one.

- **The writer is still unidentified.** Nothing in B.8 narrows that. Quarantine marks the
  *population*, not an actor.
- **There are no per-row provenance columns to consult yet.** The
  `Acquisition`/`Verification` model from B.7 exists in Rust and is logged on every write,
  but it is **not persisted per row**. So `human_learning_vectors` carries no recorded
  acquisition mechanism for these 1,066,500 rows, and the predicate has to infer the
  anomaly from the *observable* co-occurrence in §B rather than read a recorded one. The
  predicate is therefore **evidence-based, not provenance-based**, and says so rather than
  implying a provenance record exists.
- **`kind` was not used.** It is `semantic` for the whole table and carries no signal.
- **`last_updated` was not used.** It is a time, not an author.
- **Absence of a code path is not proof of intent.** §B relies on "no path in this
  repository writes `1.2`", which establishes that the writer is external. It does not
  establish intent, and it does not establish that the content is factually wrong — only
  that its origin is unresolved. That is exactly why the reason string describes the
  evidence rather than the verdict.
