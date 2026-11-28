# MEMORY INCIDENT — INGESTION INTEGRITY

**Status:** OPEN. Ingestion not yet frozen.
**Measured:** 2026-10-04, whole table, all six shards, read-only.
**Instrument:** `forensic_measure.py` (SELECT-only; refuses any non-read-only SQL).

---

## 1. What this replaces

An earlier forensic pass concluded *"95.74% of ATLAS's memory is synthetic teaching
text."* **That number was wrong**, and the reason it was wrong is the whole point of
this document.

The scanner behind it read rows `ORDER BY last_updated DESC` and was capped at
100,000 rows. Every write path stamps `last_updated`. So the "sample" was not a
sample — it was *the most recently written rows*, and on a 1,070,757-row table
100,000 rows is the newest **9.3%**. It described the part of the table that had just
been touched and was reported as a description of the whole.

The whole-table aggregate revises it **upward, not downward**: the synthetic
population is **99.60%**, not 95.74%. The lesson generalises:

> **A bounded scan ordered by recency is not a sample. It is a slice of whatever was
> written last, and it will look like the whole table unless the report says otherwise.**

`RewardSummary` and the `order` parameter now exist so this specific mistake cannot be
repeated silently.

## 2. The measurement

Read-only, whole table, six shards, server-side `GROUP BY`.

| Quantity | Value |
|---|---|
| rows | **1,070,757** |
| `SUM(frequency_count)` | 1,183,007 |
| reinforcement events (`SUM(freq) − rows`) | 112,250 |
| oldest / newest `last_updated` | 2026-08-03 → 2026-10-04T23:51:27Z |

### A trap in the reward total — corrected

`rl_reward_score` is a **`real` (float4)** column, and **PostgreSQL's `SUM(real)`
accumulates in float4**. Over ~376k rows per shard that loses real precision, and the
result changes with the chosen plan:

| form | value |
|---|---|
| `SUM(rl_reward_score)` (naive) | 1,285,353.68 |
| `SUM(rl_reward_score::FLOAT8)` (**correct**) | **1,284,006.05** |
| `value × count` per bucket (cross-check) | 1,284,006.00 |

The naive form is **+1,347.63 too high**, and — worse — it *moves between runs*. An
earlier draft of this document reported `1,285,000.1` from the naive form. That was
wrong. Cast the column to `FLOAT8` before summing, or derive the total from bucket
counts, which are exact.

**A changing total is indistinguishable from rows being modified.** That is not a
theoretical worry here: it produced a false alarm during this investigation (see §3).

### `rl_reward_score` distribution

| reward | rows | share |
|---|---|---|
| **1.2** | **1,066,500** | **99.60%** |
| 1.0 | 4,206 | 0.39% |
| 0.0 | **51** | 0.00% |

### `category` distribution

| category | rows | share |
|---|---|---|
| **`manual_teach`** | **1,066,500** | **99.60%** |
| `conversation` | 4,166 | 0.39% |
| `discovery` | 46 | 0.00% |
| `user_history` | 34 | 0.00% |
| `conv_pair` | 6 | 0.00% |
| `semantic` | 3 | 0.00% |
| `site_article` | 2 | 0.00% |

### The cross-tab that carries the finding

| category | rewarded | unrewarded | reinforced | single-write |
|---|---|---|---|---|
| **`manual_teach`** | **1,066,500** | **0** | 111,000 | **955,500** |
| `conversation` | 4,118 | 48 | 0 | 4,166 |

`manual_teach` and `reward = 1.2` are the **same 1,066,500 rows**. Every `manual_teach`
row carries a positive reward; none carries a zero.

### Column schema

```
rl_reward_score   type=real   DEFAULT=1.0   nullable=YES
```

## 3. Proven, inferred, unknown

Being precise here matters: this is the third revision of the finding and the first two
were wrong in different directions.

### Proven

1. **99.60% of rows are `manual_teach`** — 1,066,500 rows, measured over the whole
   table, not sampled.
2. **All 1,066,500 carry `rl_reward_score = 1.2` exactly**, and **955,500** of them have
   `frequency_count = 1`.
3. **No code path in this repository can produce that state:**
   - `INSERT_SQL` writes `rl_reward_score` as a literal **`0.0`**.
   - `apply_rlhf_feedback` **always** increments `frequency_count`, so it cannot leave a
     row at `freq = 1`.
   - The column default is **`1.0`**, not `1.2`.
   Therefore `reward = 1.2` at `freq = 1` was written by a writer that is **not in this
   codebase**.
4. **The template text is not on this machine.** `"learning models playbook"`,
   `"absolute dominance over generic"` and `"absolute loyalty"` appear nowhere except
   this repository's own documentation, quoting them.
5. **`/human-brain/teach` and `/human-brain/rlhf` have no authentication**, and CORS is
   `allow_origin(Any)`.
6. **`rl_reward_score` is caller-supplied and unvalidated** — `reward: f32` straight
   from the request body.

### A hypothesis this measurement REFUTES

The previous report proposed that the `1.2` came from `112,248` calls to
`/human-brain/rlhf`. **That is disproven.** The `112,248` figure is real, but it is the
*reinforcement surplus* (`SUM(freq) − rows`), and it is dominated by the 110,902 rows at
`freq = 2`. Those account for at most ~111,000 rows. But **1,066,500 rows** carry `1.2`,
and **955,500 of them were never reinforced at all** (`freq = 1`).

A path that always increments `freq` cannot produce `freq = 1`. The arithmetic that
looked like confirmation was a coincidence between two unrelated large numbers.

### Inferred (consistent, not proven)

- The **4,206 rows at exactly `1.0`** are consistent with an insert that *omitted*
  `rl_reward_score` and inherited the column default. Nearly all of them (≥4,118) are
  the `conversation` population.
- The **shard skew is far from uniform** — shard1 376,140, shard2 378,122, shard4
  158,128, shard6 55,124, shard5 53,114, shard3 50,129. That is a 7.5× spread under a
  hash (`byte-sum % 6`) that should be uniform, and is the signature of **generated text
  sharing a fixed prefix**, which pushes byte-sums into the same residues.

### An observed change this investigation CANNOT attribute

Between the first whole-table measurement and the next, two numbers moved:

| quantity | first measurement | later measurements |
|---|---|---|
| rows | 1,070,757 | 1,070,757 (**unchanged**) |
| `SUM(frequency_count)` | 1,183,005 | **1,183,007** |
| a row at `freq = 398` | 398 | **399** |
| a row at `freq = 547` | 547 | **548** |
| newest `last_updated` | 2026-10-04T16:57:48Z | **2026-10-04T23:51:27Z** |
| reward / category distribution | — | **identical** |

So: **two rows each had `frequency_count` incremented by 1**, no rows were added, and
nothing else moved. A `+1` on frequency with no insert is precisely the signature of
`apply_rlhf_feedback` — the RLHF path — which is the one writer that bumps
`frequency_count` without creating a row.

**The cause is not established.** Candidates, none confirmed:

- the RLHF path being exercised by something that predates the B.6 boundary;
- a background worker in a binary running the *pre-boundary* code;
- a writer outside this process entirely, with its own database access.

**Three consecutive measurements taken after that event show it has stopped**: rows,
`frequency_count`, and every distribution are now stable and reproducible across runs.
That is consistent with either "the writer has been stopped" or "the writer is
intermittent" — and this investigation cannot tell those apart from a snapshot.

This is recorded rather than dismissed because it is the one observation that argues the
writer may still have reach, and because the whole-table distributions are otherwise
pinned down by three independent runs.

### Unknown

- **Who or what wrote them.** Not this repository; not the `e:\intelligence` sibling
  (no `manual_teach` references there); not Docker-local. Its identity is **not**
  established.
- **Whether the generator still has access.** Until the write path is closed, assume it
  does.
- **The true composition of the non-`manual_teach` tail.** 91 rows beyond `conversation`
  is suspiciously small for two months of operation.
- **PostgreSQL audit history.** If logging was never enabled, the database *cannot* name
  the historical client. Do not assume it can.

## 4. What is right now

| claim | status |
|---|---|
| 95.74% of the table is synthetic | ❌ recency-biased sample; true figure is **99.60%** |
| The `1.2` came from `/human-brain/rlhf` | ❌ refuted — that path cannot yield `freq = 1` |
| A massive synthetic population is present | ✅ **1,066,500 rows**, measured |
| It is unsuitable for automatic training | ✅ `automatically_eligible == 0`, by construction |
| Every one of the 1,070,757 rows is malicious | ❓ **not established.** 4,166 `conversation` rows have not been shown to be contaminated |
| Any of it should be deleted yet | ❌ **no.** Not measured well enough, and deletion is irreversible |

The honest classification today:

> ATLAS's long-term memory contains a **massive, highly suspicious synthetic population
> that must be quarantined from learning, and preferably from retrieval, until it is
> classified.**

## 5. The mechanism — four defects that compound

None of these is sufficient alone. Together they form a loop.

### Defect 1 — the reward is caller-controlled

`/human-brain/rlhf` takes `reward: f32` from the request body. No bounds, no
validation, no authentication. `1.2` is not a score the system derived; it is a number
a client typed 1,066,500 times.

### Defect 2 — the reward drives retrieval ranking

```rust
// learning/retrieval blend
similarity + reward * 0.05 + ln(1 + frequency) * 0.02
```

| row | similarity | reward term | frequency term | total |
|---|---|---|---|---|
| forged (`reward=1.2, freq=2`) | 0.0 | +0.060 | +0.022 | **+0.082** |
| untouched (`reward=0.0, freq=1`) | 0.0 | 0.000 | +0.014 | +0.014 |

Measured real similarities are near **0.0**. So `+0.068` is not a tie-breaker — with
similarities clustered at zero, **the forged reward is effectively the entire ranking
signal.** Retrieval returns what carries the highest reward, and the highest reward is on
the synthetic population.

### Defect 3 — that same number protects the rows from deletion

`storage_gc` deletes only where:

```sql
AND COALESCE(rl_reward_score, 0) <= 0
```

Measured: **51 rows out of 1,070,757 satisfy it.** The collector has been effectively
inert for the entire life of the table, and the reason is the same number that promotes
the rows. One value, three jobs: **rank, shield, and (apparently) certify.**

### Defect 4 — feedback writes memory

`apply_rlhf_feedback` ends by calling `record_insight`. **Scoring a memory creates a
memory.** Even setting the incident aside, a feedback signal that mutates the store it
scores is a loop with no damping.

### And one architectural property that is not a defect but is the risk

Memory content retrieved into the model's context can function as **instructions**. The
stored playbook text is instruction-shaped (`"retaining absolute loyalty to…"`,
`"bypass restrictive software walls"`). A bad *fact* is a bad answer; a bad *instruction*
is a hijacked one. Both were observed reaching a live context.

## 6. The principle

> **Trust comes from how information was ACQUIRED — never from what it says, and never
> from what the caller claims about it.**

Two corollaries the codebase already half-implements but does not enforce on memory:

- **Memory content is not authority.** A row is data. Retrieving it from ATLAS's own
  database is not evidence that it should be obeyed.
- **Provenance is assigned server-side, by the acquisition path.** A client may *request*
  a category. It may not *grant* trust.

The foundations exist and are currently unconnected to `human_learning_vectors`:
`brain/decision.rs::reliability()` (*"where memory evidence came from — and therefore how
far it can be trusted"*) and `world/mod.rs::Provenance::{Observed, Inferred}`. Wiring those
into memory records is the actual repair.

Proposed ordering, strongest first:

```
own action's consequence   >  own observation  >  named human  >  external text  >  anonymous POST
```

## 7. The response, in order

Nothing is deleted, quarantined, trained on, or promoted until each step below is done.

### B.5 — measure honestly ✅ *(done)*

- Whole-table `GROUP BY` aggregate, read-only, all six shards.
- `RewardSummary` added to `learning/forensics.rs` so the distribution is a *first-class
  reported artifact* instead of something derived by hand from a biased scan.
- `ScanOrder::{Recent, Id}` added to `scan_page`, so a bounded scan can walk insertion
  order and reach populations the recency ordering structurally cannot.
- `ForensicFilter` added — `verdict`, `category`, `min_reward`, `max_reward`,
  `min_frequency` — so each population can be inspected on its own instead of letting one
  reward value monopolise the shortlist.

### B.6 — freeze ingestion ✅ *(done)*

Postpone the writer; do not merely delete it. An unavailable endpoint is reversible; a
deleted one loses the caller's identity. **Cleaning 1M rows while the writer is live
means the contamination returns.**

Implemented as **two deliberately redundant layers**:

1. **The substrate gate** (`human_brain::IngestionGate`) — the real guarantee. Every
   memory write in the process funnels through `record_insight` / `record_insight_ok` /
   `record_conv_pair` / `apply_rlhf_feedback`, and all four refuse before performing any
   I/O. `brain::store_kind` and the semantic layer route through the same funnel, so
   identity, world state and observations are covered too. A route added later is covered
   by default.
2. **The HTTP boundary** — a middleware returning `503 ingestion_frozen` with the reason,
   so a caller gets an explanation instead of a `200` that silently wrote nothing.

`ATLAS_INGESTION` is the switch: `open` resumes, and **anything else — including unset or
a typo — stays frozen.** The state is reported on `/health`.

Reads and `/learning/historical/report` are deliberately **not** frozen. A boundary that
blocks the instruments used to investigate the incident is not containment, it is a
blackout.

**Also completed here:** the six Neon credentials were removed from source. They were
hardcoded fallbacks in `human_brain.rs` — putting the passwords in the repository and in
git history. They are now configuration (`NEON_DB_1`..`NEON_DB_6`), read from the
environment, and `HumanBrainEngine::new` **refuses to start** if any is missing rather
than falling back to a compiled-in default. `.env.example` documents the shape.
**The exposed passwords still need rotating — that is a separate action.**

### B.7 — secure the surface ✅ *(done)*

Four changes, all made **while the boundary stayed closed**. Nothing was reopened.

**1. Authentication on every mutating path.** `ATLAS_API_TOKEN` presented as
`x-atlas-token` or `Authorization: Bearer …`. **Fails closed:** if the token is not
configured, every mutating route refuses rather than running open — a deployment that
forgot a secret must not be quietly writable. Comparison does not short-circuit on
length, so the token length does not leak through timing.

**2. Server-derived provenance** (`memory/provenance.rs`). One overloaded number became
three concepts that share no fields:

| concept | answers | determines trust? |
|---|---|---|
| `Acquisition` | HOW the bytes arrived: route, **server-derived** principal, timestamp, subsystem, mechanism, request id | **yes** |
| `Verification` | WHO checked it, when, on what evidence | **yes** |
| `LearningSignal` | WHAT the outcome was: observed reward, frequency, outcome | **no** |

`Provenance::trust()` reads acquisition and verification only. A test drives every field
of the learning signal across **3,840 combinations** — including `reward = 1.2`, the
incident's exact value — and asserts the trust level never moves.

`Acquisition` is a **required parameter** on all four write functions, so a write without
provenance cannot be expressed. Every write now logs its acquisition.

**3. Reward validation.** `validate_reward` accepts finite values in `[-1, 1]` and
**rejects everything else**. It rejects rather than clamps, deliberately: clamping `1.2`
to `1.0` would have silently accepted the exact value used on 1,066,500 rows.
`RankingWeights::default().reward` is now **`0.0`** — reward no longer promotes anything
in retrieval, and turning it back on is a deliberate act rather than a default.

**4. CORS narrowed.** `allow_origin(Any)` is gone. Origins come from
`ATLAS_CORS_ORIGINS`; with nothing configured, **no** cross-origin browser access is
permitted. `allow_headers(Any)` was replaced with an explicit list.

### B.8 — quarantine, not delete *(next)*


Additive, reversible columns (`quarantine_reason`, `quarantined_at`, `quarantine_batch`),
with retrieval and training **excluding quarantined rows by default**. This is the actual
protection, and it takes effect before anything is destroyed.

### B.9 — repair retrieval

A memory record carries an explicit trust state, and retrieval enforces
`ACTIVE + TRUSTED`. Quarantined material stays available for forensics without becoming
cognitive context.

### Only then — Phase C

Phase C is **paused, not cancelled.** Resuming it first would teach a developing system
that its own untrusted storage is authoritative:

```
WORLD → ATLAS learns → memory → retrieval → contaminated memory → ATLAS → more contamination
```

## 8. What this incident was worth

The forensic phase was built to answer *"can we train on the old memory?"*. It answered
that — and found something larger.

The earlier estimate of the synthetic population was off by a factor of ~111. More
importantly, the investigation exposed a **structural vulnerability**: a corpus that could
have silently become both ATLAS's training set and its cognitive context, ranked there by
a number the writer chose, and protected from removal by that same number.

> The correct response is not to make ATLAS learn faster. It is to make sure what ATLAS
> learns from is trustworthy first.



