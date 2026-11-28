# PHASE C0 — WIRING THE ENFORCEMENT PRIMITIVES

Status: **complete**. Tests: **366 passing, 0 failing, 2 ignored** (from 351 — +15, all
green, no regressions). Every other boundary in the system remains closed.

---

## The problem this phase exists to fix

Phases B.6 through B.8 built a set of correct enforcement primitives and connected
almost none of them to anything. The evidence was not a hunch; it was a compiler output:

| Symbol | Built in | Production callers, before C0 |
|---|---|---|
| `QuarantineState::is_eligible` | B.8 | **0** |
| `MIN_EXTERNAL_FRACTION` | earlier | reached only via `sample_train`, itself **never called** |
| `TrustLevel::may_train_on` | B.7 | **0** |
| `Eligibility::Quarantined` | earlier | **0** — never set for the actual incident |

The dead-code warning count was the only signal, and it was easy to read as untidiness.
It was not untidiness. **A guard no path executes is not a guard, it is a comment.**

The general lesson, which is why this phase is documented separately from B:

> Individual correctness is not enforcement. Every one of the primitives above had its own
> passing unit test. Unit tests are exactly what allowed the problem, because a function can
> be perfectly correct and completely unreachable at the same time.

A guard becomes real only when a **row** cannot travel from the database into a training
dataset without meeting it. That is a claim about composition, so C0 is verified by a
composition test (`src/learning/chain_tests.rs`) rather than only per-function tests.

---

## Step 1 — Quarantine exclusion in retrieval

Both paths, deliberately:

| Site | Predicate added |
|---|---|
| `human_brain.rs::retrieve_scored` → `sql_all` | `WHERE quarantine_batch IS NULL` |
| `human_brain.rs::retrieve_scored` → `sql_kind` | `AND quarantine_batch IS NULL` |
| `memory/semantic.rs` → ANN query | `AND quarantine_batch IS NULL` |

Wiring only the fallback would have been bypassed by whichever path happened to serve the
request, which is why all three carry the predicate.

**`IS NULL` is also the fail-safe form.** If the column does not exist the query errors, the
shard contributes nothing, and `unreadable` is incremented. Uncertainty yields *no* rows,
never *every* row.

---

## Step 2 — The trust floor, made policy

`TrustLevel::TRAINING_TRUST_FLOOR = SelfObserved`, and `may_train_on()` reads it.

This required a real decision rather than a mechanical one. The pre-existing rule
(`>= SelfVerified`) would have excluded ATLAS's own observations, since only a full
action→consequence cycle reaches `SelfVerified`. Observations are measurements, so they
qualify. Human-vouched external text still does not, because a vouch is an assertion and
assertions are not ground truth.

---

## Step 3 — Two gates in `ExperienceRecord::evaluate()`

- **GATE 1 — quarantine**, checked *first*, before any quality scoring. A quarantined row
  cannot earn eligibility through a high score, because the score is derived from the same
  untrusted content the quarantine exists to exclude. `Unknown` lands here too.
- **GATE 2 — acquisition trust**, firing only when provenance was *recorded*. An absent
  provenance is neither trust nor distrust, so records predating the field keep their
  behaviour.

---

## Step 4 — The `HistoricalRow` hole (the last real bypass)

This was the most serious remaining hole, and closing it was the point of the phase.

`HistoricalRow` carried no quarantine state, so `scan_filtered` classified a quarantined
row as `rewarded_awaiting_review` — **offered to a human as reviewable**. The 1,066,500-row
incident population would have been presented for approval wholesale, and `to_approved_record`
would have converted whatever was approved.

Fixes, in layers:

1. **`HistoricalRow.quarantine`** is a required field at every struct literal, so the
   compiler asks the question at each construction site. Its serde default is
   `Unknown{why:"the reader did not supply a quarantine state"}` — never `Clear`. Absence of
   evidence must not read as a clean bill of health.
2. **`Verdict::Quarantined` and `Verdict::QuarantineUnknown`**, both non-reviewable, both
   sorted below even `Empty`.
3. **Rule 0 in `classify()`** — quarantine is checked before emptiness and before negative
   human evidence, because it is not a quality judgement but a statement that the row may not
   participate at all.
4. **`human_brain::scan_page` returns `ScannedRow`**, which carries the state per row. The
   `SELECT` now names the three quarantine columns, so if they are absent the whole shard is
   reported unreadable rather than yielding rows whose state was never established.
5. **`to_approved_record` forwards the state onto the record**, so `evaluate()`'s Gate 1
   blocks it even if the route's verdict check is ever removed.

### The ordering subtlety that mattered

A quarantined row returns from `classify` **before** `seen.insert`, so it does not claim its
content key. If it did, the quarantined copy would mark every clean twin a `Duplicate` and
quietly remove legitimate rows from the shortlist — quarantine would then *delete* reviewable
memory as a side effect. This is asserted by `a_quarantined_copy_does_not_disqualify_a_clean_twin`.

---

## Step 5 — `MIN_EXTERNAL_FRACTION` at the actual dataset path

`/learning/train` called `in_split(Split::Train)` directly, so the production training path
never consulted the anti-collapse rule at all.

- `ReplayBuffer::check_external_fraction` — the rule, in **exactly one place**.
- `ReplayBuffer::training_dataset()` — the guarded replacement for `in_split(Split::Train)`,
  now used by `/learning/train`.
- `sample_train` calls the same helper, so the sampling and dataset paths cannot drift apart.
  Two copies of a guard is how one of them ends up weaker than the other — which is precisely
  how this guard came to be enforced only on a path nothing called.

---

## Step 6 — Diagnostics for a refusal

A refusal that cannot be read is indistinguishable from a bug. `AdmissionReport` and
`SampleRejection::reason()` exist so an operator can tell **"the guard fired"** apart from
**"the data is broken"** — a distinction the incident showed matters, because the original bad
data looked superficially *healthy*: high reward, high volume.

- `SampleRejection::code()` — a stable machine-readable code.
- `SampleRejection::reason()` — a full explanation; for `TooLittleExternalData` it names the
  anti-collapse guard explicitly and says the refusal is the system declining to damage itself.
- `AdmissionReport` — `admissible`, `external_fraction`, `required_external_fraction`,
  `by_source`, and `reason`. Surfaced on `GET /learning/status` **before** a run is attempted,
  and returned by `/learning/train` under `stage: "dataset_admission"`.
- `ForensicReport.quarantined_withheld` — the withdrawn population's size, visible without
  having to add buckets up.

**`admission()` folds in emptiness.** An empty buffer passes the external-fraction rule
vacuously, so reporting `admissible: true` for one would be technically true and actively
misleading. `NotEnoughExamples { want: 1 }` is used in that case, where `want` states the
requirement being tested ("at least one example exists") rather than a batch size.

---

## Step 7 — The composition test

`src/learning/chain_tests.rs` walks the whole chain, and is the artifact that distinguishes C0
from B.8. It asserts that a row dies at a *specific* layer and that a row which should pass
does pass — because a guard that refuses everything is as broken as one that refuses nothing,
and is easier to mistake for success.

| Test | Chain asserted |
|---|---|
| `a_quarantined_incident_row_cannot_reach_the_training_dataset` | read → classify → review → evaluate → replay → dataset, all six layers |
| `an_unknown_quarantine_state_travels_the_whole_chain` | the fail-safe half: `Unknown` ≡ `Quarantined` everywhere |
| `a_whole_quarantined_population_yields_nothing` | 250 rows, zero shortlisted, zero entering replay |
| `self_generated_data_alone_is_refused_as_a_training_set` | 40 eligible self-generated examples → dataset refused |
| `reviewer_approved_external_rows_lift_the_anti_collapse_block` | the guard is satisfiable: the legitimate route out |
| `vouched_external_text_cannot_enter_replay_to_satisfy_the_fraction` | GATE 2 closes the loophole in the anti-collapse floor |
| `an_anonymous_write_cannot_enter_replay_either` | the incident's write shape |
| `every_retrieval_path_excludes_quarantined_rows_in_sql` | the one layer needing a live database |

### Why one test is static

`every_retrieval_path_excludes_quarantined_rows_in_sql` uses `include_str!` rather than
executing the SQL, because exercising the retrieval path needs a live Postgres with pgvector
and this repository has no such fixture. **This is weaker than an execution test and much
stronger than nothing.** The specific regression it guards is a refactor that drops the
`quarantine_batch IS NULL` clause, which would silently re-admit the entire quarantined
population into cognitive context. The clauses are compiled into the assertion, so deleting one
fails the build. The limitation is stated in the test itself rather than left implied.

---

## Step 8 — Build determinism

The Dockerfile's two `sed -i` commands rewrote `src/human_brain.rs` during the build, so the
deployed binary was not necessarily built from the reviewed source.

Both were already **silent no-ops** — `Duration::from_secs(360)` and `own_sources` no longer
appear anywhere in the tree (0 matches each), so the seds were doing nothing while remaining
capable of corrupting the source the moment those shapes reappeared.

- Cadence and feed list moved to configuration: `ATLAS_INGEST_INTERVAL_SECS` (floored at 30s,
  so a typo cannot turn the ingest loop into an unbounded write generator — the failure the
  original sed existed to prevent) and `ATLAS_INGEST_FEEDS`.
- **Determinism guard added**: `sha256sum` of every `.rs` file before and after compilation,
  compared with `diff`. A future build-time source mutation fails the build instead of silently
  shipping a different binary.

Executed `sed` commands in the Dockerfile: **0**. Statically verified, but not yet validated by
a real `docker build` (no daemon available in this environment).

---

## Honest limits of this phase

- **The retrieval exclusion is statically tested, not executed.** See above.
- **`docker build` was not run.** The determinism guard is present and unexecuted.
- **`pipeline::sample` is still unreachable.** It wraps `sample_train`, which now shares its
  rule with the dataset path, but nothing calls `sample` itself. Harmless, still dead.
- **`mark_used` is still unreachable**, so `used_count` never advances and `sample_train`'s
  least-used bias never engages. Out of C0's scope; recorded so it is not mistaken for done.
- **Quarantine metadata is still not applied.** B.8's dry run measured 1,066,500 candidates and
  the APPLY route remains refused (403). C0 makes the exclusion *effective the moment the
  metadata exists*; it does not create it.
- **`.env`, `.consolidation_backup/` relocation, and the two unused dependencies (`tower`,
  `thiserror`) remain untouched.** Authorised, but deliberately staged after C0.

---

## Verification

```
cargo check --all-targets   -> Finished, 0 errors
cargo test  --all-targets   -> 366 passed; 0 failed; 2 ignored
```

+15 tests over the pre-C0 baseline of 351, all green, no regressions. Every one of the 15 was
confirmed to have actually executed by name, rather than inferred from the count.

## Remaining dead code (50 warnings)

Still unwired: `brain::store_kind`, `learning/model.rs` trait methods, `world::clear`/`about`,
`learning/pipeline::sample`, `learning/record::mark_used`, `cognition/agency::{Tick, run}`,
`learning/forensics::RewardSummary::{zero_reward, negative_reward}`, and perception's
`all_sensor_readings`.

**None of the symbols this phase set out to wire remain in the dead list.** That is the
mechanical check that the wiring described above actually landed, and it is the same check whose
failure identified the problem in the first place.
