# PHASE B — DATA FORENSICS OVER EXISTING MEMORY

## 1. The question

Not:

> "How do we train on the ~9,600 existing rows?"

But:

> **"Which of ATLAS's past experiences are trustworthy enough to become learning
> examples?"**

The difference is the whole point. The historical table is a **memory**, not a
**curriculum**. It is *evidence*, and the existing eligibility system decides what
evidence is strong enough to learn from.

## 2. The finding

`human_learning_vectors` stores **no verification evidence**. It has `category`,
text, `frequency_count`, `rl_reward_score` and `last_updated` — and nothing that
says *"this was checked and found correct"*.

`ExperienceRecord::evaluate()` grants `Eligible` only on **positive verification
evidence** (or on a correction pair). A scalar reward is **not** verification: it
means "a human pressed a button", not "this content is right". Mapping a number
onto `VerificationResult` would be **inventing evidence** — exactly the fabrication
the learning pipeline was built to prevent.

So:

```
automatically_eligible == 0
```

This is the **result**, not a bug, and it is enforced by a test
(`nothing_in_the_history_is_automatically_eligible`) rather than merely asserted in
a comment. Nothing here is trainable as-is.

What the phase produces instead:

1. an honest **inventory** of what is in the table and why none of it can be used
   as-is, and
2. a ranked **review shortlist**, so a named human can vouch for specific rows —
   the only truthful route from history into training.

## 3. The taxonomy

Every row lands in exactly one bucket. Verdicts are checked in order of how strong
a statement they make.

| # | Verdict | Meaning |
|---|---|---|
| 1 | `empty` | Content below 12 characters — nothing to learn from |
| 2 | `human_rejected` | `rl_reward_score < 0`. Checked **before** duplicates, so a rejected row is never merely counted as a copy |
| 3 | `duplicate` | Content-identical to a row already seen in this scan |
| 4 | `rewarded_awaiting_review` | A real human reward signal exists. Highest-priority shortlist |
| 5 | `pair_awaiting_review` | Question/answer-shaped, correctness unknown |
| 6 | `auto_ingested` | Bulk external text of unknown quality (news/discovery/history) |
| 7 | `memory_only` | Everything else — no verification evidence, so it stays memory |

Two ordering decisions matter:

- **Negative evidence outranks duplication.** A row a human marked bad is
  *rejected*, not *counted as a copy of something else*.
- **`memory_only` is the default, not an error.** Most rows land here, and that is
  the correct outcome.

`is_reviewable()` deliberately excludes `empty` and `human_rejected`: there is
either nothing to look at, or negative evidence against the row. Reviewer time is
the scarce resource, so the shortlist is ordered `rewarded → pairs → memory_only`,
with deterministic tie-breaking (reward, then content key) so a list does not
reshuffle between calls.

## 4. The pipeline

```
existing rows (human_learning_vectors, 6 shards)
        │  HumanBrainEngine::scan_page(shard, offset, limit, order)
        │    order = Recent (newest first — a BIASED slice, not a sample)
        │            Id     (insertion order — reaches what Recent hides)
        ▼
classify each row  →  verdict + REASON   (pure, testable, no I/O)
        │                (run over the FULL stream, so duplicates stay duplicates)
        ▼
apply ForensicFilter  →  verdict / category / reward range / min frequency
        │
   ┌────┴─────────────────────────┐
   │                              │
 not reviewable               reviewable
 (empty/rejected/duplicate/     (rewarded / pair / memory_only)
  auto_ingested)                     │
   │                                 ▼
   ▼                        ranked + capped shortlist
 stays memory                          │
                    ┌──────────────────┴──────────────────┐
                    │                                     │
             human APPROVES                        human REJECTS
             (named reviewer)                      (reason recorded)
                    │                                     │
                    ▼                                     ▼
        ExperienceRecord                        NOT converted
        UserApproved + honest source            remains memory
                    │
                    ▼
        ordinary eligibility rules   ← NOT fast-tracked
                    │
                    ▼
             replay dataset
                    │
                    ▼
        production-architecture training   (Phase A)
                    │
                    ▼
     evaluation → regression gate → candidate checkpoint → production
```

## 5. Endpoints

| Method | Route | Purpose |
|---|---|---|
| POST | `/learning/historical/report` | Run the forensic inventory. Bounded scan (`max_rows`), per-verdict and per-category counts, the shortlist, `automatically_eligible`, plus a **whole-table `reward_summary`** |
| POST | `/learning/historical/review` | **The only route from history into training.** Requires `reviewer`; approves or explicitly rejects specific `row_keys` |

### Request body — `/learning/historical/report`

```jsonc
{
  "max_rows": 20000,             // bounded page size for the shortlist scan
  "shortlist": 100,
  "order": "id",                 // "recent" (default) | "id"  — see below
  "whole_table": true,           // default true: run the real GROUP BY
  "filter": {                    // omit for the whole table
    "verdict": "memory_only",    // any Verdict variant
    "category": "conversation",
    "min_reward": 1.0,
    "max_reward": 1.0,
    "min_frequency": 2
  }
}
```

### Why `order` exists

`recent` orders by `last_updated DESC`. **Every write path stamps `last_updated`**, so a
bounded scan under `recent` returns *the rows written most recently* — a biased slice, not
a sample. On a 1,070,757-row table a 100,000-row scan describes the newest 9.3% and cannot
see the rest at all. This produced a materially wrong conclusion once already (see
`MEMORY_INCIDENT.md` §1).

`id` walks insertion order, which is what lets a bounded scan reach the populations the
recency ordering structurally hides. `order` is a closed enum in the SQL builder — it is
never interpolated from caller text.

### Why `filter` exists

With 99.60% of a real table sitting on one reward value, an unfiltered shortlist is that
population and nothing else. `verdict`, `category`, `min_reward`, `max_reward` and
`min_frequency` let each population be inspected **independently**.

One invariant is load-bearing: **duplicate detection runs over the unfiltered stream.**
A row is a duplicate because it repeats earlier content, and that judgement must not change
depending on which subset an operator asked to look at — otherwise two filtered reports
would disagree about the same row. So every row is classified, and then filtered. The
report states both `scanned` and `filtered_out`, and `scanned + filtered_out` always equals
the input length.

### Why `reward_summary` exists

It is a **server-side `GROUP BY`**, not a histogram of the paged rows, so it cannot inherit
the recency bias. It reports the reward distribution, the category distribution, the
frequency distribution, `SUM(frequency_count)`, and the derived numbers that matter:

- `gc_immune_rows` / `gc_immune_fraction` — rows with `reward > 0`, i.e. rows
  `storage_gc`'s `WHERE rl_reward_score <= 0` predicate can **never** delete.
- `reinforcement_events` = `SUM(frequency_count) − rows` — how many extra reinforcements
  happened beyond each row's initial write.

A large `gc_immune_fraction` means the collector is inert. That is a property of the data,
and the report now says so instead of leaving it to be discovered.


### Why the review endpoint is shaped this way

- **A `reviewer` name is required.** An anonymous approval is not evidence, and
  "why is this in the training set?" must always be answerable.
- **The client supplies row *keys*, never content.** The server re-reads the table
  and matches by content key, so no client text is ever trusted as training
  material.
- **Approved rows are not fast-tracked.** They become `ExperienceRecord`s and pass
  through the *same* eligibility rules as live experience.
- **The source is derived from the row, not relabelled.** `conversation` →
  `UserProvided`, auto-ingested → `VerifiedExternalCorpus`, otherwise
  `HumanAuthored`. Marking every approved row `HumanAuthored` would destroy the
  provenance the anti-collapse logic depends on.
- **Rejected rows are recorded with a reason** and are not converted.

## 6. What is proven, and what is not

**Proven by test (10 new):**

| Test | Asserts |
|---|---|
| `nothing_in_the_history_is_automatically_eligible` | **the central invariant** — nothing self-certifies, and every row lands in exactly one bucket |
| `a_negative_reward_is_rejected_and_is_not_reviewable` | negative evidence outranks everything and removes the row from review |
| `a_positive_reward_is_shortlisted_but_never_auto_eligible` | a reward is not verification |
| `duplicate_content_is_counted_once_and_the_copy_is_flagged` | dedup works and is stated |
| `empty_content_is_excluded_and_is_not_reviewable` | trivial rows never reach a reviewer |
| `the_shortlist_is_deterministic_and_puts_rewarded_rows_first` | review order is stable and sensibly prioritised |
| `a_named_human_approval_produces_an_eligible_record` | the bridge actually produces trainable material |
| `an_approved_record_records_who_decided_and_which_row` | auditability end to end |
| `source_is_derived_from_the_row_not_relabelled` | provenance is preserved |
| `a_preview_never_splits_a_multibyte_character` | the earlier UTF-8 slicing bug does not reappear |

**Proven by test (11 more, B.5 instrumentation):**

| Test | Asserts |
|---|---|
| `reward_summary_counts_reinforcement_events_not_rows` | `SUM(freq) − rows` isolates reinforcement, not row count |
| `a_table_where_every_row_carries_a_positive_reward_is_fully_gc_immune` | the live incident in miniature: a positive reward on every row makes `storage_gc` inert |
| `add_n_is_identical_to_repeating_add` | the server-side `GROUP BY` path and the row path agree **exactly** |
| `an_empty_table_produces_a_summary_that_does_not_divide_by_zero` | no panic on an empty table |
| **`duplicate_detection_is_unaffected_by_the_filter`** | **the load-bearing filter test** — a duplicate is still a duplicate when its twin has been filtered out |
| `every_row_is_either_scanned_or_filtered_out` | `scanned + filtered_out == input.len()`, so a narrowed report cannot silently lose rows |
| `a_reward_range_isolates_one_population_from_another` | `min_reward` / `max_reward` select the intended populations |
| `a_min_frequency_filter_finds_reinforced_rows_only` | `min_frequency` isolates bulk-reinforced rows |
| `an_empty_filter_reproduces_the_unfiltered_scan` | adding a filter does not change the default report |
| `the_report_echoes_the_filter_it_applied` | a narrowed report is self-describing |
| `filtering_never_makes_a_row_automatically_eligible` | the central invariant holds under **every** filter |

**NOT proven, and stated plainly:**

- **The measurement was wrong once, and the cause was structural.** A bounded scan ordered
  by `last_updated DESC` is a slice of the newest rows, not a sample. Reading it as a
  description of the table produced a 95.74% figure whose true value is **99.60%**. The
  `order` parameter and `reward_summary` exist so this cannot recur silently — but any
  figure derived from a *paged* scan still carries that caveat. `reward_summary` does not,
  because it is a server-side aggregate.
- **No production training run has been executed on approved historical material.**
  Phase B builds the trustworthy input path; it does not demonstrate an
  improvement. That measurement is the next step, and it is a *separate* claim.
- **The scan is bounded.** `/learning/historical/report` reads up to `max_rows`
  (default 5,000) and `/review` matches by re-scanning. Beyond ~100k rows this
  needs a durable content-key column rather than a wider scan. Said out loud
  rather than hidden.
- **Approval quality is a human judgement.** The system can prove *who* vouched and
  *for what*; it cannot prove they were right.

## 7. What this makes possible

The honest claim after Phase B:

> ATLAS can now inventory its own memory, explain per row why that row is or is not
> trustworthy training material, refuse to train on any of it without a named human
> decision, and convert the approved subset into experiences that pass through the
> ordinary eligibility rules.

Combined with Phase A, the chain from history to production is now **complete and
audited** — and still not claimed to have made ATLAS better, because that
measurement has not been run.

