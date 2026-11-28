# ARCHITECTURE CLEANUP INVENTORY

**Status:** INVENTORY ONLY. **Nothing removed.** Awaiting review of §B/§C.

> **The rule being applied:** *Remove architectural obstructions; preserve evidence and
> unknowns until they are understood.*
>
> "Obstruction" does **not** mean "inconvenient". A symbol that is unused because it is a
> breach of the canonical architecture is a candidate for removal. A symbol that is unused
> because the architecture has not yet been **wired** is a *finding about wiring*, not a
> removal candidate. §E separates the two, because conflating them would delete exactly the
> enforcement primitives this project just built.

## Method

Evidence sources, all mechanical rather than impressionistic:

1. `cargo check --all-targets` → **84 warnings**, of which the `never used` / `never read` /
   `never constructed` set is the compiler's own dead-code proof.
2. Regex scan of `src/**/*.rs` for each direct dependency from `Cargo.toml`.
3. Regex scan for every SQL write statement (`INSERT`/`UPDATE`/`DELETE`/DDL).
4. Module-declaration cross-check: every declared `mod` against every file on disk.
5. Repeated tree greps, with `target/` and `.consolidation_backup/` excluded.

## A. Dependency graph

```
                       main.rs  (composition root, 2795 lines)
                          │
      ┌───────────────────┼───────────────────┬─────────────────┐
      ▼                   ▼                   ▼                 ▼
  human_brain        brain::BrainEngine    memory::*        learning::*
  (storage:          (cognition: state,    (episodic,       (record,
   shards, scan,      attention, decision,  procedural,      pipeline,
   writes, ingest)    goals, store_kind)    working,         replay,
      │                   │                 retrieval,       checkpoint,
      │                   │                 semantic,        lifecycle,
      │                   │                 schema,          router,
      │                   │                 migration,       forensics)
      │                   │                 provenance,
      │                   │                 quarantine)
      └─────────┬─────────┴────────┬────────┴────────┬────────┘
                ▼                  ▼                 ▼
            tools::*           train::*          cognition::*
          (registry,        (backprop,        (agency,
           decision,         optimizer,        planning)
           builtins)         corpus, learn,
                             bench)
                │
                ▼
          neural_network  ← THE model (TransformerWeights)
                ▲
                │
          tokenizer, perception::*, world::*, identity::*, parser, img, proxy
```

**Canonical authority, one implementation per responsibility:**

| responsibility | authority | status |
|---|---|---|
| model | `neural_network::TransformerWeights` | single |
| cognition | `brain::BrainEngine` | single |
| memory | `memory::*` + `human_brain` storage | **two layers, by design** (see B-1) |
| world model | `world::WorldModel` | single |
| planning | `cognition::planning` | single |
| goals | `brain::goals` | single |
| tools/skills | `tools::ToolRegistry` | single |
| learning | `learning::pipeline` | single |
| training | `train::*` | single |
| experience | `learning::experience` (`ActionOutcome`) vs `learning::record` (`ExperienceRecord`) | **two, deliberately** (see B-2) |

## B. Findings, classified

### B-1 · Duplicate source tree — `.consolidation_backup/` · **PRESERVE-AS-EVIDENCE**

| | |
|---|---|
| **Location** | `e:\realssabot-main (1)\.consolidation_backup\` — `Cargo.toml` + `src/` |
| **Size** | 58 files |
| **Referenced** | **0 times** anywhere in the live project |
| **In the build?** | No. Not a workspace member; unreachable from the live `Cargo.toml`. |
| **Reason** | A full copy of the pre-consolidation architecture, including the deleted `persistence.rs` and the old `human_brain::chat`. |

**It obstructs nothing at compile time — but it obstructs every human and tool grep.** During
this incident it repeatedly polluted searches: `human_brain.rs:216` and
`.consolidation_backup/src/human_brain.rs:216` both matched.

**Recommendation:** move it out of the repository root rather than delete it —
`e:\atlas_archive\consolidation_backup_2026-10\`. That removes the obstruction while keeping
the pre-consolidation state as evidence, which is what it is.

### B-2 · `ActionOutcome` vs `ExperienceRecord` · **KEEP**

Not a duplicate. `learning/experience.rs` carries a header explaining the rename from
`Experience` and the distinction: `ActionOutcome` is volatile, in-RAM, and **cannot** reach the
replay buffer; `ExperienceRecord` is durable, provenance-carrying, and eligibility-checked. The
name collision that made every discussion ambiguous is already gone.

### B-3 · `brain/decision.rs` vs `tools/decision.rs` · **KEEP** (rename advised)

Same filename, unrelated responsibilities: `brain/decision.rs` is memory-evidence reliability;
`tools/decision.rs` is the model-proposes/runtime-disposes `Decision` protocol. Both live, both
used. **No code obstruction.** The *naming* obstructs reading — a rename (`brain/evidence.rs`,
`tools/protocol.rs`) would help, but it is cosmetic and carries rename risk for no functional gain.

### B-4 · Unused direct dependencies · **REMOVE**

| FILE | SYMBOL | REASON | DEPENDENCIES CHECKED |
|---|---|---|---|
| `Cargo.toml` | `tower = "0.5"` | `tower::` appears **0 times** in `src/`. `tower-http` is used; `tower` itself is never imported. | grep across all 61 `.rs` files |
| `Cargo.toml` | `thiserror = "2"` | `thiserror` **0 times**; `derive(Error)` **0 times**. Error types use plain `String`/`&str` and `anyhow`. | grep across all 61 `.rs` files |

The only two of 26 direct dependencies with zero references. Verified by name, not by guess.

### B-5 · Build-time source mutation in the `Dockerfile` · **DISABLE / REPLACE**

```dockerfile
RUN sed -i 's/Duration::from_secs(360)/Duration::from_secs(1800)/' src/human_brain.rs
RUN sed -i '/            let own_sources = \[/,/            \];/c\ ... ' src/human_brain.rs
```

The deployment **rewrites the source**, so the deployed binary differs from the repository. Two
problems:

1. **It is silent when it stops matching.** `sed` exits 0 whether or not the pattern matched. If
   either pattern has drifted, the build succeeds with a *different* binary and no error.
2. **`human_brain.rs` has changed substantially** — B.6, B.7 and B.8 all touched it. The
   `Duration::from_secs(360)` and `own_sources` shapes must be re-verified against the current
   file before the next deploy.

This is a real obstruction to the canonical architecture: configuration should be environment,
not text substitution on source. **Recommendation: DISABLE the seds; move the cadence and feed
list into `ATLAS_INGEST_INTERVAL_SECS` / `ATLAS_INGEST_FEEDS`; verify the deployed binary then
matches the committed source.** Not removed until the replacement is proven.

### B-6 · Deployment config now incomplete · **flag (enforcement already live)**

`fly.toml` `[env]` sets `PORT`, `RUST_LOG`, `ENGINE_BASE_URL` — but not `NEON_DB_1..6` or
`ATLAS_API_TOKEN`. Since B.6/B.7 the process **refuses to start** without the shard URLs and
refuses writes without the token. That is the intended fail-closed behaviour, but it means
`fly.toml` no longer describes a deployable configuration. A finding, not a deletion: the
required secrets need documenting, and `memory = "256mb"` may be tight for the transformer.

### B-7 · Four training entry points · **CONSOLIDATE (later) / already DISABLED**

| route | handler | machinery |
|---|---|---|
| `/learn` | `learn_handler` | `train::learn::train_and_prove` — a **proof harness** |
| `/learning/train` | `learning_train_handler` | `learning::lifecycle` — the production path |
| `/brain/train` | `brain_train_handler` | direct transformer step |
| `/tokenizer/train` | `tokenizer_train_handler` | tokenizer fitting |

All four are already frozen by the `learning_or_promotion` boundary. `/learn` is a development
proof tool exposed as a production route — the clearest CONSOLIDATE candidate. **Not removed:**
it is currently the only route that measures held-out improvement, which is the "did it learn"
evidence the roadmap needs.

### B-8 · Stale training code inside the model · **DEPRECATE (pending verification)**

| FILE | SYMBOL | EVIDENCE |
|---|---|---|
| `neural_network.rs:275` | `update_vocabulary`, `sample_next_token_id`, `sample_next_word`, `train_step`, `train_batch` | compiler: **never used** |
| `tokenizer/mod.rs:249` | `save`, `load`, `merges_sorted` | compiler: **never used** — tokenizer training is not persisted |
| `train/optimizer.rs:11,38` | field `lr`, `lr()`, `set_lr()` | compiler: **never read / never used** |
| `train/mod.rs:29` | fields `grad_norm`, `update_norm` | compiler: **never read** |

`TransformerWeights::train_step`/`train_batch` duplicate what `train::backprop` +
`train::optimizer` now do. Before removing, confirm `train::*` fully covers that ground — the
training path is exactly where a silent regression is least visible.

### B-9 · Untracked background writer · **DISABLE-FIRST (already done)**

The **silent RSS worker** inside `human_brain.rs` writes `site_article` rows with no route and no
caller. Found during the B.7 writer enumeration, not by inspection. It is now (a) gated at the
substrate and (b) tagged `Mechanism::ExternalIngest`. **Not removed** — a live capability that
must be re-enabled deliberately, never deleted to simplify.

### B-10 · Non-canonical route surface · **flag only**

`/render-page`, `/img`, `/proxy-page` are the legacy browser-engine surface (the package is still
named `realssa-engine` and described as a "Browser Engine" in `Cargo.toml`). They sit outside the
canonical loop but are a working, deployed capability. **Not an obstruction — a scoping question
for you.** Flagged, not classified.

## C. Summary of classifications

| class | count | items |
|---|---|---|
| **REMOVE** | 2 | `tower`, `thiserror` (unused deps) |
| **PRESERVE-AS-EVIDENCE** | 1 | `.consolidation_backup/` (move out of root, do not delete) |
| **DISABLE-FIRST** | 2 | Dockerfile `sed` surgery; RSS worker (already gated) |
| **DEPRECATE (verify first)** | 1 group | stale training code in `neural_network`/`tokenizer`/`optimizer` |
| **CONSOLIDATE (later)** | 1 group | four training entry points |
| **KEEP** | 3 | `ActionOutcome` vs `ExperienceRecord`; `brain` vs `tools` decision modules; browser routes |
| **No removal candidate** | — | **no dead modules, no orphan files, no duplicate brain, no duplicate memory system, no duplicate learning pipeline, no obsolete persistence, no conflicting model/goal ownership** |

**Only 2 items are safe to remove today, and they are both dependency declarations.** That is the
honest result: the consolidation work already done (Phases 1/A/B) appears to have removed the
duplication this audit was looking for, and what remains unused is overwhelmingly *API that has
not been wired yet* — which §E covers, because it is the opposite of an obstruction.

## D. Verification performed for this inventory

| check | result |
|---|---|
| `cargo check --all-targets` | **Finished**, 84 warnings, **0 errors** |
| unused direct dependency scan | 26 deps checked; `tower` and `thiserror` at 0 |
| `mod` declaration vs files on disk | **61 / 61 declared** — no orphan files |
| `.consolidation_backup` references | **0** |
| SQL writer inventory | 12 statements, unchanged since B.7 (`INGESTION_WRITE_SURFACE.md`) |
| full test suite | **343 passed / 0 failed / 2 ignored** (unchanged — no code was modified) |
| ingestion / learning / review boundaries | **still closed**, untouched by this audit |

**No file was deleted, moved, or modified by this audit.** The only artefact produced is this
document.

## E. Wiring gaps — the compiler's dead-code list is mostly NOT a cleanup target

This is the most important section, and it inverts the naive reading of the warning list.

**84 warnings; 75 of them are dead-code (`never used` / `never read` / `never constructed`), and
essentially all of those are `pub` API that the architecture *intends* to call but does not yet
call.** Deleting them would delete the enforcement primitives built during the incident. Each is
evidence of a **missing wire**, not of obsolete code.

### E-0 · Verified: the duplicate brain is genuinely gone

The audit's headline question — *are there two competing cognition implementations?* — resolves
to **no**, and it was verified twice:

- `HumanBrainEngine::chat` → **0 references**; the `native-chat` route → **0 references**.
- `native_rust_inference` → 3 references, **all of them tombstone comments** at
  `human_brain.rs:1714–1736` explaining why it was removed
  (`"byte-for-byte the same operation as …"`).

So `human_brain.rs` is storage + ingestion only, and `brain::BrainEngine` is the single cognition
authority. The remaining separation is *layering*, not duplication. A documented tombstone is the
right way to retire an implementation — it is why this audit could answer the question in one grep.

| FILE | SYMBOL | WHAT ITS NON-USE ACTUALLY PROVES |
|---|---|---|
| `memory/quarantine.rs:77` | `QuarantineState::is_eligible`, `label`, `unknown` | **B.8's retrieval/training exclusion is not wired.** This is the compiler confirming the gap I flagged, rather than me asserting it. |
| `memory/provenance.rs:203,440` | `TrustLevel::may_train_on`, `may_be_context` | Nothing consumes the trust level yet — provenance is recorded but not enforced on read. |
| `memory/provenance.rs:88,101` | `Verification::human_approved`, `rejected` | The review path does not yet construct a `Verification`. |
| `learning/replay.rs:105` | `MIN_EXTERNAL_FRACTION` | **The anti-collapse guard is defined but not enforced.** A correctness finding, high priority. |
| `learning/replay.rs:89` | `enum SampleRejection` | Rejection reasons are swallowed rather than surfaced. |
| `brain/brain.rs:186` | `store_kind` | The cognition → memory write path is unreachable. Nothing persists brain state through it. |
| `learning/model.rs:16,59` | `tokenize`, `detokenize`, `dim`, `embed`, `cosine` | The `LanguageModel`/`EmbeddingModel` trait surface is largely unused. |
| `cognition/agency.rs:59,145` | `struct Tick`, `fn run` | The autonomous loop is driven by the HTTP handler, not by its own tick type. |

**Recommendation: wire these, do not delete them.** `MIN_EXTERNAL_FRACTION` and
`QuarantineState::is_eligible` in particular are guards whose absence is a live risk, not a
tidy-up opportunity.

### E-1 · Two items the audit did create, and how to treat them

| FILE | SYMBOL | NOTE |
|---|---|---|
| `learning/forensics.rs:563` | `pub fn scan` | Became a dead wrapper in B.5 when the handler moved to `scan_filtered`. Kept as the documented unfiltered entry point with its own tests. **REMOVE candidate, low risk** — or keep as the stable default API. |
| `learning/forensics.rs:375` | `RewardSummary::{of, add, zero_reward, negative_reward}` | `of`/`add` are used by tests only; `zero_reward`/`negative_reward` are entirely unused. **KEEP** `of`/`add` (they are the cross-check path). `zero_reward`/`negative_reward` are a genuine REMOVE candidate. |

## F. Proposed removal order (for your authorisation)

Nothing below has been performed.

1. **`Cargo.toml`: remove `tower` and `thiserror`.** Lowest risk, highest confidence. Verify:
   `cargo check --all-targets`, full suite, `cargo tree` for a direct-`tower` requirement.
2. **`learning/forensics.rs`: remove `RewardSummary::{zero_reward, negative_reward}`.** Verify:
   suite (both are unused by tests, so no test change expected).
3. **Decide `pub fn scan`**: remove, or keep as documented default.
4. **`Dockerfile`: remove the two `sed` steps** and move the cadence/feeds to environment.
   Verify: `docker build` produces a binary byte-identical in behaviour to the committed source;
   startup verification with the new env vars.
5. **Move `.consolidation_backup/` out of the repository root** to an archive path. Verify: no
   reference count change (already 0), and that grep noise drops.
6. **Stale training code (B-8):** last, and only after proving `train::*` covers it.

**Order rationale:** each step is verified in isolation before the next begins, per the mandate's
"remove only what is demonstrably obsolete".


