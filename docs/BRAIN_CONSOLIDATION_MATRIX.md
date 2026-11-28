# BRAIN CONSOLIDATION MATRIX

**Purpose:** the crosswalk between the legacy engine and the cognitive layer, the
target architecture, and the ordered migration plan.

**Guiding decision (approved):** `HumanBrainEngine` is **not deleted**. It becomes
a lower-level **service/provider layer**. `BrainEngine` becomes the **only
cognitive authority** — the single implementation of conversation, planning,
agency, and learning orchestration.

---

## 1. Target architecture

```
                    ┌─────────────────────────┐
                    │       ATLAS BRAIN       │
                    │       BrainEngine       │
                    │  cognition / decisions  │
                    │   planning / agency     │
                    │  conversation / learn   │
                    └────────────┬────────────┘
                                 │
          ┌──────────────────────┼──────────────────────┐
          ▼                      ▼                      ▼
   ┌──────────────┐       ┌──────────────┐       ┌──────────────┐
   │ ModelRouter  │       │MemoryManager │       │ ToolRegistry │
   └──────┬───────┘       └──────┬───────┘       └──────────────┘
          │                       │
    Remote / Local          Working/Episodic/
    model backend           Semantic/Procedural
          │                       │
          └──────────┬────────────┘
                     ▼
             ┌───────────────┐
             │ Data/Storage  │
             │ + Transformer │  ← HumanBrainEngine (provider layer)
             │ backend       │
             └───────────────┘
```

## 2. Capability crosswalk

Every capability gets exactly one owner.

| Capability | Before | After | Action |
|---|---|---|---|
| Conversation | `chat()` **and** `think_routed` (2 impls) | `think_routed` only | delete `chat()`, delegate route |
| Local generation | `native_rust_inference` **and** `TransformerLanguageModel` | `TransformerLanguageModel` via `LocalBackend` | delete duplicate + endpoint |
| Answer confidence | 3 meanings sharing one word | documented, disjoint meanings | clarify docs |
| Memory store | `human_learning_vectors` (1 table) | unchanged | none needed |
| Memory layers | `kind` column + RAM buffers | unchanged | none needed |
| Embedding | `compute_embedding` | unchanged (reused by design) | none |
| Tools | `ToolRegistry`, 10 builtins | unchanged | none |
| RSS ingest | private method + hardcoded loop | `rss_ingest` Tool | migrate |
| Experience (small) | `Experience` (RAM) | `ActionOutcome` (RAM) | rename |
| Experience (durable) | `ExperienceRecord` | unchanged | none |
| Teaching → training | **no bridge** | teaching emits `ExperienceRecord` | add bridge |
| Checkpoints | hashes only, not loadable | hashes + persisted weights | add persistence |
| Promotion | bookkeeping only | promotion ⇒ loadable base | make real |
| GC | `category` axis only | `category` + `kind`, protected set | reconcile |
| Boot seed | duplicates on every boot | idempotent | fix |

## 3. Explicitly NOT changed

- **No new memory system.** `human_learning_vectors` stays the single store.
- **No memory rewrite.** `MemoryRetriever` already is the four-layer facade.
- **No router rewrite.** It already owns backend selection.
- **No tool rewrite.** The registry is already the only tool path.
- **Legacy teaching routes are kept**, not deleted — they are the only
  human-feedback interface and the richest source of `HumanAuthored` signal.
- **`/brain/{train,eval}` keep driving `transformer_handle()`**, because that is
  the production weights handle. The pipeline's checkpoint model is separate and
  its continuity is fixed in Step 6.

## 4. Defect register closed by this migration

| ID | Defect | Severity | Step |
|---|---|---|---|
| D1 | Second conversation oracle (`chat()`) | High | 2 |
| D2 | `native-chat` exposes a router substep | High | 3 |
| D3 | Boot seed duplicates ~45 rows/restart | High (data) | 4 |
| D4 | `persistence.rs` dead code + `rusqlite` dep | Medium | 7 |
| D5 | `Experience` vs `ExperienceRecord` name collision | Medium | 7 |
| D6 | Three unrelated "confidence" meanings | Medium | 7 |
| D7 | GC blind to the `kind` axis; taught rows deletable | Medium (data) | 7 |
| D8 | Teaching never becomes training signal | High (capability) | 5 |
| D9 | Promotion not loadable after restart | High (capability) | 6 |
| D10 | `dataset_hash` mislabels explicit corpora | Medium (provenance) | 6 |

## 5. Migration order and rationale

| Step | Change | Risk | Reversible |
|---|---|---|---|
| 1 | Inventory docs (this set) | none | n/a |
| 2 | `/human-brain/chat` → `think_routed`; delete `chat()` | medium | yes |
| 3 | Remove `native-chat` endpoint + `native_rust_inference` | low | yes |
| 4 | Idempotent boot seed | low | yes |
| 5 | Teaching → `ExperienceRecord` bridge | medium | yes |
| 6 | Persist + verify + restore checkpoint weights; fix `dataset_hash` | medium | yes |
| 7 | Naming, RSS Tool, GC reconciliation, delete `persistence.rs` | low | yes |

Order matters: Step 4 must precede Step 5 (otherwise every boot injects duplicate
experience records), and Step 6 must precede any real training campaign
(otherwise promotion is not loadable).

## 6. Evidence required at each step

- **Step 2/3** — `cargo test` green; `/human-brain/chat` still returns `reply`,
  `memory_used`, `total_insights` for the existing clients.
- **Step 4** — a second boot writes **0** new seed rows.
- **Step 5** — a taught fact appears in `/learning/status` as eligible, with
  `source=human_authored` and `verification=user_approved`.
- **Step 6** — after promote + process restart, the production checkpoint's
  weights file loads and its re-hash equals `CheckpointMeta.content_hash`.
- **Step 7** — `cargo test` green; `cargo build` with the `rusqlite` dependency
  removed.

## 7. What was actually changed

| Step | File(s) | Change |
|---|---|---|
| 1 | `docs/OLD_BRAIN_INVENTORY.md`, `docs/NEW_BRAIN_INVENTORY.md`, `docs/BRAIN_CONSOLIDATION_MATRIX.md` | new — this set |
| 2 | `main.rs`, `human_brain.rs` | `/human-brain/chat` now calls `think_routed` and records the same `ExperienceRecord`; `HumanBrainEngine::chat()` deleted |
| 3 | `main.rs`, `human_brain.rs` | route `/human-brain/native-chat` removed; `native_rust_inference()` and `online_train_enabled()` deleted (the last silent weight-mutation path) |
| 4 | `main.rs`, `human_brain.rs` | `SEED_MARKER` guard + `record_insight_ok` / `record_conv_pair -> bool`; the marker is written only when rows actually landed |
| 5 | `main.rs` | `observe_teaching()` bridge; `/human-brain/teach` and `/conv-pair` now emit `ExperienceRecord` with `HumanAuthored` + `UserApproved`, and return the eligibility in their responses |
| 6 | `learning/checkpoint.rs`, `learning/pipeline.rs`, `main.rs` | verified weight persistence (`save_weights`/`load_weights`/`weights_loadable`); `/learning/train` restores production weights when the config matches and reports `base_source` otherwise; `hash_corpus()` fixes `dataset_hash`; `/learning/status` reports loadability |
| 7 | `learning/experience.rs`, `brain/brain.rs`, `learning/mod.rs`, `learning/model.rs`, `brain/state.rs`, `learning/router.rs`, `storage_gc.rs`, `tools/builtins/ingest.rs`, `tools/mod.rs`, `Cargo.toml`, `human_brain.rs` | `Experience` → `ActionOutcome`; "confidence" disambiguation; `rss_ingest` Tool; GC made `kind`-aware, reward-protecting and dry-run by default; `persistence.rs` + `rusqlite` removed; UTF-8 slicing panic in the RSS item trimmer fixed |

### New tests added

| Test | File | Asserts |
|---|---|---|
| `persisted_weights_round_trip_and_verify` | `learning/checkpoint.rs` | bytes written == bytes loaded |
| `tampered_weights_are_rejected_not_silently_loaded` | `learning/checkpoint.rs` | a corrupted file fails by name |
| `a_missing_checkpoint_errors_instead_of_falling_back_to_a_fresh_model` | `learning/checkpoint.rs` | absence is an error, not a silent fresh init |
| `a_saved_checkpoint_reports_itself_loadable` | `learning/checkpoint.rs` | loadability is queryable |
| `corpus_hash_is_order_and_duplicate_independent` | `learning/pipeline.rs` | corpus identity is stable |
| `the_corpus_hash_is_not_the_replay_hash` | `learning/pipeline.rs` | the two provenance hashes are distinct |

### Still open (deliberately not done here)

- **Boot-time install of the pipeline's checkpoint into the production
  transformer** is NOT enabled. The pipeline trains a 260-vocab / 64-dim / 3-layer
  model, while `brain_weights.bin` is a different shape. Installing mismatched
  weights would be silent corruption, so `/learning/train` refuses by name
  (`base_source` says `CONFIG MISMATCH`). Making this real requires the production
  model to be trained *by the pipeline*, which is a capacity decision, not a
  consolidation one.
- **The existing ~9,600 rows** are not retro-converted into `ExperienceRecord`s.
  Step 5 bridges *new* teaching. Converting history needs a review pass, because
  not every stored row is a correct training target — the eligibility rules exist
  precisely to avoid training on unverified material.


