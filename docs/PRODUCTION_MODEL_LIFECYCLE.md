# PRODUCTION MODEL LIFECYCLE (Phase A)

**Status:** implemented, `docs/BRAIN_CONSOLIDATION_MATRIX.md` §7 covers Phase 1
(consolidation); this file covers Phase A.

---

## 1. The gap this closed

The consolidation gave ATLAS **checkpoint persistence** but not **production-model
promotion**. Two different accomplishments, and conflating them would have been
the dangerous part:

| | Meaning | Status before | Status now |
|---|---|---|---|
| **Persistence** | A candidate's weights are written to disk, re-readable, hash-verified | ✅ done | ✅ done |
| **Promotion** | A promoted checkpoint becomes the model the runtime *thinks with*, and survives a restart | ❌ **registry bookkeeping only** | ✅ **real** |

Before Phase A, `/learning/train` could report `candidate_accepted: true` and a
promoted `production_checkpoint`, while the running Transformer carried on
unchanged — and the next training run started from a fresh initialisation
(`TransformerWeights::new(cfg)`). The registry described a model the runtime never
loaded.

## 2. Why the fingerprint gate is the centre of this phase

The specific failure that had to be prevented: the pipeline trains a
**260-vocab / 64-dim / 192-hidden / 3-layer** model, while the production model is
a **16,000-vocab / 512-dim / 1,536-hidden / 10-layer** (~50M parameter) model.
Installing one into the other is not a quality problem, it is a **correctness**
problem: at best a matmul fails, at worst the model produces confident garbage.

So a checkpoint may only become production if its **architecture fingerprint**
matches production exactly.

```
model_family · vocab_size · embed_dim · hidden_dim · num_layers · num_heads
head_dim · context_length · parameter_count · tokenizer_hash
```

Two decisions inside that list are worth naming:

- **`parameter_count` is summed from the real tensors**, not derived from a
  formula. A formula would be a second, silently-drifting source of truth: if the
  layer implementation changed, a formula would keep reporting the old shape and
  the gate would pass models that no longer match.
- **`tokenizer_hash` is part of the fingerprint.** Two models with identical
  shapes but different tokenizers are *not* interchangeable — the same id decodes
  to a different string, so every learned token embedding would mean something
  else. Shape equality alone is not sufficient.

## 3. The gate

```
candidate architecture
        │
        ▼
  == production ?
     │       │
    NO      YES
     │       │
  REFUSE   evaluate
  (named     │
   diff)  regression gate
             │
        ┌────┴────┐
      reject   promote
        │         │
        ▼         ▼
    quarantine  production
                 │
            persist → atomic swap → boot file
```

The gate runs at **three** points, all before anything is mutated:

| Point | Where | Why there |
|---|---|---|
| Candidate registration | `ModelRegistry::set_candidate` | An uninstallable candidate never enters the registry, so it cannot be evaluated or mistaken for progress |
| Promotion release | `ModelRegistry::promote` | The candidate can also arrive by JSON deserialization and never pass `set_candidate` |
| Install | `ProductionModel::install` | The last line of defence, immediately before the swap |

Every refusal **names every differing field**, so one attempt reveals the whole
diff rather than one field at a time.

## 4. Install order — and why the order is the contract

`ProductionModel::install` does four things **in this order**:

| # | Step | Why it must be in this position |
|---|---|---|
| 1 | **Fingerprint gate** | Cheapest and most decisive. Refuse before paying for serialization or a disk write. |
| 2 | **Persist** (weights + fingerprint) | Disk is written **before** memory changes. A crash at any later point leaves a recoverable model, never a runtime whose memory and disk disagree. |
| 3 | **Atomic swap** | One assignment behind the model mutex, so no request can observe a half-updated model. |
| 4 | **Boot file** (`brain_weights.bin`) | The **same bytes** just written to the artifact, so a cold boot converges on exactly the installed model. |

Step 4 reuses the serialized bytes rather than re-serializing, so the artifact, the
boot file and the recorded `content_hash` are provably the same model.

A refusal performs **none** of steps 2–4. Nothing is mutated, and nothing is
written.

## 5. Endpoints

| Method | Route | Purpose |
|---|---|---|
| GET | `/model/production` | What is **actually serving** (fingerprint + description), plus whether the recorded production checkpoint is on disk and installable |
| POST | `/model/install` | Install by `weights_hash` or known `checkpoint_id`. Gate-only; refusal mutates nothing |
| POST | `/model/rollback` | Restore the previous **production model** (not just the registry) |

`POST /model/rollback` orders its work deliberately: load + gate the target, then
install into the live model, and **only then** move the registry. A failure
therefore leaves the registry still describing what is actually serving.

## 6. Training the production architecture

`/learning/train` gains `"production_architecture": true`:

- the config comes from `fingerprint.to_config()`, not a hardcoded shape;
- the **base is a snapshot of the live serving model** (`ProductionModel::snapshot`),
  which is stronger than continuing from a file — it is identical to what the
  runtime is using right now;
- the candidate therefore carries the production fingerprint and passes the gate;
- on `Promote`, the candidate is re-loaded **from the artifact just written**, so a
  successful install also proves the on-disk checkpoint is loadable.

Without the flag, the run targets the pipeline's own small model. That model is
still evaluable and its checkpoints still persist and verify — it simply records a
different fingerprint, which the gate correctly refuses. The response reports
`production_architecture`, `promoted`, `installed` and `base_source` so the
distinction is visible rather than implicit.

## 7. Restart recovery

At boot, after the pipeline is loaded:

```
registry.production exists?
        │
      yes ──► load_fingerprint (cheap, no model deserialization)
               │
          gate against the BOOT architecture
               │
            pass ──► load_verified → install (persist, swap, boot file)
               │
            fail ──► REFUSE, and log that the promotion does NOT survive
```

The refusal path is logged loudly on purpose: silently serving the boot model while
the registry claims otherwise is exactly the failure this phase exists to eliminate.

## 8. What this phase proves, and what it does not

**Proven (by test):**

| Test | Asserts |
|---|---|
| `a_fingerprint_is_stable_for_the_same_architecture` | fingerprints are reproducible |
| `a_different_shape_yields_a_different_fingerprint` | shape changes are detected |
| `the_tokenizer_hash_does_not_depend_on_map_iteration_order` | a real bug: HashMap iteration order is not stable across processes |
| `the_gate_refuses_a_shape_mismatch_and_names_every_field` | refusal is informative |
| `the_gate_accepts_an_identical_architecture` | no false refusals |
| `a_tokenizer_change_alone_is_refused` | same shape + different tokenizer is refused |
| `an_artifact_round_trips_with_its_fingerprint` | weights + fingerprint persist together |
| `install_refuses_a_mismatched_model_and_leaves_production_untouched` | a refusal mutates nothing |
| `install_swaps_the_model_and_updates_the_boot_file` | promotion reaches the runtime |
| `a_persisted_checkpoint_can_be_reloaded_and_installed_after_restart` | restart recovery works |
| `a_candidate_for_a_different_architecture_is_refused` | registry-level gate |
| `a_fingerprintless_candidate_cannot_be_registered` | unverifiable candidates are refused |
| `promotion_refuses_a_shape_mismatched_candidate` | release-point gate |

**NOT proven, and stated plainly:**

- The production model is still **not trained by the pipeline on real data**. Phase A
  makes it *possible* to install a promoted model; it does not yet demonstrate a
  measured improvement of the production model, because no production-architecture
  training run has been executed against a real corpus.
- The ~9,600 historical rows are still not converted into eligible experiences
  (Phase B).

The honest claim after Phase A is therefore:

> ATLAS can now train a candidate with the production architecture, evaluate it on
> held-out data, gate it on regression, install it into the running model, survive a
> restart on it, and roll back — with every step refusing rather than guessing when
> the architecture does not match.

It is **not** yet: "ATLAS demonstrably got better at its job."

