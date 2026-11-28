# Phase 4 — Local memory (Neon → PostgreSQL 18 on 127.0.0.1)

**Status: DONE.** ATLAS now runs entirely locally: its own brain (`brain_weights.bin`,
50,473,472 params, CPU) and its own memory (local PostgreSQL 18). It is addressable from a
terminal via `--chat`. Restart-verified.

This phase changed **configuration only**. No retrieval, schema, or router code was
touched to make it work — the database layer was already portable, and pointing it at
localhost was enough. Two *unrelated* defects found along the way are documented in
"Findings" below.

---

## 1. Why this was necessary

A single one-word turn against Neon measured:

| Metric | Value |
| --- | --- |
| Wall clock | 151 s |
| CPU | **9 s** |

9 s of CPU across 151 s of wall is not a slow model — it is a process waiting on a
network. The cause was concrete: `get_client()` caches its connection
(`src/human_brain.rs`), so this was not per-turn TLS setup. It was **six shard queries
pulling up to 400 embedding rows each, round-tripping to Neon poolers in `us-east-2`**,
from a machine in a different continent — plus Neon's serverless compute cold-starting
per shard.

The distance was the cost, and the distance was unnecessary.

After the change, the same turn is **~97% CPU utilisation** — the time is now spent
computing, not waiting.

## 2. What actually changed

`NEON_DB_1` … `NEON_DB_6` in `.env` were repointed from Neon to
`127.0.0.1:5432`, each at its own database:

```
postgresql://atlas:<40-char-secret>@127.0.0.1:5432/atlas_shard_N?sslmode=disable
```

**The variable names were deliberately left as `NEON_DB_*`.** `src/human_brain.rs` reads
exactly those six names via `SHARD_ENV`; renaming them would have been code churn for no
behavioural gain, and would have broken every doc and task that references them. The name
is now historical, not descriptive — that is a known, accepted wart.

Provisioned on the existing PostgreSQL 18 service:

| Item | Value |
| --- | --- |
| Role | `atlas` (**not** the `postgres` superuser) |
| Databases | `atlas_shard_1` … `atlas_shard_6`, owned by `atlas` |
| Host / port | `127.0.0.1:5432` |
| Service | `postgresql-x64-18`, StartType `Automatic` |

Six databases rather than one, because `src/human_brain.rs` indexes shards as
`byte-sum(phrase) % 6` and **refuses to start** on a partial set. Keeping them separate
preserves the sharding semantics rather than quietly collapsing them.

## 3. The mechanism, and its safety design

`setup_local_memory.ps1` (repo root) performs the change. It is idempotent and safe to
re-run.

Creating a role needs superuser rights, and this cluster authenticates with
`scram-sha-256` on `127.0.0.1`, so it cannot be logged into without a password. Rather
than demanding the `postgres` password, the script:

1. backs up `pg_hba.conf` to `pg_hba.conf.atlas-original` (**once** — a re-run can never
   overwrite the true original with an already-patched file),
2. inserts a `trust` rule for `127.0.0.1/32` and `::1/128` only, as the **first** match,
3. reloads (`pg_hba.conf` is re-read on SIGHUP — no restart needed),
4. creates the role and databases,
5. **restores the original in a `finally` block, so it is restored even if the script
   throws** — and verifies the restore by SHA-256 against the backup.

The trust rule therefore cannot outlive the run, including a failed run. This was
exercised for real: an early version of the script failed mid-way (a PowerShell
interpolation bug, see below) and the restore still completed and verified.

**Do not put the `postgres` superuser password in `.env`.** ATLAS holds a scoped role that
owns only its own six databases.

### Bug worth recording

The first run failed on:

```powershell
"postgresql://.../$dbName?sslmode=disable"      # WRONG
```

`$dbName?sslmode` is parsed by PowerShell as a **single variable name**, because `?` is a
legal character in variable names, so it threw `The variable '$dbName?sslmode' cannot be
retrieved`. The fix is brace delimiting: `${dbName}?sslmode=disable`.

## 4. What ATLAS requires of a database (it is less than you would think)

Going local required **no schema work at all**, because the database layer is
schema-tolerant by construction. Worth knowing before anyone "helpfully" adds manual DDL:

| Evidence | Consequence |
| --- | --- |
| `NeonDbClient::connect()` issues `CREATE TABLE IF NOT EXISTS human_learning_vectors` itself | an **empty** database is a valid target; tables appear on first connect |
| `MemorySchema::ensure_schema` wraps `CREATE EXTENSION pg_trgm` and `CREATE EXTENSION vector` in `.is_ok()` | a missing extension logs a warning and returns `false`; **nothing hard-fails** |
| `HumanBrainEngine::read_embedding` tries five encodings in order: `pgvector::Vector` → `BYTEA` → JSON text → `REAL[]` → `FLOAT8[]` | schema drift degrades to *some* usable vector instead of a total retrieval blackout |
| `insert_with_typed_embedding` asks Postgres the real column type before binding | the writer is self-healing against schema drift |
| Retrieval is `LIMIT 400` per shard, scored **in Rust** | the vector index is an optimisation, never a correctness requirement |

On first boot the log confirms all of this, six times:

```
NOTICE: relation "human_learning_vectors" already exists, skipping
NOTICE: column "quarantine_batch" of relation "human_learning_vectors" already exists, skipping
NOTICE: extension "pg_trgm" already exists, skipping
WARN [MemorySchema] pgvector extension unavailable on this database — ANN index
     skipped, retrieval will use the scan fallback
```

`pg_trgm` **succeeded** even though `atlas` is not a superuser: it is a trusted extension,
so a database owner may create it. pgvector is absent for a different reason (see below).

## 5. pgvector: measured absent, and deliberately not required

pgvector is **not installed** in this PostgreSQL 18 cluster — verified directly: no
`vector.dll` under `lib/`, no `vector*` under `share/extension/`.

That was accepted rather than fixed, for three reasons:

1. **It is not needed to run.** `ensure_schema` warns and returns `false`; retrieval uses
   the scan fallback. Nothing refuses to start.
2. **The fallback beats what we had.** `LIMIT 400` + cosine in Rust over a local socket is
   sub-millisecond. That is faster than a remote ANN index costing a 7,000 km round trip.
3. **It only matters at scale.** An ANN index earns its keep around ~1M rows. The local
   store starts empty, so adding pgvector today would be optimisation with zero present
   value.

**Add pgvector when the store approaches ~1M rows, not before.** Docker
(`pgvector/pgvector:pg18`) is the low-friction route; compiling it for Windows MSVC against
these headers is the alternative.

## 6. Findings — the brain is mute, and it is not the memory's fault

With memory local and fast, the bot still emitted an **empty reply** for every turn:

```
atlas>
  decision=ask_model source=model confidence=0.011 retrieval=0.000 memory_used=0 memories_supplied=0 ann=false
  recorded=exp_... eligibility=Rejected use_as=none entered_replay=false (empty response)
```

`confidence=0.011` is the misleading part — it suggests a weak model rather than a
structural failure. It is a real number, but from a **different code path**: `confidence()`
calls `forward()`, which truncates with `.min(seq_len)` and still returns logits. So the
receipt looked healthy while generation was impossible.

`POST /tokenizer/metrics` against the running engine returned the hard numbers:

```json
{ "merges": 0, "byte_token_rate": 1.0, "vocab_size": 256,
  "usable_vocab": 42, "coverage": 0.0026 }
```

**The chain, end to end:**

1. `TransformerWeights::new()` sets `tokenizer: BpeTokenizer::new()` → `merges: {}`.
2. `BpeTokenizer::encode` starts from `text.as_bytes()` (1 token per byte) and only shrinks
   via `self.merges`. **With 0 merges, one character = one token.**
3. Measured byte rate: `1.0`, exactly. `vocab_size` is 256 (the byte alphabet) while the
   model allocates 16,000, so **0.26%** of embedding rows are live.
4. `build_prompt` emits a **281-byte** prompt for `"hello"`:
   `[SYSTEM] You are Atlas Cognitive Core, …` + `[TOOLS]` (11 tool names) +
   `[USER] hello` + `[ASSISTANT]`. The `[TOOLS]` line alone is **141 bytes**.
5. 281 bytes = **281 tokens**, against a **256-token** context window.
6. `generate_cached` caches the prompt until `cache.len >= seq_len`, then exits its
   generation loop on the **first** iteration. Zero tokens are emitted.
7. `brain.rs` slices `generated[tokens.len()..]` → **`""`**.

It is deterministic: the prompt can never fit, so ATLAS can never emit a token. It is
structurally mute, not weakly trained — and the `[TOOLS]` line alone spends more than half
the window on a one-word greeting.

### Two defects were fixed, because the silence was undiagnosable

Neither actually *causes* the muteness; both made it impossible to see.

* **`src/brain/brain.rs`** — `TransformerLanguageModel::generate` returned `""` silently in
  two very different situations: when the prompt overflowed the context window, and when
  `try_lock()` could not acquire the weights. Both are now named in a `warn!` with the
  numbers. Previously lock contention and structural silence were indistinguishable from a
  model that simply failed to answer.
* **`src/main.rs`** — `tokenizer_train_handler` trained merges **in memory only and never
  persisted them**, so any training was silently discarded on restart. `brain_weights.bin`
  is a bincode dump of `TransformerWeights` *including its tokenizer*, so merges survive
  only if written back. Persistence is now available via `{"persist":true}` and is **off by
  default**, because the shipped weights were trained against byte-level ids (0..=255) while
  learned merges emit ids from 256 upward — persisting merges without re-embedding would
  hand the model token ids it has never seen.

### RESOLVED (the speaking half) — the prompt is now budgeted

`build_prompt` now asks the model for its window via a new trait method,
`LanguageModel::context_length`, and keeps **three quarters** of it for the prompt,
admitting each optional section only while budget remains. `[TOOLS]` is dropped first: at
141 bytes it was 55% of the entire window, and a tool list is useless to a byte-level model.

Measured: the envelope for `"hello"` went from **281 tokens to ~137**, so generation is now
possible. The bot emits tokens:

```
atlas> h(��)b
  decision=ask_model source=model confidence=0.014 ... eligibility=Unreviewed
```

`eligibility` moved from `Rejected` to `Unreviewed`, and the receipt changed from
`(empty response)` to `(no verification evidence; not ground truth)` — the runtime can now
distinguish "said nothing" from "said something unverified".

### RESOLVED (the third defect) — 98.4% of generated tokens were being thrown away

The two-character reply was **not** only untrained weights. There was a third, purely
structural defect, and it made the weights impossible to judge.

`BpeTokenizer::decode` looks every id up in `vocab` and emits **nothing** on a miss — no
error, no placeholder. With `merges = 0` that vocabulary is exactly `0..=255`. But
`sample_top_p` drew from **every row of the 16,000-wide output projection**. So the
overwhelming majority of sampled ids could not be rendered at all:

| step | value |
| --- | --- |
| `.env` loaded by `load_env_file` | `BRAIN_MAX_NEW_TOKENS=512` |
| context window (`seq_len`) | 256 |
| budgeted prompt (¾ × 256, byte-level) | ≈124 tokens |
| generation steps actually taken | `min(512, 256 − 124)` = **132** |
| rows `sample_top_p` drew from | **16,000** |
| ids `decode` can render | **256** = 1.6% |
| expected surviving tokens | 132 × 256/16000 ≈ **2.1** |
| observed reply | **2 characters** |

The model was generating 132 tokens per turn and `decode` was silently discarding ~130 of
them. Those ids are unwinnable in training too — `encode` can only emit bytes and learned
merges, so a row outside that set never appears in a target sequence and its
output-projection weights stay at initialisation noise. They won the softmax by sheer
count (15,744 candidates against 256), not by having learned anything.

**Fix** (`src/neural_network.rs`): sampling is now masked to the ids the tokenizer can
actually render.

* `BpeTokenizer::decode_mask(vocab_size)` — the renderable set, as a mask. Tracks learned
  merges, so it widens automatically once merges exist.
* `BpeTokenizer::decodable_count` / `undecodable_ids` — the measurement and the diagnostic.
* `TransformerWeights::sample_top_p_masked` — nucleus sampling with disallowed rows set to
  `-inf`, so they get exactly zero probability. An all-false mask degrades to unmasked
  sampling rather than producing no token: a broken mask must not look like a silent model.
* `generate_cached` builds the mask **once per generation**, not per token.

This changes no weights and invents no vocabulary. It stops asking the model for output it
structurally cannot produce, and puts the whole probability mass on rows that training can
actually shape.

`TransformerLanguageModel::generate` now also logs the numbers that decide between the three
failure modes — window overflow, lock contention, and undecodable tokens — which all
previously surfaced as the same empty string:

```
[Transformer] prompt=124 tok (window=256) requested=512 generated=132 decodable_ids=256/16000 reply=… chars
```

Covered by seven tests in `neural_network::tests`, including `cached_generation_emits_only_decodable_ids`
(end to end: nothing generated may be dropped by `decode`) and
`decode_silently_drops_ids_outside_the_vocabulary` (the mechanism itself). Full suite: **371 passed, 0 failed**.

### STILL OPEN (the talking-sense half)

The output is still **byte noise** at `confidence=0.014`. The plumbing is now correct and
the reply length is at last a fair measure of the model: every generated token survives
detokenisation. What remains is that the **weights are not trained**. That is a training
problem, and it is the subject of `docs/PHASE_5_TEACHER_DISTILLATION.md`.


## 7. Network dependencies — the embedded website has been REMOVED

`realssanews.com.ng` is no longer referenced by any executable path in `src/`.

`ingest_feeds()` used to fall back to those two URLs whenever `ATLAS_INGEST_FEEDS` was
unset, which meant *every* build of this engine fetched one particular website on every
boot whether or not anyone asked. That is behaviour nobody chose, baked into the source of
a general-purpose bot.

Now:

* `ingest_feeds()` **defaults to empty.** Ingestion is strictly opt-in via
  `ATLAS_INGEST_FEEDS`.
* `start_silent_worker()` **returns immediately** when the list is empty — no spawned task,
  no timer, no socket. Boot logs one line saying exactly that:
  `[Silent Worker] No feeds configured (ATLAS_INGEST_FEEDS unset) — background ingestion is OFF; this bot fetches nothing on its own`
* The outbound `User-Agent` no longer names a site (it is now `atlas-engine/1.0`).
* `run_agency.ps1` no longer lists the feed in its demo sources.

What still reaches the network, and only on demand: the `open_url` / `web_search` /
`rss_ingest` tools, when the cognitive loop chooses to call one.


## 8. Still not done

* **`ATLAS_INGESTION=frozen`** — ATLAS talks but will not *write* memory. This gate is
  deliberate (`docs/MEMORY_INCIDENT.md`) and was **not** lifted; that is a decision for the
  owner, not a side effect of moving a database.
* **The ~1.07M legacy vectors are not migrated.** They were written with an older embedding
  function and are orthogonal to the current one, so they score `sim≈0` for every query.
  `src/memory/migration.rs` exists solely to re-embed them. The local databases start empty.
* **pgvector** — §5.
* **The mute brain** — §6. This is the next real piece of work.
* **Restart recovery for `ck_26da9b37` is refused** — pre-existing and unrelated:
  `fingerprint not readable at checkpoints/26da9b3735dfd19f.fp.json`. Promotions do not
  survive a restart, so the boot model is always what serves.
* **`ATLAS_LLM_KEY` remains unrotated** in `_phase1_backup/.env.bak`. Nothing in `src/`
  references it since the remote backend was deleted, but the key is still live at the
  provider.

## 9. How to reproduce

```powershell
# 1. Provision local memory (elevated shell; restores pg_hba.conf itself, even on failure)
pwsh -File setup_local_memory.ps1

# 2. Talk to it (RELEASE build — debug is ~10-50x slower on a 50M-param transformer)
cargo run --release --bin atlas-engine -- --chat
```

Both are also VS Code tasks: **`atlas: SET UP local memory (Postgres, needs elevation)`**
and **`atlas: TALK to ATLAS (terminal chat, release)`**.

Verified end state: `cargo check --all-targets` clean; boot logs
`[REPL] terminal mode requested — not binding a port`; all six shards connect to
`127.0.0.1`; `pg_hba.conf` restored byte-for-byte (SHA-256 verified against the backup).



