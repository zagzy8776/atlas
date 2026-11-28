# Phase LOCAL — one brain, its own memory

Status: **Phases 1–3 complete and verified. Phase 4 (memory) is now the blocking item.**

The goal of this phase is the one the architecture was always describing: ATLAS answers with
its own brain, remembers with its own memory, and can be spoken to from a terminal on the
owner's machine. Nothing in the answer arrives from a rented model.

---

## 1. The remote language model is gone

`ModelRouter` had two backends: an OpenAI-compatible endpoint (`claude-opus-5.5` at
`api.experientiallabs.ai`, configured by `ATLAS_LLM_URL` / `ATLAS_LLM_KEY`) in priority
position 1, and the local Transformer in position 2. The effect was that ATLAS's words came
from somebody else's datacenter, and the local model was a fallback that almost never ran.

**Removed entirely**, not disabled:

| Removed | Site |
| --- | --- |
| `RemoteLanguageModel` | `learning/router.rs` (struct, `from_env`, `request_body`, `with_temperature`, `LanguageModel`, `ModelBackend`) |
| `HttpTransport` trait, `ThreadedHttpTransport` | `learning/router.rs` |
| `parse_chat_completion` | `learning/router.rs` |
| Remote-first construction | `main.rs` (was `ModelRouter::new(vec![remote, local])`) |
| Six remote-provider tests | `learning/router.rs` |
| `FakeOpenAi` + 8 router tests built on it | `brain/brain.rs` (rewritten against an in-process backend) |
| `ATLAS_LLM_URL` / `_KEY` / `_MODEL` / `_TIMEOUT` / `_TEMPERATURE` | `.env`, `.env.example` |

`router.rs` went from 894 lines to 460. The router itself was kept: it is still the right
seam, because it lets the *serving* model be swapped — a retrained checkpoint, a different
architecture — without the cognitive layers learning that anything changed. It now has one
backend and says so.

`rust-transformer-v1` is the only backend, and it is real — verified at boot:

```
[Router] backend 'rust-transformer-v1' kind=local-transformer available=true
         :: brain_weights.bin (local Transformer, 50.47M params, CPU)
[Model]  Production architecture: rust-transformer-v1 vocab=16000 embed=512 hidden=1536
         layers=10 heads=8 head_dim=64 ctx=256 params=50473472
```

The old comment in `main.rs` claiming a 50M CPU model "cannot" carry the language has been
replaced with what the model actually is. The claim was never measured; the fingerprint is.

**Credential exposure.** `ATLAS_LLM_KEY=xpl_db14afb9…` sat in plaintext `.env`. It is
recorded as **exposed and must be rotated/revoked**. Nothing reads it any more.

---

## 2. Chat is addressable again — the `Inference` class

`/brain/chat` returned **503** while ingestion was frozen, because it was classified
`BoundaryKind::MemoryWrite`. That classification was checked against the code and was wrong
on both of its supports.

**Claim 1 — "chat records the turn as an `ExperienceRecord`."** True, and irrelevant: the
record goes into the in-process `LearningPipeline` buffer via `lp.observe`, not into the
database. Turning that buffer into training material is `/learning/train`, which is separately
classified `LearningOrPromotion` and remains frozen.

**Claim 2 — "`store_kind` → `record_insight` is reachable from the cognitive loop."** False.
`store_kind` (`brain/brain.rs:186`) has exactly one caller: `BrainMemoryStore::store`
(`brain.rs:153`), the WRITE method of the `MemoryStore` trait. Its only caller in the whole
tree is the **`memory_write` tool** (`tools/builtins/memory.rs:71`), reached through
`/tools/call` — still frozen. `think_routed` calls `store.search(...)`, a read.

The handler's real write surface, enumerated rather than assumed:

| Call | Where it writes |
| --- | --- |
| `observe` | working memory, `remember_event` → in-process `EpisodicMemory`, brain state, `ingest_world` → in-process `WorldModel` |
| `attend` | in-process attention state |
| `think_routed` | database **reads** only; single write verb is `remember_event` (`brain.rs:782`, in-process); never invokes tools |
| `lp.observe` | in-process learning buffer |

So freezing chat enforced nothing, while making the machine unaddressable. A boundary that
silences the subject of the investigation is a blackout, not containment — the same argument
that produced `OperatorReadOnly`.

`BoundaryKind::Inference` — **authenticated, not frozen, writes no memory row** — now covers
`/brain/chat` and its legacy alias `/human-brain/chat`. The alias had been unclassified, which
meant the identical capability was reachable with **no authentication at all** through that
name; it now requires the token like everything else.

`is_frozen_by_ingestion` was made an exhaustive `match` rather than `matches!`, so a future
variant must be classified deliberately instead of defaulting to "not frozen" — the direction
that leaks.

**What did NOT move:** `/tools/call`, `/memory/remember`, `/human-brain/teach`,
`/identity/revise`, `/learning/train`, `/model/install` and every other writer stay frozen.
`/brain/observe` also stays `MemoryWrite`: it is a separate handler that has not been audited
the same way, and an unaudited route defaults to closed.

---

## 3. Terminal mode — talking to it

```
cargo run --bin atlas-engine -- --chat        # or: atlas-engine --chat
```

Also `--repl`, `-i`, or `ATLAS_CHAT=1`. VS Code task: **atlas: TALK to ATLAS (terminal chat)**.

`src/repl.rs`. It is **not a second brain and not a prompt wrapper**. It reuses the `AppState`
the server builds — same `BrainEngine`, same retrieval, same local Transformer — so what you
read is what `/brain/chat` would have answered. The turn takes the same `think_routed` path;
no prompt template is invented for the console.

It calls the engine **directly** rather than over HTTP. That is in-process operator access,
equivalent to holding the process, so it needs no token. The HTTP boundary is untouched.

Every reply is followed by its **receipt**:

```
you> hello
atlas> ...
  decision=ask_model source=model confidence=0.412 retrieval=+0.003 memory_used=0
  memories_supplied=0 ann=false
  recorded=exp_... eligibility=Unreviewed use_as=none entered_replay=false
           (no verification evidence; not ground truth)
```

`decision`, `source`, `confidence` and `retrieval` are four different quantities and are
labelled separately, so an answer from memory is never confused with an answer from weights,
and `retrieval` is never read as trust. Turns are recorded as UNREVIEWED candidates exactly
as the HTTP handler does — talk is not evidence.

Commands: `/status`, `/memory <query>`, `/help`, `/quit`. `/memory` prints raw cosine
`sim=` per hit, because a store whose vectors were written by a different embedding function
returns near-zero similarity for *everything* — which reads as broken memory rather than a
broken index, and this is where that becomes visible.

The banner prints the model, the relevance policy, the ingestion boundary state and the
learning-pipeline counts. A console that hides its configuration invites mistaking a frozen
system for a silent one.

---

## 4. The blocker: memory still lives on Neon, and it is unusable interactively

Measured on a single `hello` turn, twice:

| Run | Wall | CPU | Outcome |
| --- | --- | --- | --- |
| default (`BRAIN_MAX_NEW_TOKENS=512`) | >520 s | 263 s | generation still running when stopped |
| `BRAIN_MAX_NEW_TOKENS=24` | 151 s | **9 s** | blocked; turn never completed |

The CPU column is the finding. **9 s of CPU across 151 s of wall** is not a slow model — the
process is waiting on the network. The first run also logged `Postgres connection closed:
connection closed`: Neon dropped the connection mid-retrieval.

So the brain is fast and the *rented database* is the bottleneck. Every `think_routed` call
begins with `self.retrieve(message)`, which fans out to the six Neon shards, and that is where
the turn spends its time and sometimes never returns.

This is what Phase 4 fixes, and it is now the critical path: **move memory into Docker
Postgres + pgvector on this machine.** After that:

- the freeze has outlived its purpose — it protected a cloud table from an unidentified
  writer, and both ends become ours;
- the ~1.07M legacy vectors still need **re-embedding** (`memory/migration.rs` exists solely
  for this: they were written with an earlier embedding function, and vectors from two
  different hash bases are effectively orthogonal, so similarity is noise for every one of
  them — visible as `sim≈0` in `/memory`);
- only then can `AnswerFromMemory` fire correctly, and only then is a real training run
  meaningful.

**Docker Desktop must be started.** The CLI is installed but the daemon is not running
(`npipe:////./pipe/dockerDesktopLinuxEngine` unreachable), so nothing in Phase 4 can run yet.

---

## 5. Verification

- `cargo check --all-targets` — 0 errors.
- `cargo test --bin atlas-engine` — **364 passed; 0 failed; 2 ignored.**
- Zero occurrences of `RemoteLanguageModel`, `ThreadedHttpTransport`, `ATLAS_LLM`,
  `remote-llm` or `parse_chat_completion` anywhere in `src/`.
- Live: REPL boots, prints banner and `/status` correctly, exits 0 (`repl1.out`).

New tests: `chat_is_authenticated_but_not_frozen`, `the_real_memory_writers_are_still_frozen`,
`the_inference_class_has_its_own_label` (`main.rs`);
`local_only_router_reports_local_and_counts_a_backend_that_cannot_answer` (`router.rs`);
seven rewritten router-reachability tests against an in-process backend (`brain.rs`).

---

## 6. Reverting

There is **no version control** in this tree. Pre-change copies are in `_phase1_backup/`
(`src_learning_router.rs.bak`, `src_main.rs.bak`, `src_brain_brain.rs.bak`,
`src_learning_mod.rs.bak`, `src_learning_record.rs.bak`, `src_learning_model.rs.bak`,
`.env.bak`, `.env.example.bak`). Copy back, do not merge.

The one-line revert for the alias, if a live web client calls `/human-brain/chat` without a
token: delete the `"/human-brain/chat" => BoundaryKind::Inference` arm in `boundary_kind`.
Prefer adding the token to the client.

