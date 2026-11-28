# Phase 5 — Teacher distillation (use the remote LLM to TEACH, never to SPEAK)

**Status: PROPOSED.** Not started. This document exists so the plan is written down with
its constraints stated honestly, before any of it is built.

---

## 1. Your instinct is right, and here is the exact rule

You said: *"I gave you an LLM — we can inject it inside and put ATLAS to learn from it."*

That is **correct**, and it is a different thing from what was removed. The distinction is
the whole design:

| | Verdict |
| --- | --- |
| Remote LLM answers the user **at runtime** | ❌ Removed, and should stay removed. Then the robot's words come from someone else's datacenter and "remembering" is really "forwarding". |
| Remote LLM generates **training data offline** | ✅ Correct. The teacher is unplugged at inference. ATLAS's weights — not a network call — produce every word it says. |

This is standard **knowledge distillation**: a large teacher labels data, a small student
learns it, and at serving time only the student exists. Nothing about the local-first
architecture has to be given up. `ATLAS_LLM_*` stays out of `.env`; a *training script*
reads the teacher, never the engine.

## 2. What the teacher actually is (correcting the record)

It is **not OpenAI**. From `_phase1_backup/.env.bak`:

```
ATLAS_LLM_URL=https://api.experientiallabs.ai/v1/chat/completions
ATLAS_LLM_KEY=xpl_[REDACTED - see .env]
ATLAS_LLM_MODEL=claude-opus-5.5
```

* **Provider:** Experiential Labs (`api.experientiallabs.ai`), key prefix `xpl_`.
* **Model:** `claude-opus-5.5` — an Anthropic model behind a proxy.
* **Interface:** OpenAI-**compatible** `/v1/chat/completions`. That matters: the request
  shape is the standard one, so the client is trivial (this is exactly what the deleted
  `RemoteLanguageModel` spoke, and its shape is in `_phase1_backup/`).

**Rotate that key first.** It sat in a backup file and was read by a deleted code path.
Nothing in `src/` references it any more, but the key itself is still live at the provider.

## 3. The honest blocker — the student may be too small to teach

Distillation cannot put in what the student cannot hold. ATLAS's serving model today:

| Property | Value | Consequence |
| --- | --- | --- |
| Parameters | 50,473,472 | Small, but workable for short-form chat |
| Context | `seq_len = 256` | **256 tokens** — and see below |
| Tokenizer | byte-level, **0 merges** | **1 token = 1 byte**, so the window is 256 *BYTES* (~40 words) |
| Live vocab | 256 of 16,000 | **15,744 embedding rows are dead** (`coverage = 0.0026`) |
| Weights | untrained / near-random | `confidence = 0.014`, output is byte noise |

Two of those are the real problem:

1. **256 bytes is not a conversation.** A system prompt plus a question plus an answer will
   not fit. Before the prompt-budget fix the envelope alone was 281 bytes — it could not
   even hold a greeting.
2. **Byte-level tokenization wastes the vocabulary and the window.** The model spends
   capacity learning how to spell, and every word costs ~5 tokens instead of ~1.5.

**Teaching this student without fixing those would produce a bot that confidently
misspells short sentences.** That is worth knowing *before* spending days on a training run.

## 4. The plan, cheapest and highest-leverage first

**Step 0 — rotate the `xpl_` key.** It is live at the provider and was stored in a backup.
Put it somewhere not backed up into the repo (env var, secret store).

**Step 1 — Train the tokenizer into the vocabulary you already allocated.**
`BpeTokenizer::train(corpus, 16000)` already exists and is unit-tested, and
`POST /tokenizer/train` already exposes it. 15,744 dead embedding rows is the single
largest piece of waste in this model, and byte-level encoding is why every word costs ~5
tokens. Expect `byte_token_rate` to fall from `1.0` toward ~`0.2`, which multiplies the
effective context several-fold **without touching the window size**.

> The merges must be trained and the embeddings retrained **together** — persisting merges
> alone hands the model token ids it has never seen (PHASE_4 §6).

A cheaper variant if a full retrain is too much: shrink `vocab_size` from 16,000 to ~1,024
and train that. Same effect, far fewer dead rows, much smaller embedding matrix.

**Step 2 — Raise the context window.** `seq_len: 256` is 256 *bytes* today. 512–1024 would
be a usable conversation length once step 1 lands. Note the model uses **RoPE**
(`apply_rope(q_or_k, pos, head_dim)`) — relative position — so extending the window is
architecturally plausible rather than requiring a new positional scheme. It still has to be
trained at the new length.

**Step 3 — Generate the corpus from the teacher, offline.** A small standalone tool (never
part of the engine) that speaks the standard OpenAI-compatible
`/v1/chat/completions` shape to `api.experientiallabs.ai`, covering what you actually want
ATLAS to do: greetings, short factual Q&A, instructions, small talk. Store
`(prompt, response)` pairs as JSONL, **kept short enough to fit the target window**, and
cache them to disk so a re-run costs nothing.

**Step 4 — Retrain ATLAS on that corpus.** `/learn` exists and `learn_config` in `main.rs`
already sets a deliberately small model for proof runs (see `train::bench`). This is where
the real time goes.

**Step 5 — Evaluate, then decide whether to repeat.** Keep using `/tokenizer/metrics` and
the `/memory` and receipt lines as the honest instruments they already are. Do not judge
progress by reading one clever reply.

## 5. Cost reality

| Item | Reality |
| --- | --- |
| CPU training, current architecture | **~7.4 s per step** — the codebase's own measured figure in `main.rs` — so a genuine run is days, not hours |
| GPU | Would make this tractable; **nothing in the current code uses one** |
| Teacher API calls | Cheap by comparison, and cacheable to disk, so this is not the bottleneck |

The bottleneck is CPU training throughput, not the teacher.

## 6. What NOT to do

* Do **not** put `ATLAS_LLM_*` back in the engine's `.env`. The engine must be structurally
  unable to reach a remote model at runtime — that is what makes the words its own.
* Do **not** persist tokenizer merges without retraining the embeddings.
* Do **not** lift `ATLAS_INGESTION=frozen` as a side effect of any of this.

## 7. Cheapest useful next step (no teacher needed)

Train the tokenizer on a modest English corpus and retrain the embeddings/head against it,
then re-measure `POST /tokenizer/metrics`. If `byte_token_rate` drops from `1.0` toward
`~0.2` and the effective window grows ~4–5×, that same corpus plus teacher-generated pairs
becomes the distillation run. **Prove the student can absorb anything at all before paying
for a teacher.**

