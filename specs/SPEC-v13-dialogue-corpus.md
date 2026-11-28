# SPEC-v13-dialogue-corpus

**Goal:** give Atlas a chat-format corpus so session 3 trains turn-taking, not just text continuation. Session 2 stays pure v12 (one variable at a time); v13 is the session-3 shard.

## 1. The problem (verified in code, not assumed)

The engine serves chat through `build_prompt()` ([brain.rs:1006](../../realssabot-main%20(1)/realssabot-main/src/brain/brain.rs)):

```
[SYSTEM] You are Atlas Cognitive Core, an autonomous cognitive agent. Answer the request directly and completely.
[USER] {message}
[ASSISTANT]
```

- Identity is hardcoded `"Atlas Cognitive Core"` (state.rs:100, no env override) — training text must use this exact string.
- Optional `[GOAL]`/`[TOOLS]`/`[MEMORY]` sections are budget-droppable; the stable core is the three lines above.
- `generate_cached` (neural_network.rs:1323) has **no EOS stop** — it always samples `max_new` tokens (default 32, `BRAIN_MAX_NEW_TOKENS` override) and returns them. Whatever the model emits after its answer is shown to the user.
- `pack_shard.rs` packs documents **back-to-back with no separator token** — a doc boundary is learnable only through the text itself.
- v12/v4 chat probes confirmed the consequence: replies are fluent word-salad with hallucinated `[ASSISTANT]`/`[SYSTEM]` fragments, because the model never saw this envelope and has no way to stop.

## 2. Training text format (the v13 contract)

Every dialogue document is one thread, exact engine format, whole thread in the `prompt` field (`response` left empty — the loader skips empty responses, tokenizer/mod.rs:323):

```
[SYSTEM] You are Atlas Cognitive Core, an autonomous cognitive agent. Answer the request directly and completely.
[USER] {q1}
[ASSISTANT] {a1}
[END]
[USER] {q2}
[ASSISTANT] {a2}
[END]
```

- `\n[END]` after **every** assistant turn. Since `generate_cached` has no EOS, `[END]` is the only *learnable* stop signal; the doc boundary alone (`[SYSTEM]` of the next doc) gives no clean reply end.
- Single-turn threads are just the first three lines + `[END]`.
- dolly's `context` (reference material) folds into the user turn after the instruction, separated by a blank line — closest analogue to the serve-time `[MEMORY]` section.
- Sanitization: strip control chars, collapse 3+ newlines, and **delete any literal `[END]`/`[USER]`/`[ASSISTANT]`/`[SYSTEM]` substring inside source text** (a marker inside a reply would corrupt the format the whole spec exists to teach).
- Thread budget: stop appending turns once the thread passes ~1000 chars (~230 tokens) — beyond that the 256-token window only ever sees mid-thread continuation windows anyway.

## 3. Companion serving fix (separate gate, local, free)

A ~10-line truncation guard in `brain.rs` after generation: cut the reply at the first occurrence of `[END]`, `\n[USER]`, `[SYSTEM]`, `[GOAL]`, `[TOOLS]`, `[MEMORY]`, or `[ASSISTANT]` (whitespace-trimmed). Without it, the turn-taking v13 teaches shows up as garbage suffixes; with it, the model's learned "after my answer comes `\n[USER]` or `[SYSTEM]`" becomes a clean stop. Accepted trade-off: a reply that legitimately contains a literal bracket-tag gets cut — vanishingly rare, and worth it.

Also recommended at serve time: `BRAIN_MAX_NEW_TOKENS=128` so a full short answer fits (default 32 truncates mid-sentence).

## 4. Sources and licenses

| Source | File | License | Notes |
|---|---|---|---|
| databricks-dolly-15k | `databricks-dolly-15k.jsonl` (HF resolve) | CC BY-SA 3.0 | 15.4k single-turn `{instruction, context, response, category}`; all of it |
| OpenAssistant oasst-top1 | `oasst_top1_2023-08-25_train.jsonl` (HF resolve) | Apache 2.0 | chatml `<|im_start|>user/assistant` threads; **English-filtered**; fill to budget |
| daily_dialog | OpenRL/daily_dialog **train parquet** (HF resolve) | research-use — flagged in LICENSES.txt | 11.1k casual multi-turn dialogues; canonical `yanran.li` zip is DEAD (domain parked, serves a for-sale page); OpenRL is a parquet conversion of the same data; speaker A=USER, B=ASSISTANT alternation on the `dialog` column; all of it |

English gate for oasst: ≥8% of whitespace tokens in a common-English stopword list AND ≥95% ASCII printable. This drops code-heavy and non-English threads — accepted; v12 already teaches code and English prose.

Caps: user turn ≤800 chars (incl. context), reply ≤500 chars (truncate at sentence end), replies must be non-empty.

## 5. Shard budget

- Dialogue: ~38M chars ≈ ~8.7M tokens (4.35 chars/token measured on this tokenizer).
- Replay: ~70M chars sampled (seeded, by file offset) from `data/corpus/domain_v12/mixed_train.jsonl` — prevents catastrophic forgetting of the v12 domains.
- Total ≈ 108M chars ≈ **~25M-token train shard**. Session 3 at ~132M trained tokens → ~5.3 epochs → ~5 passes over the dialogue signal.
- **Val mechanism (discovered in ascent.py):** the trainer's validation is the LAST `ATLAS_VAL_SEGS`(16) fixed 255-token windows of the TRAIN shard (`segment_starts`) — `mixed_val.shard.bin` is never read by the trainer. Therefore ~60 dialogue docs are **pinned at the end of the train jsonl** (after the seeded shuffle) so all 16 val windows land on dialogue and the val curve measures the new skill instead of a ~5%-dialogue mix. Pinned docs still train (only the last 16 windows are held out).
- Val jsonl (dialogue-heavy, disjoint from train) is still written and packed to mirror the dataset layout, but its role is layout parity, not trainer input.

## 6. Build pipeline (`src/build_v13_dialogue.py`)

1. Download (cache in `data/corpus/download_v13/`): dolly jsonl, oasst train jsonl, daily zip (extract `dialogues_text.txt`).
2. Parse → sanitize → format threads → English-gate oasst → dedupe (md5 of normalized text).
3. Budget per source, seeded shuffle, sample replay from v12 jsonl via recorded line offsets (memory-light), interleave all docs (seeded shuffle), write `mixed_train.jsonl` + `mixed_val.jsonl`.
4. Pack with the **gated** tokenizer: `target/release/pack_shard.exe --corpus … --vocab checkpoints/tokenizer_domain_v10.bin` — fingerprint must print `4edeab6b4bac90dc`, vocab 16000. NEVER `production_tokenizer_16k.bin` (vocab 2929). NEVER retrain the tokenizer (orphans every checkpoint).
5. Write `manifest.json` + `LICENSES.txt` mirroring the v12 layout.

## 7. Acceptance gates

- Fingerprint gate exact: `4edeab6b4bac90dc`, vocab_alloc 16000.
- Format audit: in the final train jsonl, every doc contains ≥1 `[ASSISTANT]`, `[END]` count == `[ASSISTANT]` count, every doc starts with the exact `[SYSTEM]` line, zero marker substrings inside replies.
- Token counts printed and recorded in the manifest; val shard packs clean.
- Dataset stages into `kaggle_data/atlas-domain-v13/` mirroring v12 file layout (same shard filenames), uploads green.

## 8. Out of scope (unchanged, one variable at a time)

- SEQ stays 256. Tokenizer stays 4edeab6b. Session 2 (pure v12, resume step 32206) is untouched by this spec.
- Session-3 kernel push: after dataset upload, config presented for explicit go (resume from v12 step-32206 output, `ATLAS_ALLOW_SHARD_CHANGE=1` already default, epoch walk restarts, LR schedule continues under TOTAL=250000).
