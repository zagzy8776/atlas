# SPEC-v14-knowledge-corpus

**Goal:** widen Atlas's knowledge mix — add MATH, BOOKS, more CODE languages
(javascript / php / ruby / rust), SOCIAL/COMMUNICATIONS text — while keeping the
v12 knowledge replay and the v13 dialogue envelope. One variable: v13 taught
*format* (answer-then-stop, proven live 2026-11-05); v14 widens *content*.
Session push stays gated on the Saturday quota reset + explicit go.

**Status: PLANNED (2026-11-05).** Spec + builder written; build not yet run.
Session push stays gated on the Saturday quota reset + explicit go.

## Hard rules

- Tokenizer NEVER retrained: `checkpoints/tokenizer_domain_v10.bin`,
  fingerprint `4edeab6b4bac90dc`, vocab 16000. The pack gate enforces it.
- Loader contract unchanged: JSONL `{prompt, response, source, license}`;
  loader joins `prompt + "\n" + response`; doc boundaries land on paragraph
  lines only.
- Dialogue docs keep the exact v13 envelope (`[SYSTEM]…[USER]…[ASSISTANT]…[END]`)
  and are PINNED AT THE END of the train jsonl — trainer val = last 16 windows
  of the packed train shard, so val keeps measuring dialogue comparably to s3.
- v13 dialogue records have `response: ""`; the generic `emit_existing_jsonl`
  rejects empty responses, so the v14 builder has its own dialogue emitter
  (same acceptance rule as the v13 loader: non-empty prompt only).

## Sources (probed 2026-11-05)

| Domain | Source | Layout | Verdict |
|---|---|---|---|
| math | `open-web-math/open-web-math` | 114 parquet parts, 27.4 GB; column `text` | OK — take first 2 parts (~480 MB), char-budget stops early |
| books | gutenberg.org direct (`/cache/epub/{id}/pg{id}.txt`) | plain text, public domain | OK — hardcoded ~440 classic IDs; header/footer stripped; pg19 is script-only on HF (dead end), gutenberg-hf gated 401 |
| code | `code_search_net` javascript/php/ruby | 1 parquet each (0.16/0.46/0.04 GB) | OK — same emitter as v12 (`func_documentation_string` → prompt, `func_code_string` → response) |
| code | `bigcode/the-stack-smol` `data/rust/data.json` | JSON array, `content` field | OK — prompt = file head (first 2 lines), response = rest |
| social | `reddit_tifu` `data/tifu_all_tokenized_and_filtered.json.gz` | one gz JSON array: `title`/`tldr`/`documents` | OK — prompt = title (+tldr), response = body |
| replay | `data/corpus/domain_v12/mixed_train.jsonl` | v12 knowledge mix | OK — fresh sample, SEED-deterministic |
| dialogue | `data/corpus/domain_v13/mixed_train.jsonl` lines where `prompt` starts with `[SYSTEM]` | v13 envelope threads | OK — all ~30.9k dialogue docs |

## Char budgets (target ~450M chars ≈ ~120M tokens @ 3.7 c/t)

| Domain | Weight | Budget | Fill logic |
|---|---|---|---|
| replay | 0.33 | 150M | sample from v12 jsonl until filled |
| math | 0.22 | 100M | open-web-math parts, ascii ≥ 0.9 gate |
| code | 0.18 | 80M | csn js/php/ruby per-lang cap + rust |
| books | 0.13 | 60M | gutenberg, chunked ~4k chars |
| social | 0.09 | 40M | tifu, body ≥ 400 chars |
| dialogue | 0.05* | all v13 docs (~18.3M) | pinned at end, NOT interleaved |

`*` dialogue's interleave weight is 0 (never enters the weighted pour); it is
appended after the interleave. Two 9.5 h sessions ≈ 264M tokens ≈ 2.2 epochs.

## Pipeline

`src/build_v14_knowledge.py` (imports machinery from `build_domain_corpus`):
hf_list/hf_download (resumable) · DomainWriter (budgets+dedupe) · interleave
(fill-ratio pour) · new emitters: `emit_openwebmath`, `emit_gutenberg`,
`emit_stack_json`, `emit_reddit_tifu`, `emit_dialogue_jsonl`.
Pack through `target/release/pack_shard.exe --vocab checkpoints/tokenizer_domain_v10.bin`
(NEVER production_tokenizer_16k — vocab 2929). Stage `kaggle_data/atlas-domain-v14/`
(shards + manifest + tokenizer + LICENSES.txt + dataset-metadata) → upload.

## Gates

1. Fingerprint `4edeab6b4bac90dc` EXACT on both shards (pack gate).
2. Dialogue docs are the last N records of the packed train stream (val = dialogue).
3. Manifest reports achieved per-domain chars honestly (fill < budget recorded).
4. Session push (kernel + quota) = separate explicit go, after Saturday reset.

## FINAL (filled after the build completes)

TBD — achieved budgets, shard sizes, fingerprint check, audit counts, upload
status, and any download anomalies get recorded here once the build runs.
