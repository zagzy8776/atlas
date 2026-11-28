# SPEC — Serve a trained T4 checkpoint in the local engine (conversion runbook)

Status: EXECUTED 2026-10-21 (v4 checkpoint, step 16000). Verdict below.
Priority: #3. This is what makes "talk to the trained Atlas" real.

## VERDICT (2026-10-21, v4 ckpt step 16000, FNV-verified download)

- BOTH fixes landed:
  1. Tokenizer fix (the one REQUIRED): converter now loads and VALIDATES the
     serving artifact — default `checkpoints/tokenizer_domain_v10.bin`,
     `ATLAS_TOKENIZER` overrides; refuses on empty merges, vocab < local
     vocab, or a failed encode/decode round-trip. The pure `convert_bytes`
     core takes the tokenizer as a parameter (tests stay disk-free).
  2. STALE `T4Shape::SHIPPED` (found during the run): the constant still said
     VOCAB=8000 (v10 geometry) and failed on the FIRST tensor header
     (8,192,000 = 16,000×512 vs the 8,000×512 it predicted). Now 16000.
- ConvertReport ALL GREEN: layers_in_file=12, layers_kept=10,
  dropped_ffn_units=512, padded_vocab_rows=0, walk landed exactly on the
  FNV trailer (0xcea075ff3d46ea2a), step 16000, shard_tokens 59,629,597.
  Serving fingerprint `tokenizer=4edeab6b` == the training pack's
  fingerprint — the strongest possible confirmation the right tokenizer
  rides with the weights.
- Eval gate: probe = first 12 lines of `data/distill_corpus.jsonl`
  (in-distribution), limit 64. **mean_loss 7.254** (ppl ~1,414) vs
  untrained 9.681 (= ln 16000). GATE < 9.0 PASSED.
- Chat probes (engine forced local-only by holding `.env` aside; remote
  teacher disabled): model-generated replies ARE the trained model — reply
  text carries WikiText-only artifacts (`@-@`), proving distribution match.
  Coherence is low (word-salad with corpus texture), consistent with the
  conversion tax below.
- THE GAP IS UGLY: T4-side val 3.146 (ppl 23) → local 10L converted 7.254
  (ppl 1,414). Dropping 2 of 12 layers + 25% FFN without readaptation costs
  far more than the "worse but same order" hope. DECISION OPEN: keep 10L
  (mechanically proven, incoherent) vs re-serve 12L/2048 exact
  (~268 MB, ~1.7 tok/s CPU, loss should land near 3.15).
- Artifacts: backup of the untrained model at
  `brain_weights.untrained_backup.bin` (201,899,064 B). Live
  `brain_weights.bin` is now the converted v4 (202,651,538 B; the delta vs
  the old file ≈ the serialized 16k-entry tokenizer). Engine boots green
  (`load_verified` passed) on the trained weights.

## RESOLUTION (2026-10-21, same day): re-served as 12L/2048 FULL geometry

- Converter gained `--full`: converts into the file's OWN geometry (layer
  count derived from the file's tensor_count header, vocab/D/H from
  SHIPPED) — nothing dropped. Default 10L output name is now
  `<stem>.local.bin`; `--full` defaults to `<stem>.full.bin`.
- Report: layers 12 → kept 12, dropped_ffn_units ABSENT (=0),
  params 66,728,448 (every trained parameter), 267,671,586 B, same FNV
  trailer, tokenizer=4edeab6b.
- Engine needs NO code change for the bigger arch: boots the file's own
  config (`load_verified` green, "66728448 params, 12 layers").
- Eval on the SAME fixed probe: **mean_loss 4.505 (ppl 90)** vs 7.254 /
  ppl 1,414 for the 10L surgery — the surgery tax is gone. Remaining gap to
  T4-side val 3.146 is eval-population difference (this probe = raw corpus
  text windows, T4 val = packed held-out segments), not capacity.
- Chat probe (teacher disabled): still semantically incoherent at 66.7M
  params — but clearly more corpus-fluent (WikiText document structure,
  "See also\n List of ..."). This is what a 66.7M model at ppl ~23-90 IS.
  Do not oversell it.
- Final artifact state: live `brain_weights.bin` = 12L/2048 v4 full
  geometry. Backups: `brain_weights.v4_10l_surgery.bin` (10L conversion),
  `brain_weights.untrained_backup.bin` (original untrained). Engine running
  on default port 8080.

## Goal

Load a T4-trained `atlas_ckpt.bin` (ATLASGPCKPT1) into the local engine's
`brain_weights.bin` (bincode `TransformerWeights`) so `/brain/chat` and
`/brain/eval` run on trained weights instead of the current untrained ones.

## Current state (verified)

- `src/bin/convert_t4_checkpoint.rs` already handles the exact arch mapping:
  T4 (12 layers, D=512, H=2048, vocab 16000) → local (10 layers, D=512,
  H=1536). It consumes every layer block and keeps the first 10
  (`:391-442`), shrinks FFN width via `resize_cols`/`resize_rows`
  (`:425-429`), enforces a byte-exact walk-desync seal (`:452-463`) and an
  FNV trailer check (`:465-475`). The 2026-10-16 failures were OPERATIONAL
  (os error 32 file lock, then OOM) — not logic.
- Local `TransformerConfig` default (`src/neural_network.rs:21-37`):
  vocab 16000, embed 512, hidden 1536, seq 256, 10 layers, 8 heads —
  so t4.d == local.embed_dim (512): only layer count and FFN width differ.
  Current `brain_weights.bin` = 201,899,064 B = 50,473,472 params, proven
  UNTRAINED (eval 9.6812 ≈ ln(16000)).

## The one code fix REQUIRED before serving

- The converter installs `tokenizer: BpeTokenizer::new()`
  (`convert_t4_checkpoint.rs:511`) — a 256-token byte tokenizer with NO
  merges. The T4 model consumes 16k-BPE ids (tokenizer fingerprint
  `4edeab6b4bac90dc`). Serving with the empty tokenizer encodes text to
  byte-level ids the model has never seen → garbage output, and it would be
  indistinguishable from "the model is dumb".
- Fix: load the tokenizer from `checkpoints/tokenizer_domain_v10.bin`
  (project BpeTokenizer artifact format; load paths exist in
  `neural_network.rs:665-690`) instead of `BpeTokenizer::new()`.
- Verification: round-trip — encode a known sentence with the loaded
  tokenizer and confirm the ids match the shard's token stream for the same
  text (the pack fingerprint is the strongest reference).

## Runbook (Windows)

1. Build the converter: `cargo build --release --bin convert_t4_checkpoint`.
2. STOP `atlas-engine.exe` first — it locks `brain_weights.bin` on Windows
   (os error 5/32 history). Check Task Manager / `tasklist`.
3. Convert to a TEMP path, never straight over the live file:
   `convert_t4_checkpoint --ckpt <t4 atlas_ckpt.bin> --out /tmp/brain_weights.new`
4. Read `ConvertReport` and require ALL of:
   `layers_in_file=12`, `layers_kept=10`, `dropped_ffn_units=512`,
   `padded_vocab_rows=0` (vocab already 16000==16000), walk-desync seal OK,
   FNV OK.
5. Back up the existing (untrained) `brain_weights.bin`; move the new file
   into place; boot the engine.
6. Verify with `/brain/eval` on a fixed probe corpus: mean_loss must be
   clearly BELOW ln(16000)=9.68 — that number is the trained-vs-random
   discriminator. Then a chat probe.
7. Record the eval number in the report file; keep the backup until the
   verdict is written down.

## Honest expectations

- Conversion DROPS capacity: 2 of 12 layers and 25% of FFN width are
  discarded. Local eval loss will be WORSE than the T4-side val loss. That
  gap is the price of the current local architecture; measure and document
  it, do not hide it.
- Alternative (decide by measurement): bump the local config to 12L/2048H to
  match T4 exactly — no shrink, no loss, but `brain_weights.bin` grows to
  ~268 MB and CPU inference slows ~1.6x (current 10L serves at ~2.75 tok/s,
  so expect ~1.7 tok/s). If the converted 10L eval is close to T4 val, keep
  10L; if the gap is ugly, re-serve as 12L/2048.

## Gates

- `/brain/eval` mean_loss < 9.0 on the probe corpus — otherwise do NOT
  claim "Atlas is trained" anywhere.
- Tokenizer round-trip check green before the first chat probe.
