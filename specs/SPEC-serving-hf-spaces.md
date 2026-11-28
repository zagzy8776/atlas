# SPEC — Serving Atlas online (HF Spaces)

Status: STUB — do not start until SPEC-serve-trained-ckpt lands.
Priority: #5 (last).

## Goal

Run the local engine as a public endpoint once it carries trained weights.

## Shape (intentionally brief)

- HF Space, Docker template, shipping `atlas-engine` + `brain_weights.bin`
  + tokenizer as Space files (or an HF dataset download in the start script
  to keep the repo light).
- Engine binds `PORT` (HF supplies it); auth stays `x-atlas-token` from a
  Space secret — the engine already refuses mutating routes when
  `ATLAS_API_TOKEN` is unset, keep that property.
- Only read-style routes exposed publicly (chat/eval); memory-write routes
  stay behind the token or disabled via `ATLAS_INGESTION=frozen` if the
  deployment should be read-only.

## Pre-conditions

1. Trained weights served locally with eval loss < 9.0 (see
   SPEC-serve-trained-ckpt).
2. Batching and (optionally) ctx-512 landed, so the served model is the
   current generation, not a stale one.

Design properly when the pre-conditions are met.
