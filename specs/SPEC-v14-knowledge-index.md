# SPEC-v14-knowledge-index

**Goal:** the data system — Atlas answers from a local knowledge base (retrieved passages injected into the prompt) instead of relying only on its 66.7M-param weights. All local, free, no new infrastructure.

## Why this seam

Verified: `BrainEngine::retrieve()` (brain.rs:585) covers conversation memory only (working/episodic/procedural + pgvector semantic store). The 108M-token trained corpus is NOT queryable. `build_prompt` already has a budgeted section system with priorities — a `[KNOWLEDGE]` section slots straight in.

## Design

- **BM25 inverted index, pure Rust, in-process** (`src/knowledge/mod.rs`). No embeddings model exists locally that could encode documents well (the 66M model can't; pgvector's 64-dim vectors are for short memory records). BM25 is deterministic, fast, explainable. Bounded: ≤200k passages (~800-char chunks, sentence-boundary split, hash-deduped).
- **Ingest** (`ingest_dir`): walks a directory for `.txt` / `.md` / `.jsonl` (jsonl records use the packer's `prompt`+`response` convention). Persists a snapshot to `data/knowledge/index.bin` (bincode) so the index survives reboots; loaded at boot if present.
- **Chat integration** (brain.rs): in the model path, top-3 passages for the user's message become a `[KNOWLEDGE]` prompt section — priority 2, same budget tier as `[MEMORY]`, so long prompts drop it first, not the `[USER]` request.
- **Search tool** (`src/tools/builtins/knowledge.rs`): `knowledge_search` in the default registry — agents can query the index explicitly; complements `memory_search` (learned memories) with corpus knowledge.
- **Endpoints**: `POST /knowledge/ingest {path}` (auth-gated, mutating), `POST /knowledge/search {query, k}` (auth-gated, mirrors /memory/search), `GET /knowledge/stats`.

## Non-goals (v1)

No embeddings/ANN upgrade path, no remote search (the web tool exists separately), no automatic corpus ingestion — the user points `/knowledge/ingest` at a folder and sees counts before anything is served. Receipt provenance for retrieval hits is a fast-follow (the section label is already honest: the model sees `[KNOWLEDGE]`).

## Acceptance

- Unit: tokenizer, BM25 ranks the relevant passage first, chunking, save/load roundtrip, dedupe.
- Live: ingest a small folder → `/knowledge/search` returns it → chat with a matching question shows the passage in the prompt (log) and the engine still replies within budget.
