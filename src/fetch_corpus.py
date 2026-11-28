#!/usr/bin/env python3
# src/fetch_corpus.py
# STREAM ALPHA — THE FORGE (step 1 of 2): raw WikiText-103 -> our JSONL.
#
# WHY THIS EXISTS
# ---------------
# Phase 1.5 learned BPE merges from `data/distill_corpus.jsonl` — 55 records,
# ~26 KB. Nothing in that file repeats, so no pair ever recurred and merge learning
# stopped at 2,040 tokens with a 4.98 chars/token ceiling. You cannot learn a
# language from one sentence, and you cannot learn merges from text with no
# repetition. This script produces the fuel: real human prose at a scale where
# token statistics are meaningful.
#
# THE SCHEMA IS NOT NEGOTIABLE
# ----------------------------
# `tokenizer::load_jsonl_corpus` reads ONLY the `prompt` and `response` keys:
#
#     for key in ["prompt", "response"] {
#         if let Some(s) = v.get(key).and_then(|x| x.as_str()) { docs.push(...) }
#     }
#
# A record shaped `{"text": "..."}` is not an error there — it is silently skipped,
# producing an EMPTY corpus and a misleading "no prompt/response text found". So
# every record this script emits carries prompt+response. WikiText gives us whole
# articles, so the split is natural and lossless: the first paragraph is the
# prompt, the rest is the continuation. Both halves are real training text and
# both get tokenized.
#
# STREAMING
# ---------
# Lines are read one at a time and each is parsed, emitted and dropped, so memory
# is O(one record) rather than O(file).
#
# LICENCE
# -------
# WikiText-103 (Merity et al., "Pointer Sentinel Mixture Models", arXiv:1609.07843)
# is derived from Wikipedia and distributed under CC BY-SA. The HuggingFace card is
# self-contradictory on the exact version (its tag says cc-by-sa-3.0, its prose says
# CC BY-SA 4.0), so this script records whichever it is told via --license and
# stamps it into every record rather than pretending to know.

import argparse
import json
import os
import sys
import urllib.request

TEXT_URLS = {
    # The HF repo was converted to Parquet in 2023 (commit #8); the original
    # `.zip` and the S3 mirror are both dead, so the Parquet train shards are
    # the only canonical live source. Each shard is one column ("text") of the
    # SAME per-line records the old .tokens files held: consecutive rows are
    # lines of one article, an empty string separates two articles.
    "wikitext-103-raw-v1": [
        "https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/"
        "wikitext-103-raw-v1/train-00000-of-00002.parquet",
        "https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/"
        "wikitext-103-raw-v1/train-00001-of-00002.parquet",
    ],
    "wikitext-2-raw-v1": [
        "https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/"
        "wikitext-2-raw-v1/train-00000-of-00001.parquet",
    ],
}

CITATION = """\
WikiText-103 / WikiText-2
  Stephen Merity, Caiming Xiong, James Bradbury, Richard Socher.
  "Pointer Sentinel Mixture Models", arXiv:1609.07843 (2016).
  Licence: CC BY-SA (share-alike). Wikipedia-derived.
"""


def download(url: str, dest: str) -> str:
    """Fetch `url` to `dest` with progress, unless `dest` already exists."""
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        print(f"  cached: {dest} ({os.path.getsize(dest):,} bytes)")
        return dest
    os.makedirs(os.path.dirname(os.path.abspath(dest)), exist_ok=True)
    tmp = dest + ".part"
    print(f"  fetching {url}")

    def hook(blocknum, blocksize, totalsize):
        done = blocknum * blocksize
        if totalsize > 0:
            pct = min(100.0, 100.0 * done / totalsize)
            sys.stdout.write(f"\r    {pct:5.1f}%  {done/1e6:8.1f} / {totalsize/1e6:.1f} MB")
            sys.stdout.flush()

    urllib.request.urlretrieve(url, tmp, reporthook=hook)
    sys.stdout.write("\n")
    os.replace(tmp, dest)
    return dest


def iter_raw_lines(path: str):
    """Yield raw `{"text": ...}` payloads from a legacy WikiText-format file.

    Kept for the old `.tokens` dumps (one JSON object per LINE of an article,
    empty `text` = article separator). Emits lines INCLUDING the empty
    separators; `assemble_articles` owns the buffering.
    """
    with open(path, "r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as e:
                print(f"  [warn] line {lineno} is not JSON, skipped: {e}")
                continue
            text = obj.get("text")
            if isinstance(text, str):
                yield text


def iter_parquet_lines(path: str):
    """Yield raw text payloads from a HF Parquet shard, batch by batch.

    Same record contract as `iter_raw_lines`: consecutive rows are lines of one
    article, an empty string is the article separator. Batched reads keep memory
    at O(batch) rather than O(shard).
    """
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(path)
    for batch in pf.iter_batches(batch_size=1024, columns=["text"]):
        col = batch.column(0)
        for i in range(batch.num_rows):
            v = col[i].as_py()
            if isinstance(v, str):
                yield v


def assemble_articles(lines):
    """Buffer consecutive non-empty lines into WHOLE ARTICLES.

    Emitting each line as its own document would shatter articles into sentence
    fragments and every prompt/response split would cut mid-sentence — the exact
    defect this pipeline exists to avoid. Headings (` = Heading = `) are kept:
    they are how a document announces its own section hierarchy.
    """
    buf: list[str] = []
    for text in lines:
        if text.strip():
            buf.append(text.rstrip("\n"))
        elif buf:
            yield "\n".join(buf)
            buf = []
    if buf:
        yield "\n".join(buf)


def split_prompt_response(text: str, min_prompt: int = 40):
    """Split an article into (prompt, continuation) at a STRUCTURAL boundary.

    Both halves must be non-trivial or the record carries no learning signal: a
    3-character prompt with a 4000-character continuation teaches next-token
    prediction through a degenerate context. The cut lands on, in order of
    preference: a paragraph break (`\\n\\n`), then a LINE break (`\\n`). WikiText
    articles join their lines with a single `\\n`, so searching only for `\\n\\n`
    would always miss and fall through to a mid-line cut that severs a word in
    half — the exact "crossing a boundary" defect this contract forbids. A
    line-quantised cut is the coarsest structure the data actually offers.
    Returns None when the article is too short to yield two meaningful halves.
    """
    t = text.strip()
    if len(t) < min_prompt * 2:
        return None
    cut = t.find("\n\n", min_prompt)
    if cut == -1:
        cut = t.find("\n", min_prompt)
    if cut == -1:
        # Single-line article: the only honest split is proportional. Kept as a
        # last resort; such records are rare once articles are reassembled.
        cut = max(min_prompt, len(t) // 2)
    prompt = t[:cut].strip()
    response = t[cut:].strip()
    if len(prompt) < min_prompt or len(response) < min_prompt:
        return None
    return prompt, response


def main() -> int:
    ap = argparse.ArgumentParser(description="WikiText -> Atlas JSONL corpus")
    ap.add_argument("--dataset", default="wikitext-103-raw-v1",
                    choices=sorted(TEXT_URLS.keys()))
    ap.add_argument("--out", default="data/corpus/wikitext.jsonl")
    ap.add_argument("--cache", default="data/corpus/download")
    ap.add_argument("--license", default="CC BY-SA (Wikipedia-derived; see LICENSE.txt)")
    ap.add_argument("--max-records", type=int, default=0,
                    help="stop after N records (0 = all)")
    ap.add_argument("--no-download", action="store_true")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    os.makedirs(args.cache, exist_ok=True)

    # ── Acquire ───────────────────────────────────────────────────────────────
    # Upstream now ships Parquet train shards. Each shard is fetched if missing;
    # cached files are reused as-is so an interrupted run never refetches.
    shard_paths = []
    for url in TEXT_URLS[args.dataset]:
        dest = os.path.join(args.cache, os.path.basename(url))
        if args.no_download and not os.path.exists(dest):
            print(f"ERROR: {dest} missing and --no-download was given")
            return 2
        download(url, dest)
        shard_paths.append(dest)

    # ── Convert, streaming ────────────────────────────────────────────────────
    # Written to `.part` and renamed, so an interrupted run never leaves a
    # half-written corpus that looks complete. Articles are assembled from the
    # CHAINED shard streams: an article can straddle a shard boundary, and only
    # the empty-row separators (carried through the chain) mark its true end.
    def chained_lines():
        for sp in shard_paths:
            yield from iter_parquet_lines(sp)

    tmp_out = args.out + ".part"
    n_in = n_out = 0
    chars = 0
    with open(tmp_out, "w", encoding="utf-8") as out:
        for text in assemble_articles(chained_lines()):
            n_in += 1
            sr = split_prompt_response(text)
            if sr is None:
                continue
            prompt, response = sr
            rec = {
                "prompt": prompt,
                "response": response,
                "source": args.dataset,
                "license": args.license,
            }
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n_out += 1
            chars += len(prompt) + len(response)
            if args.max_records and n_out >= args.max_records:
                break
            if n_out % 20000 == 0:
                print(f"    {n_out:,} records, {chars/1e6:.1f} M chars")
    os.replace(tmp_out, args.out)

    lic = os.path.join(os.path.dirname(os.path.abspath(args.out)), "LICENSE.txt")
    with open(lic, "w", encoding="utf-8") as f:
        f.write(f"Source: {args.dataset}\nLicence: {args.license}\n\n{CITATION}")

    print(
        f"\n  {n_in:,} raw records -> {n_out:,} prompt/response records\n"
        f"  {os.path.getsize(args.out):,} bytes of JSONL ({chars/1e6:.1f} M chars)\n"
        f"  attribution: {lic}"
    )
    if n_out == 0:
        print("ERROR: zero records emitted — the corpus is unusable")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
