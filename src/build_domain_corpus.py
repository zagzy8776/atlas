#!/usr/bin/env python3
# src/build_domain_corpus.py
# PATH A v10 — mixed-domain corpus forge for the next T4 run.
#
# WHY THIS EXISTS
# ---------------
# The T4 Ascent is GREEN (loss parity 1e-6, real curve) but it has only ever
# eaten WikiText. The next run trains on coding, physics/quantum/science,
# human-behavior patterns and language together. This script assembles that
# mixture WITHOUT touching the verified tokenizer/pack layer: it emits the same
# `prompt`/`response` JSONL schema `load_jsonl_corpus` reads (the loader joins
# prompt+"\n"+response into one doc, so the split must land on a line/paragraph
# boundary, never mid-token-stream), and packing is delegated to the existing
# `pack_shard` binary so the fingerprint gate stays the single source of truth.
#
# DOMAINS (weights are a --weights flag, these are the defaults)
#   language  0.40  existing data/corpus/wikitext103.jsonl (no re-download)
#   code      0.25  CodeSearchNet (Python) from HF parquet; docstring -> prompt,
#                   function body -> response; MIT licence per the dataset card
#   science   0.20  Wikipedia EN parquet, articles whose TITLE matches
#                   physics/quantum/chemistry/maths keyword regex; CC BY-SA
#   behavior  0.10  same Wikipedia parts, psychology/sociology/cognition regex
#   synth     0.05  existing synth_train.jsonl (project-internal)
#
# STREAMING + MEMORY
# ------------------
# Nothing is ever fully resident: parquet is read in row batches, the big
# wikitext JSONL is read line-by-line and ABANDONED once its char budget is
# filled, dedupe is a capped hash set, and the final mixture is a weighted
# interleave of the per-domain part files (one open handle each).
#
# THE MIXTURE IS CHAR-BUDGETED, NOT RECORD-COUNTED
# ------------------------------------------------
# Domains have wildly different record sizes (a code doc ~700 chars, a wiki
# article ~4k). Filling 25% of RECORDS with code would starve the model of code
# CHARS. Each domain gets a char budget = weight x --total-chars and stops when
# full; the interleave then pours the parts back proportionally to actual chars,
# so the achieved mixture is reported honestly in the manifest even if a source
# ran short.

import argparse
import hashlib
import http.client
import json
import os
import re
import socket
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

HF_TREE = "https://huggingface.co/api/datasets/{repo}/tree/main/{path}?recursive={rec}&limit=1000"
HF_DOWNLOAD = "https://huggingface.co/datasets/{repo}/resolve/main/{path}"
UA = {"User-Agent": "atlas-corpus-builder/1.0 (domain pretraining forge)"}

SCIENCE_TITLE_RE = re.compile(
    r"\b(physic|quantum|thermodynamic|relativit|particle|electromagnet|"
    r"mechanic|optic|astrophysic|cosmolog|astronom|chemist|mathematic|"
    r"statistic|entangle|superconduct|qubit|nuclear|spectroscop|"
    r"condensed matter|field theor|wave function|"
    r"biolog|molecul|genetic|algeb|geometr|calculus|geolog|immun|"
    r"virus|bacteri|energ)\w*", re.I)
BEHAVIOR_TITLE_RE = re.compile(
    r"\b(psycholog|cognitive|behavio|neurosci|sociolog|emotion|perception|"
    r"conditioning|memory|consciousness|mental|learning|anthropolog|"
    r"linguistic|decision|motivat|personalit|"
    r"societ|cultur|famil|educat)\w*", re.I)

LICENSES = {
    "language": "CC BY-SA (WikiText-103, Wikipedia-derived)",
    "code": "MIT (CodeSearchNet, per dataset card)",
    "science": "CC BY-SA 4.0 (Wikipedia EN)",
    "behavior": "CC BY-SA 4.0 (Wikipedia EN)",
    "synth": "project-internal (synthetic)",
}


def hf_list(repo, path="", recursive=True, cap=5000):
    """List files under a HF dataset repo path. Follows the Link pagination
    header; capped so a pathological repo cannot spin forever."""
    out, cursor = [], None
    for _ in range(50):
        url = HF_TREE.format(repo=repo, path=path, rec="true" if recursive else "false")
        if cursor:
            url += f"&cursor={urllib.parse.quote(cursor)}"
        req = urllib.request.Request(url, headers=UA)
        with urllib.request.urlopen(req, timeout=60) as r:
            page = json.loads(r.read().decode("utf-8"))
            link = r.headers.get("Link", "")
        out.extend(page)
        if len(out) >= cap:
            break
        m = re.search(r'<([^>]+)>;\s*rel="next"', link)
        if not m:
            break
        q = urllib.parse.urlparse(m.group(1)).query
        cursor = dict(urllib.parse.parse_qsl(q)).get("cursor")
        if not cursor:
            break
    return [e for e in out if e.get("type") == "file"]


def hf_download(repo, path, dest, attempts=14):
    """Fetch one repo file to dest (cached, .part-renamed, resumable).

    A completed `dest` is returned as-is — the v12 build reuses the v10 cache
    (12 wiki parts + python parquet ≈ 3.7 GB) and must not re-download it.
    Large CDN files stall mid-stream (seen: 403/522 MB then read-timeout), so
    each attempt resumes from the bytes already in .part via an HTTP Range
    request. A server that ignores Range answers 200 — then the partial is
    discarded and the read restarts, because appending a 200 body to a prefix
    corrupts the file. 14 attempts with 3·n s backoff spans ~5 min: local DNS
    (Errno 11002) has failed in multi-minute windows, and 6 fast retries died
    inside one."""
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        print(f"    cached: {dest} ({os.path.getsize(dest)/1e6:.0f} MB)")
        return dest
    os.makedirs(os.path.dirname(os.path.abspath(dest)), exist_ok=True)
    url = HF_DOWNLOAD.format(repo=repo, path=urllib.parse.quote(path))
    tmp = dest + ".part"
    for attempt in range(1, attempts + 1):
        have = os.path.getsize(tmp) if os.path.exists(tmp) else 0
        headers = dict(UA)
        if have:
            headers["Range"] = f"bytes={have}-"
        print(f"    fetching {repo}/{path} -> {dest}"
              + (f" (resume at {have/1e6:.1f} MB, attempt {attempt})" if have else ""))
        t0 = time.time()
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "ab") as f:
                if have and r.status != 206:
                    f.seek(0)
                    f.truncate(0)
                    have = 0
                total = int(r.headers.get("Content-Length") or 0) + have
                done = have
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
                    done += len(chunk)
                    if total and (done >> 20) % 64 == 0:
                        sys.stdout.write(f"\r      {done/1e6:8.1f}/{total/1e6:.1f} MB")
                        sys.stdout.flush()
            if total and done < total:
                raise http.client.IncompleteRead(b"", total - done)
            sys.stdout.write(f"\n      {os.path.getsize(tmp)/1e6:.1f} MB in "
                             f"{time.time()-t0:.0f}s\n")
            os.replace(tmp, dest)
            return dest
        except (TimeoutError, socket.timeout, urllib.error.URLError,
                http.client.IncompleteRead, ConnectionError) as e:
            print(f"\n      [warn] attempt {attempt} failed at "
                  f"{os.path.getsize(tmp)/1e6 if os.path.exists(tmp) else 0:.0f} MB: {e}")
            time.sleep(3 * attempt)
    raise SystemExit(f"ERROR: {repo}/{path} failed after {attempts} attempts")


def ascii_ratio(s):
    if not s:
        return 0.0
    return sum(1 for c in s if ord(c) < 128) / len(s)


def collapse(s):
    return re.sub(r"\s+", " ", s).strip()


def rec_hash(prompt, response):
    return hashlib.sha1((collapse(prompt) + "\x1f" + collapse(response))
                        .encode("utf-8", "ignore")).hexdigest()


def is_val(h):
    return int(h[:8], 16) % 64 == 0  # ~1.6% held out, deterministic


def split_prose(text, min_prompt=40):
    """Paragraph-boundary prompt/response split (same contract as
    fetch_corpus.py: line-quantised, never mid-word)."""
    t = text.strip()
    if len(t) < min_prompt * 2:
        return None
    cut = t.find("\n\n", min_prompt)
    if cut == -1:
        cut = t.find("\n", min_prompt)
    if cut == -1:
        cut = max(min_prompt, len(t) // 2)
    p, r = t[:cut].strip(), t[cut:].strip()
    if len(p) < min_prompt or len(r) < min_prompt:
        return None
    return p, r


class DomainWriter:
    """Streams one domain's records into parts/<d>.train.jsonl and
    parts/<d>.val.jsonl under a char budget, deduping globally."""

    def __init__(self, out_dir, domain, budget_chars, seen, max_records):
        self.domain = domain
        self.budget = budget_chars
        self.seen = seen
        self.max_records = max_records
        os.makedirs(os.path.join(out_dir, "parts"), exist_ok=True)
        self.f_train = open(os.path.join(out_dir, "parts", f"{domain}.train.jsonl"),
                            "w", encoding="utf-8")
        self.f_val = open(os.path.join(out_dir, "parts", f"{domain}.val.jsonl"),
                          "w", encoding="utf-8")
        self.chars = 0
        self.n_train = self.n_val = self.n_dup = self.n_reject = 0

    def add(self, prompt, response):
        if self.budget and self.chars >= self.budget:
            return False
        if self.max_records and (self.n_train + self.n_val) >= self.max_records:
            return False
        h = rec_hash(prompt, response)
        if h in self.seen:
            self.n_dup += 1
            return True
        if len(self.seen) < 2_000_000:
            self.seen.add(h)
        text = f"{prompt}\n{response}".strip()
        if len(text) < 120:
            self.n_reject += 1
            return True
        rec = {"prompt": prompt, "response": response,
               "source": self.domain, "license": LICENSES[self.domain]}
        line = json.dumps(rec, ensure_ascii=False)
        if is_val(h):
            self.f_val.write(line + "\n")
            self.n_val += 1
        else:
            self.f_train.write(line + "\n")
            self.n_train += 1
        self.chars += len(text)
        return True

    @property
    def full(self):
        return bool(self.budget) and self.chars >= self.budget

    def close(self):
        self.f_train.close()
        self.f_val.close()

    def stats(self):
        return {"domain": self.domain, "train_records": self.n_train,
                "val_records": self.n_val, "chars": self.chars,
                "duplicates": self.n_dup, "rejected": self.n_reject}


# ── Source emitters ──────────────────────────────────────────────────────────

def emit_existing_jsonl(path, writer, source_field="source"):
    """Records already shaped prompt/response: validate, dedupe, re-emit."""
    if not os.path.exists(path):
        print(f"    [warn] {path} missing — domain continues with other sources")
        return
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if writer.full:
                break
            line = line.strip()
            if not line:
                continue
            try:
                v = json.loads(line)
            except json.JSONDecodeError:
                continue
            p, r = v.get("prompt"), v.get("response")
            if isinstance(p, str) and isinstance(r, str) and p and r:
                writer.add(p, r)


def wiki_parts(cache, repo, part_re, max_parts, probe=False):
    """Locate (and, unless probe, download) the parquet parts for one wiki
    snapshot. Parts are alphabetical; keyword filtering over the first N parts
    biases toward titles early in the alphabet — recorded in the manifest."""
    files = hf_list(repo, "", recursive=True)
    parts = sorted(e["path"] for e in files if part_re.search(e["path"]))
    if not parts:
        raise SystemExit(f"ERROR: no parquet matching {part_re.pattern} in {repo}")
    chosen = parts[:max_parts]
    for p in chosen:
        print(f"    part: {p} ({next(e['size'] for e in files if e['path'] == p)/1e6:.0f} MB)")
    if probe:
        return []
    return [hf_download(repo, p, os.path.join(cache, p.replace("/", "__")))
            for p in chosen]


def emit_wikipedia(paths, writer, title_re):
    import pyarrow.parquet as pq
    for path in paths:
        if writer.full:
            break
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(batch_size=256, columns=["title", "text"]):
            titles = batch.column(0).to_pylist()
            texts = batch.column(1).to_pylist()
            for title, text in zip(titles, texts):
                if writer.full:
                    break
                if not isinstance(text, str) or not title:
                    continue
                if not title_re.search(title):
                    continue
                sr = split_prose(text)
                if sr:
                    writer.add(*sr)


def emit_code_search_net(lang_paths, writer, per_lang_cap=0):
    """lang_paths: [(language, parquet_path)] in emission order. Per-language
    cap keeps the code domain MULTI-language: without it the first language
    fills the whole budget (v11: python took all 87.5M chars)."""
    import pyarrow.parquet as pq
    for lang, path in lang_paths:
        if writer.full:
            break
        start = writer.chars
        pf = pq.ParquetFile(path)
        cols = ["func_code_string", "func_documentation_string"]
        for batch in pf.iter_batches(batch_size=256, columns=cols):
            if writer.full:
                break
            if per_lang_cap and writer.chars - start >= per_lang_cap:
                print(f"    [{lang}] per-language cap {per_lang_cap:,} chars reached")
                break
            codes = batch.column(0).to_pylist()
            docs = batch.column(1).to_pylist()
            for code, doc in zip(codes, docs):
                if writer.full:
                    break
                if not isinstance(code, str) or not isinstance(doc, str):
                    continue
                if len(code) < 200 or len(doc) < 24:
                    continue
                if ascii_ratio(code) < 0.85:  # heavy math/unicode byte-explodes
                    continue
                writer.add(doc.strip(), code)


def probe_report(repo, part_re, label):
    try:
        files = [e for e in hf_list(repo) if part_re.search(e["path"])]
        if files:
            total = sum(e["size"] for e in files[:2])
            print(f"  {label}: OK — {len(files)} part(s), first 2 = {total/1e6:.0f} MB "
                  f"({files[0]['path']})")
        else:
            print(f"  {label}: repo reachable but NO file matches {part_re.pattern}")
    except Exception as e:
        print(f"  {label}: UNREACHABLE — {e}")


def interleave(out_dir, domains):
    """Weighted interleave: repeatedly write one record from the domain whose
    char-fill ratio (emitted/budget) is lowest — proportional pouring without
    pre-computing per-record quotas."""
    weights = {d: d_budgets[d] for d in domains}
    handles, ratios, chars = {}, {}, {}
    for d in domains:
        path = os.path.join(out_dir, "parts", f"{d}.train.jsonl")
        if not os.path.exists(path) or os.path.getsize(path) == 0:
            continue
        handles[d] = open(path, "r", encoding="utf-8")
        ratios[d], chars[d] = 0.0, 0.0
    tmp = os.path.join(out_dir, "mixed_train.jsonl.part")
    n = 0
    with open(tmp, "w", encoding="utf-8") as out:
        while handles:
            # least-filled domain first: emitted_chars / budget
            d = min(handles, key=lambda k: ratios[k])
            line = handles[d].readline()
            if not line:
                handles[d].close()
                del handles[d]
                continue
            out.write(line)
            n += 1
            chars[d] += len(line)
            ratios[d] = chars[d] / max(1.0, float(weights[d]))
    os.replace(tmp, os.path.join(out_dir, "mixed_train.jsonl"))
    print(f"  mixed_train.jsonl: {n:,} records")


d_budgets = {}


def main():
    global d_budgets
    ap = argparse.ArgumentParser(description="Path A v10 mixed-domain corpus forge")
    ap.add_argument("--out", default="data/corpus/domain_v10")
    ap.add_argument("--cache", default="data/corpus/download_v10")
    ap.add_argument("--total-chars", type=int, default=30_000_000)
    ap.add_argument("--weights", default="language=0.40,code=0.25,science=0.20,behavior=0.10,synth=0.05")
    ap.add_argument("--max-wiki-parts", type=int, default=2,
                    help="Wikipedia parquet parts to download (~500 MB each)")
    ap.add_argument("--max-records-per-domain", type=int, default=400_000)
    ap.add_argument("--wikitext", default="data/corpus/wikitext103.jsonl")
    ap.add_argument("--synth", default="synth_train.jsonl")
    ap.add_argument("--code-repo", default="code_search_net")
    ap.add_argument("--code-langs", default="python",
                    help="comma-separated CodeSearchNet languages, emitted in order")
    ap.add_argument("--code-parts-per-lang", type=int, default=1)
    ap.add_argument("--wiki-repo", default="wikimedia/wikipedia")
    ap.add_argument("--probe", action="store_true",
                    help="check source availability, download nothing")
    ap.add_argument("--pack", action="store_true",
                    help="after building, run pack_shard on train+val")
    ap.add_argument("--pack-bin", default="target/release/pack_shard.exe")
    ap.add_argument("--vocab", default="checkpoints/production_tokenizer_16k.bin")
    args = ap.parse_args()

    weights = {}
    for kv in args.weights.split(","):
        k, v = kv.split("=")
        weights[k.strip()] = float(v)
    total_w = sum(weights.values())
    d_budgets = {d: args.total_chars * w / total_w for d, w in weights.items()}
    print(f"char budgets (total {args.total_chars:,}):")
    for d, b in d_budgets.items():
        print(f"  {d:10s} w={weights[d]:.2f} -> {b:,.0f} chars")

    if args.probe:
        print("\nPROBE (no downloads):")
        print(f"  language: {'OK' if os.path.exists(args.wikitext) else 'MISSING'} "
              f"({args.wikitext})")
        print(f"  synth:    {'OK' if os.path.exists(args.synth) else 'MISSING'} "
              f"({args.synth})")
        for lang in [l.strip() for l in args.code_langs.split(",") if l.strip()]:
            probe_report(args.code_repo, re.compile(rf"{lang}/.*train.*\.parquet$"),
                         f"code:{lang}")
        probe_report(args.wiki_repo, re.compile(r"20231101\.en/train-.*\.parquet$"), "wiki")
        return 0

    os.makedirs(args.out, exist_ok=True)
    os.makedirs(args.cache, exist_ok=True)
    seen = set()
    stats = []

    # 1. Wikipedia parts once — science and behavior filter the SAME cache.
    print("\nwiki parts:")
    wiki_paths = wiki_parts(args.cache, args.wiki_repo,
                            re.compile(r"20231101\.en/train-.*\.parquet$"),
                            args.max_wiki_parts)

    # 2. Code parquets — one or more languages, first N train parts each.
    print("\ncode parts:")
    code_files = hf_list(args.code_repo, "", recursive=True)
    code_langs = [l.strip() for l in args.code_langs.split(",") if l.strip()]
    lang_paths = []
    for lang in code_langs:
        parts = sorted(files_by_re(code_files, rf"{lang}/.*train.*\.parquet$"),
                       key=lambda t: t[0])
        if not parts:
            print(f"    [warn] no train parquet for {lang!r} in repo — skipped")
            continue
        for path, size in parts[:args.code_parts_per_lang]:
            print(f"    part: {path} ({size/1e6:.0f} MB)")
            lang_paths.append((lang, hf_download(
                args.code_repo, path, os.path.join(args.cache, path.replace("/", "__")))))
    if not lang_paths:
        print("    [warn] code domain will be EMPTY")
    per_lang_cap = int(d_budgets["code"] / len(lang_paths)) if lang_paths else 0

    # 3. Stream every domain into its part files.
    plan = [
        ("language", lambda w: emit_existing_jsonl(args.wikitext, w)),
        ("code", lambda w: emit_code_search_net(lang_paths, w, per_lang_cap)
         if lang_paths else None),
        ("science", lambda w: emit_wikipedia(wiki_paths, w, SCIENCE_TITLE_RE)),
        ("behavior", lambda w: emit_wikipedia(wiki_paths, w, BEHAVIOR_TITLE_RE)),
        ("synth", lambda w: emit_existing_jsonl(args.synth, w)),
    ]
    for domain, emit in plan:
        print(f"\ndomain {domain}:")
        w = DomainWriter(args.out, domain, d_budgets[domain], seen,
                         args.max_records_per_domain)
        emit(w)
        w.close()
        st = w.stats()
        stats.append(st)
        print(f"  train {st['train_records']:,} val {st['val_records']:,} "
              f"chars {st['chars']:,} dups {st['duplicates']:,}")

    # 4. Interleave + val concat.
    print("\nmixture:")
    interleave(args.out, [d for d, _ in plan])
    with open(os.path.join(args.out, "mixed_val.jsonl"), "w", encoding="utf-8") as out:
        for d, _ in plan:
            p = os.path.join(args.out, "parts", f"{d}.val.jsonl")
            if os.path.exists(p):
                with open(p, "r", encoding="utf-8") as f:
                    out.write(f.read())

    # 5. Manifest.
    manifest = {
        "total_chars_target": args.total_chars,
        "weights": weights,
        "char_budgets": d_budgets,
        "domains": stats,
        "wiki_parts": args.max_wiki_parts,
        "vocab": args.vocab,
        "note": "wiki parts are alphabetical; keyword filter sees that slice only",
    }
    with open(os.path.join(args.out, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    with open(os.path.join(args.out, "LICENSES.txt"), "w", encoding="utf-8") as f:
        for d, lic in LICENSES.items():
            f.write(f"{d}: {lic}\n")
    print(f"\nmanifest -> {args.out}/manifest.json")

    # 6. Optional packing through the project's own gate.
    if args.pack:
        import subprocess
        for name in ("mixed_train", "mixed_val"):
            cmd = [os.path.abspath(args.pack_bin),
                   "--corpus", os.path.join(args.out, f"{name}.jsonl"),
                   "--out", os.path.join(args.out, f"{name}.shard.bin"),
                   "--vocab", args.vocab]
            print(f"\n$ {' '.join(cmd)}")
            rc = subprocess.run(cmd).returncode
            if rc != 0:
                print(f"ERROR: pack_shard failed for {name}")
                return 1
    return 0


def files_by_re(entries, pattern):
    rx = re.compile(pattern)
    return [(e["path"], e["size"]) for e in entries if rx.search(e["path"])]


if __name__ == "__main__":
    raise SystemExit(main())
