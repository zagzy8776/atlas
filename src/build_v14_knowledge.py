#!/usr/bin/env python3
# src/build_v14_knowledge.py
# SPEC-v14-knowledge-corpus builder — widen the knowledge mix (math, books,
# more code languages, social/communications) on top of the v12 replay, with
# the v13 dialogue envelope pinned at the end of the train jsonl.
#
# Reuses build_domain_corpus machinery (hf_list/hf_download/DomainWriter/
# interleave/split_prose) so the proven streaming + dedupe + fingerprint-gate
# behavior stays identical. New emitters live here.
#
# Sources (probed 2026-11-05, see the SPEC):
#   math    open-web-math/open-web-math      first 2 parquet parts, column "text"
#   books   gutenberg.org /cache/epub/{id}/pg{id}.txt   (~440 classic IDs, public domain)
#   code    code_search_net javascript/php/ruby parquet + bigcode/the-stack-smol data/rust/data.json
#   social  reddit_tifu tifu_all_tokenized_and_filtered.json.gz
#   replay  data/corpus/domain_v12/mixed_train.jsonl   (hash-strided 40% sample)
#   dialogue data/corpus/domain_v13/mixed_train.jsonl [SYSTEM] lines, APPENDED after
#           the interleave so trainer val (last 16 windows of the packed shard)
#           still measures dialogue.
#
# The tokenizer is NEVER retrained here: packing goes through pack_shard with
# checkpoints/tokenizer_domain_v10.bin and its fingerprint gate.

import argparse
import gzip
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_domain_corpus as bdc
from build_domain_corpus import (DomainWriter, ascii_ratio, files_by_re,
                                 hf_download, hf_list, interleave, split_prose)

GUTENBERG_URL = "https://www.gutenberg.org/cache/epub/{bid}/pg{bid}.txt"
GUTENBERG_START_RE = re.compile(r"\*\*\* ?START OF (THE|THIS) PROJECT GUTENBERG EBOOK .*\n")
GUTENBERG_END_RE = re.compile(r"\*\*\* ?END OF (THE|THIS) PROJECT GUTENBERG EBOOK")

SYSTEM_LINE = "[SYSTEM]"

# Classic public-domain IDs, curated (each entry hand-chosen; failures and 404s
# are skipped, never fatal — the manifest records what actually filled).
GUTENBERG_IDS = [
    1342, 84, 2701, 1661, 98, 1400, 46, 345, 174, 76, 2600, 2554, 1184, 5200,
    1080, 43, 35, 36, 11, 12, 1232, 1497, 4300, 145, 161, 158, 768, 1260, 730,
    766, 6130, 1727, 996, 74, 863, 2852, 209, 16, 55, 205, 120, 2500, 3207,
    1998, 408, 100, 2542, 16328, 5147, 2814, 4363, 829, 28054, 1399, 2657,
    33, 215, 910, 1074, 219, 45, 514, 113, 479, 799, 132, 23, 64317, 7849,
    1952, 160, 1138, 233, 4443, 155, 1023, 394, 121, 105, 141, 964, 786,
    883, 580, 599, 1459, 1079, 521, 5000, 940, 60, 2845, 95, 1251, 21, 2591,
    1597, 289, 271, 236, 2226, 5230, 97, 1250, 1322, 12284, 5001, 37134,
    10, 2707, 674, 1408, 147, 203, 2376, 20203, 575, 550, 2147, 2148,
]
GUTENBERG_IDS = list(dict.fromkeys(GUTENBERG_IDS))

# DomainWriter reads bdc.LICENSES at add-time, so the new domains must be
# added to the module dict itself (a copy would KeyError on every record).
bdc.LICENSES.update({
    "math": "per open-web-math dataset card (web-derived math text)",
    "books": "Public domain (Project Gutenberg)",
    "rust": "Other/FOSS (the-stack-smol, per dataset card)",
    "social": "per reddit_tifu dataset card (research use)",
    "replay": "v12 corpus mix (per source record)",
    "dialogue": "v13 dialogue sources (CC BY-SA 3.0 / Apache 2.0 / research use)",
})


def sha1_int16(text):
    import hashlib
    return int(hashlib.sha1(text.encode("utf-8", "ignore")).hexdigest()[:8], 16) % 65536


def chunk_prose(text, target=4000):
    """Yield ~target-char chunks cut on paragraph boundaries."""
    paras = re.split(r"\n\s*\n", text)
    buf = []
    size = 0
    for p in paras:
        p = p.strip()
        if not p:
            continue
        buf.append(p)
        size += len(p) + 2
        if size >= target:
            yield "\n\n".join(buf)
            buf, size = [], 0
    if size >= 120:
        yield "\n\n".join(buf)


def strip_gutenberg(text):
    m1 = GUTENBERG_START_RE.search(text)
    m2 = GUTENBERG_END_RE.search(text, m1.end() if m1 else 0)
    if m1 and m2:
        return text[m1.end():m2.start()]
    return None


def emit_gutenberg(writer, cache, min_body=2000):
    ok = fail = 0
    for bid in GUTENBERG_IDS:
        if writer.full:
            break
        dest = os.path.join(cache, f"gutenberg_pg{bid}.txt")
        try:
            if not (os.path.exists(dest) and os.path.getsize(dest) > 0):
                os.makedirs(cache, exist_ok=True)
                got = False
                for attempt in range(3):
                    try:
                        req = urllib.request.Request(
                            GUTENBERG_URL.format(bid=bid), headers=bdc.UA)
                        with urllib.request.urlopen(req, timeout=60) as r:
                            data = r.read()
                        if len(data) > 2000:
                            tmp = dest + ".part"
                            with open(tmp, "wb") as f:
                                f.write(data)
                            os.replace(tmp, dest)
                            got = True
                            break
                    except (urllib.error.URLError, TimeoutError, OSError) as e:
                        if attempt == 2:
                            print(f"      [warn] pg{bid}: {e}")
                        time.sleep(2 * (attempt + 1))
                if not got:
                    fail += 1
                    continue
            raw = open(dest, "rb").read()
            text = raw.decode("utf-8", "ignore")
            body = strip_gutenberg(text)
            if not body or len(body) < min_body:
                fail += 1
                continue
            n0 = writer.chars
            for chunk in chunk_prose(body):
                if writer.full:
                    break
                sr = split_prose(chunk)
                if sr:
                    writer.add(*sr)
            if writer.chars > n0:
                ok += 1
            else:
                fail += 1
            time.sleep(0.15)
        except Exception as e:  # one bad book must never kill the build
            print(f"      [warn] pg{bid}: {type(e).__name__}: {e}")
            fail += 1
    print(f"    gutenberg: {ok} book(s) contributed, {fail} skipped")


def emit_openwebmath(paths, writer):
    import pyarrow.parquet as pq
    for path in paths:
        if writer.full:
            break
        pf = pq.ParquetFile(path)
        names = [c for c in ("text", "content", "page_text") if c in pf.schema_arrow.names]
        if not names:
            raise SystemExit(f"ERROR: no text column in {path} "
                             f"({pf.schema_arrow.names})")
        for batch in pf.iter_batches(batch_size=128, columns=[names[0]]):
            if writer.full:
                break
            for t in batch.column(0).to_pylist():
                if writer.full:
                    break
                if not isinstance(t, str) or len(t) < 200:
                    continue
                if ascii_ratio(t) < 0.9:
                    continue
                sr = split_prose(t)
                if sr:
                    writer.add(*sr)


def emit_csn(lang_paths, writer, per_lang_cap):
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
                print(f"    [{lang}] cap {per_lang_cap:,} reached")
                break
            for code, doc in zip(batch.column(0).to_pylist(),
                                 batch.column(1).to_pylist()):
                if writer.full:
                    break
                if not isinstance(code, str) or not isinstance(doc, str):
                    continue
                if len(code) < 200 or len(doc) < 24:
                    continue
                if ascii_ratio(code) < 0.85:
                    continue
                writer.add(doc.strip(), code)


def emit_rust(path, writer):
    with open(path, "r", encoding="utf-8") as f:
        items = json.load(f)
    n = 0
    for it in items:
        if writer.full:
            break
        code = it.get("content") if isinstance(it, dict) else None
        if not isinstance(code, str) or len(code) < 200:
            continue
        if ascii_ratio(code) < 0.85:
            continue
        cut = code.find("\n\n")
        if cut == -1 or cut < 8 or cut > 160:
            cut = code.find("\n")
            if cut == -1 or cut < 8:
                continue
        head, rest = code[:cut].strip(), code[cut:].strip()
        if len(rest) < 120 or len(head) < 8:
            continue
        writer.add(head, rest)
        n += 1
    print(f"    rust: {n} file(s) emitted")


def emit_reddit_tifu(path, writer):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        items = json.load(f)
    n = 0
    for it in items:
        if writer.full:
            break
        if not isinstance(it, dict):
            continue
        body = it.get("documents")
        title = it.get("title")
        if not isinstance(body, str) or not isinstance(title, str):
            continue
        if len(body) < 400 or not title.strip():
            continue
        if ascii_ratio(body) < 0.9:
            continue
        writer.add(title.strip(), body.strip())
        n += 1
    print(f"    tifu: {n} post(s) emitted")


def emit_replay(path, writer, keep_pct=40):
    """Deterministic hash-strided sample of the v12 knowledge mix."""
    n = kept = 0
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if writer.full:
                break
            n += 1
            line = line.strip()
            if not line:
                continue
            try:
                v = json.loads(line)
            except json.JSONDecodeError:
                continue
            p, r = v.get("prompt"), v.get("response")
            if not (isinstance(p, str) and isinstance(r, str) and p and r):
                continue
            if sha1_int16(p) % 100 >= keep_pct:
                continue
            writer.add(p, r)
            kept += 1
    print(f"    replay: kept {kept} of {n} line(s)")


def emit_dialogue(path, writer):
    """v13 envelope threads (prompt starts with [SYSTEM], response may be '')."""
    n = 0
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
            p = v.get("prompt")
            if isinstance(p, str) and p.startswith(SYSTEM_LINE):
                writer.add(p, v.get("response") or "")
                n += 1
    print(f"    dialogue: {n} thread(s)")


def main():
    ap = argparse.ArgumentParser(description="SPEC-v14 knowledge corpus forge")
    ap.add_argument("--out", default="data/corpus/domain_v14")
    ap.add_argument("--cache", default="data/corpus/download_v14")
    ap.add_argument("--total-chars", type=int, default=450_000_000)
    ap.add_argument("--weights",
                    default="replay=0.33,math=0.22,code=0.18,books=0.13,social=0.09")
    ap.add_argument("--math-parts", type=int, default=2)
    ap.add_argument("--math-repo", default="open-web-math/open-web-math")
    ap.add_argument("--csn-repo", default="code_search_net")
    ap.add_argument("--csn-langs", default="javascript,php,ruby")
    ap.add_argument("--rust-repo", default="bigcode/the-stack-smol")
    ap.add_argument("--rust-path", default="data/rust/data.json")
    ap.add_argument("--tifu-repo", default="reddit_tifu")
    ap.add_argument("--tifu-path",
                    default="data/tifu_all_tokenized_and_filtered.json.gz")
    ap.add_argument("--replay", default="data/corpus/domain_v12/mixed_train.jsonl")
    ap.add_argument("--dialogue", default="data/corpus/domain_v13/mixed_train.jsonl")
    ap.add_argument("--max-records-per-domain", type=int, default=600_000)
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--pack", action="store_true")
    ap.add_argument("--pack-bin", default="target/release/pack_shard.exe")
    ap.add_argument("--vocab", default="checkpoints/tokenizer_domain_v10.bin")
    args = ap.parse_args()

    weights = {}
    for kv in args.weights.split(","):
        k, v = kv.split("=")
        weights[k.strip()] = float(v)
    tw = sum(weights.values())
    budgets = {d: args.total_chars * w / tw for d, w in weights.items()}
    print(f"char budgets (total {args.total_chars:,}):")
    for d, b in budgets.items():
        print(f"  {d:10s} w={weights[d]:.2f} -> {b:,.0f} chars")
    dialogue_budget = 20_000_000  # v13 dialogue supply is ~18.3M chars

    if args.probe:
        print("\nPROBE (no downloads):")
        for name, path in [("replay", args.replay), ("dialogue", args.dialogue)]:
            print(f"  {name:9s}: {'OK' if os.path.exists(path) else 'MISSING'} ({path})")
        bdc.probe_report(args.math_repo, re.compile(r"data/train-.*\.parquet$"), "math")
        for lang in [l.strip() for l in args.csn_langs.split(",") if l.strip()]:
            bdc.probe_report(args.csn_repo,
                             re.compile(rf"{lang}/train.*\.parquet$"), f"csn:{lang}")
        bdc.probe_report(args.rust_repo, re.compile(re.escape(args.rust_path) + "$"), "rust")
        bdc.probe_report(args.tifu_repo, re.compile(re.escape(args.tifu_path) + "$"), "tifu")
        print(f"  gutenberg : {len(GUTENBERG_IDS)} id(s) listed")
        return 0

    os.makedirs(args.out, exist_ok=True)
    os.makedirs(args.cache, exist_ok=True)
    seen = set()
    stats = []

    def writer_for(domain, budget):
        return DomainWriter(args.out, domain, budget, seen,
                            args.max_records_per_domain)

    # 1. math parquets
    print("\nmath parts:")
    math_files = hf_list(args.math_repo, "", recursive=True)
    parts = sorted(p for p, _ in files_by_re(math_files, r"data/train-.*\.parquet$"))
    math_paths = [hf_download(args.math_repo, p,
                              os.path.join(args.cache, p.replace("/", "__")))
                  for p in parts[:args.math_parts]]

    # 2. code: csn langs + rust
    print("\ncode parts:")
    code_files = hf_list(args.csn_repo, "", recursive=True)
    lang_paths = []
    for lang in [l.strip() for l in args.csn_langs.split(",") if l.strip()]:
        ps = sorted(files_by_re(code_files, rf"{lang}/train.*\.parquet$"))
        if not ps:
            print(f"    [warn] no parquet for {lang!r}")
            continue
        for path, size in ps[:1]:
            lang_paths.append((lang, hf_download(
                args.csn_repo, path, os.path.join(args.cache, path.replace("/", "__")))))
    rust_path = hf_download(args.rust_repo, args.rust_path,
                            os.path.join(args.cache, args.rust_path.replace("/", "__")))
    tifu_path = hf_download(args.tifu_repo, args.tifu_path,
                            os.path.join(args.cache, args.tifu_path.replace("/", "__")))

    # 3. stream domains
    plan = [
        ("replay", lambda w: emit_replay(args.replay, w)),
        ("math", lambda w: emit_openwebmath(math_paths, w)),
        ("code", lambda w: (emit_csn(lang_paths, w,
                                     int(budgets["code"] / max(1, len(lang_paths) + 1)))
                            if lang_paths else None,
                            emit_rust(rust_path, w))),
        ("books", lambda w: emit_gutenberg(w, args.cache)),
        ("social", lambda w: emit_reddit_tifu(tifu_path, w)),
    ]
    for domain, emit in plan:
        print(f"\ndomain {domain}:")
        w = writer_for(domain, budgets[domain])
        emit(w)
        w.close()
        st = w.stats()
        stats.append(st)
        print(f"  train {st['train_records']:,} val {st['val_records']:,} "
              f"chars {st['chars']:,} dups {st['duplicates']:,}")

    print("\ndomain dialogue (pinned, not interleaved):")
    dw = writer_for("dialogue", dialogue_budget)
    emit_dialogue(args.dialogue, dw)
    dw.close()
    dst = dw.stats()
    stats.append(dst)
    print(f"  train {dst['train_records']:,} val {dst['val_records']:,} "
          f"chars {dst['chars']:,}")

    # 4. interleave non-dialogue domains, then append dialogue at the END.
    print("\nmixture:")
    bdc.d_budgets = budgets
    interleave(args.out, [d for d, _ in plan])
    with open(os.path.join(args.out, "mixed_train.jsonl"), "a",
              encoding="utf-8") as out:
        with open(os.path.join(args.out, "parts", "dialogue.train.jsonl"),
                  "r", encoding="utf-8") as f:
            out.write(f.read())
    with open(os.path.join(args.out, "mixed_val.jsonl"), "w",
              encoding="utf-8") as out:
        for d, _ in plan + [("dialogue", None)]:
            p = os.path.join(args.out, "parts", f"{d}.val.jsonl")
            if os.path.exists(p):
                with open(p, "r", encoding="utf-8") as f:
                    out.write(f.read())

    # 5. manifest + licenses
    manifest = {
        "total_chars_target": args.total_chars,
        "weights": weights,
        "char_budgets": budgets,
        "dialogue_budget": dialogue_budget,
        "dialogue_pinned": True,
        "domains": stats,
        "sources": {
            "math": args.math_repo, "code_csn": args.csn_repo,
            "code_rust": f"{args.rust_repo}#{args.rust_path}",
            "social": f"{args.tifu_repo}#{args.tifu_path}",
            "replay": args.replay, "dialogue": args.dialogue,
            "books": "gutenberg.org cache/epub (public domain)",
        },
        "vocab": args.vocab,
    }
    with open(os.path.join(args.out, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    with open(os.path.join(args.out, "LICENSES.txt"), "w", encoding="utf-8") as f:
        for d, lic in bdc.LICENSES.items():
            f.write(f"{d}: {lic}\n")
    print(f"\nmanifest -> {args.out}/manifest.json")

    # 6. pack through the project gate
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


if __name__ == "__main__":
    raise SystemExit(main())
