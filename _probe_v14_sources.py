#!/usr/bin/env python3
# scratch: probe v14 candidate sources on HF (listings only, no downloads)
import re
import sys

sys.path.insert(0, "src")
from build_domain_corpus import hf_list, probe_report

CANDIDATES = [
    ("math:open-web-math", "open-web-math/open-web-math", r"\.parquet$"),
    ("math:turbo-openwebmath", "turbo-openwebmath/openwebmath-filtered-v1.1", r"\.parquet$"),
    ("books:pg19", "deepmind/pg19", r"\.(parquet|csv)$"),
    ("books:gutenberg-hf", "james-burton/gutenberg-books", r"\.parquet$"),
    ("code:stack-smol-rust", "bigcode/the-stack-smol", r"rust/train.*\.parquet$"),
    ("code:csn-javascript", "code_search_net", r"javascript/train.*\.parquet$"),
    ("code:csn-php", "code_search_net", r"php/train.*\.parquet$"),
    ("code:csn-ruby", "code_search_net", r"ruby/train.*\.parquet$"),
    ("social:reddit-tifu", "reddit_tifu", r"\.parquet$"),
    ("social:blogs", "tasksource/blog-authorship", r"\.(parquet|csv)$"),
    ("social:convai2", "Mrs ale/ConvAI2", r"\.(parquet|json)$"),
]

for label, repo, pat in CANDIDATES:
    try:
        files = hf_list(repo, "", recursive=True)
        rx = re.compile(pat)
        hits = [e for e in files if rx.search(e.get("path", ""))]
        if hits:
            total = sum(e["size"] for e in hits)
            n = len(hits)
            sample = ", ".join(e["path"] for e in hits[:3])
            print(f"{label}: OK — {n} file(s), {total/1e9:.2f} GB total; e.g. {sample}")
        else:
            print(f"{label}: repo reachable but 0 files match {pat} "
                  f"({len(files)} files listed)")
    except Exception as e:
        print(f"{label}: FAIL — {type(e).__name__}: {e}")
