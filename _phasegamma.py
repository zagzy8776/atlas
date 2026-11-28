#!/usr/bin/env python3
"""Phase Gamma (P3) verification: length-bucketed batching vs the flat Beta mix.

Drives the LIVE engine on :8080 through /brain/train.

  compare  -- run the SAME corpus, batch size, seed and epoch count twice: once
              with `buckets: 1` (Phase Beta flat per-epoch shuffle) and once with
              `buckets: 8` (Phase Gamma length buckets). Reports steps, real
              tokens processed, the tokens a fixed-width padded kernel *would*
              have touched, the padding overhead each ordering implies, and
              wall-clock real tokens/s.

Scale is bounded by ATLAS_MAX_EXAMPLES (default 60). The corpus expands to one
example PER TOKEN POSITION and a CPU batch step is ~20-40 s, so full-corpus epochs
would take hours; see _phasebeta.py for the full rationale.

Usage:
  python _phasegamma.py compare
"""
import json
import os
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.environ.get("ATLAS_BASE_URL", "http://localhost:8080")
MAX_EXAMPLES = int(os.environ.get("ATLAS_MAX_EXAMPLES", "60"))
SEED = 4242


def load_token():
    with open(os.path.join(HERE, ".env"), encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("ATLAS_API_TOKEN="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    return ""


def load_corpus():
    pairs = []
    with open(os.path.join(HERE, "data", "distill_corpus.jsonl"), encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                row = json.loads(line)
                pairs.append([row["prompt"], row.get("response", "")])
    return pairs


def train(tok, body):
    req = urllib.request.Request(
        BASE + "/brain/train",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "x-atlas-token": tok},
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=3600) as resp:
        r = json.loads(resp.read().decode("utf-8"))
    return r, time.monotonic() - t0


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "compare"
    if which != "compare":
        print(f"unknown mode: {which}", flush=True)
        sys.exit(2)

    tok = load_token()
    pairs = load_corpus()
    print(f"corpus pairs: {len(pairs)}  (max_examples={MAX_EXAMPLES})", flush=True)

    for label, buckets in (("BETA  (flat mix)", 1), ("GAMMA (bucketed)", 8)):
        body = {
            "pairs": pairs, "max_examples": MAX_EXAMPLES, "epochs": 1,
            "batch_size": 4, "lr": 3e-4, "seed": SEED, "save": False,
            "buckets": buckets,
        }
        r, dt = train(tok, body)
        tps = r["real_tokens"] / dt if dt > 0 else 0.0
        print(
            f"{label}  steps={r['steps']:<3} real_tok={r['real_tokens']:<5} "
            f"padded_tok={r['padded_tokens']:<6} pad_overhead={r['padding_overhead_pct']:>5.1f}% | "
            f"{dt:>6.2f}s | {tps:>7.1f} real tok/s | "
            f"pct={r['pct_of_corpus']:.1f} seen={r['unique_examples_seen']}",
            flush=True,
        )
    sys.exit(0)


if __name__ == "__main__":
    main()
