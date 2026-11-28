#!/usr/bin/env python3
"""Phase Delta (P4) verification: segmented (O(N)) vs sliding-window training.

Drives the LIVE engine on :8080 through /brain/train.

  compare -- run the same corpus twice: once with `segmented: false` (sliding
             windows, every token re-processed up to `seq_len` times as windows
             over it) and once with `segmented: true` (contiguous chunks, each
             token in EXACTLY ONE forward pass, every position supervised).
             Reports steps, tokens processed and wall-clock real tokens/second.

The normalized metric is tokens/second, so the two runs need not process the same
number of tokens to be comparable.

Usage:
  python _phasedelta.py compare
"""
import json
import os
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.environ.get("ATLAS_BASE_URL", "http://localhost:8080")
SEED = 9090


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
    with urllib.request.urlopen(req, timeout=7200) as resp:
        r = json.loads(resp.read().decode("utf-8"))
    return r, time.monotonic() - t0


def run_determinism(tok, pairs):
    """Fixed segmented request; report the loss signature so two fresh-engine
    sessions (same weights, optimizer step 0) can be compared byte-for-byte."""
    body = {
        "pairs": pairs, "epochs": 1, "batch_size": 4, "lr": 3e-4,
        "seed": 4242, "save": False, "buckets": 8,
        "segmented": True, "max_examples": 6,
    }
    r, _dt = train(tok, body)
    sig = [round(x, 6) for x in r.get("losses", [])][:5]
    print(
        "DET_SIG " + json.dumps(
            {"seed": body["seed"], "segmented": True, "steps": r["steps"], "first5_losses": sig}
        ),
        flush=True,
    )
    print("  (restart the engine, run `determinism` again, compare DET_SIG lines)", flush=True)


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "compare"
    tok = load_token()
    pairs = load_corpus()
    print(f"corpus pairs: {len(pairs)}", flush=True)
    if which == "determinism":
        run_determinism(tok, pairs)
        return
    if which != "compare":
        print(f"unknown mode: {which}", flush=True)
        sys.exit(2)

    # Sliding: many short windows. Segmented: fewer full-length chunks. Both cap
    # the number of examples so the run stays bounded on the CPU-only engine.
    runs = (
        ("SLIDING   (windows)", {"segmented": False, "max_examples": 24}),
        ("SEGMENTED (chunks) ", {"segmented": True, "max_examples": 6}),
    )
    for label, extra in runs:
        body = {
            "pairs": pairs, "epochs": 1, "batch_size": 4, "lr": 3e-4,
            "seed": SEED, "save": False, "buckets": 8,
        }
        body.update(extra)
        r, dt = train(tok, body)
        if not r.get("success"):
            print(f"{label} FAILED: {r}", flush=True)
            sys.exit(1)
        tps = r["real_tokens"] / dt if dt > 0 else 0.0
        print(
            f"{label} examples={r['examples']:<3} steps={r['steps']:<3} "
            f"real_tok={r['real_tokens']:<6} | {dt:>7.2f}s | {tps:>8.2f} real tok/s | "
            f"first={r['first_loss']:.4f} last={r['last_loss']:.4f} "
            f"pct={r['pct_of_corpus']:.1f} seen={r['unique_examples_seen']}",
            flush=True,
        )
    sys.exit(0)


if __name__ == "__main__":
    main()
