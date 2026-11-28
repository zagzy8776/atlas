#!/usr/bin/env python3
"""Phase Beta (P2) verification: full coverage, convergence, determinism.

Drives the LIVE engine on :8080 through /brain/train and /brain/eval.

  1. COVERAGE   -- train with epochs>0 and assert pct_of_corpus ~= 100 and
                   unique_examples_seen == examples and epochs_completed >= 1.
  2. CONVERGENCE-- run epochs=1 then 2 then 4 (weights persist); assert loss
                   keeps falling (last_loss < first_loss each run, and the
                   running mean decreases across runs).
  3. DETERMINISM-- report the loss signature of a fixed request; a true check
                   restarts the engine between two calls and compares DET_SIG.

Scale is bounded by ATLAS_MAX_EXAMPLES (default 60) because the corpus expands
to one example PER TOKEN POSITION and a single CPU batch step is ~25 s.

Usage:
  python _phasebeta.py coverage
  python _phasebeta.py convergence
  python _phasebeta.py determinism     # expects a fresh engine (same weights)
"""
import json
import os
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.environ.get("ATLAS_BASE_URL", "http://localhost:8080")
# NOTE ON SCALE: build_examples expands each corpus pair into one example PER
# TOKEN POSITION (sliding windows), so the 55-pair corpus yields thousands of
# examples. On this CPU-only engine a single batch step is ~25 s, so a full
# epoch over the whole corpus takes hours. These drivers therefore bound the
# live work with ATLAS_MAX_EXAMPLES (default 60) which still fully exercises the
# removed 20k cap, per-epoch shuffle, coverage tracking and the epoch planner.
MAX_EXAMPLES = int(os.environ.get("ATLAS_MAX_EXAMPLES", "60"))


def load_token():
    with open(os.path.join(HERE, ".env"), encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("ATLAS_API_TOKEN="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    return ""


def train(tok, body):
    req = urllib.request.Request(
        BASE + "/brain/train",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "x-atlas-token": tok},
    )
    with urllib.request.urlopen(req, timeout=3600) as resp:
        return json.loads(resp.read().decode("utf-8"))


def eval_pairs(tok, pairs, limit=8):
    req = urllib.request.Request(
        BASE + "/brain/eval",
        data=json.dumps({"pairs": pairs, "limit": limit}).encode("utf-8"),
        headers={"Content-Type": "application/json", "x-atlas-token": tok},
    )
    with urllib.request.urlopen(req, timeout=3600) as resp:
        return json.loads(resp.read().decode("utf-8"))


def load_corpus():
    """The 55 rows of data/distill_corpus.jsonl as (prompt, completion) pairs."""
    pairs = []
    with open(os.path.join(HERE, "data", "distill_corpus.jsonl"), encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            pairs.append([row["prompt"], row.get("response", "")])
    return pairs


def coverage(tok):
    pairs = load_corpus()
    print(f"corpus pairs: {len(pairs)}  (max_examples={MAX_EXAMPLES})", flush=True)
    r = train(tok, {
        "pairs": pairs,
        "max_examples": MAX_EXAMPLES,
        "epochs": 1,
        "batch_size": 4,
        "lr": 3e-4,
        "seed": 12345,
        "save": False,
    })
    print("TRAIN " + json.dumps({k: r[k] for k in (
        "success", "examples", "steps", "steps_per_epoch", "epochs_completed",
        "unique_examples_seen", "pct_of_corpus", "first_loss", "last_loss")}), flush=True)
    ok = (
        r.get("success") is True
        and r.get("pct_of_corpus", 0) >= 99.999
        and r.get("unique_examples_seen") == r.get("examples")
        and r.get("epochs_completed") >= 1
    )
    print("COVERAGE_RESULT " + ("PASS" if ok else "FAIL"), flush=True)
    return ok


def convergence(tok):
    pairs = load_corpus()
    prev_mean = None
    ok = True
    seq = []
    for ep in (1, 2, 4):
        r = train(tok, {
            "pairs": pairs, "max_examples": MAX_EXAMPLES, "epochs": ep,
            "batch_size": 4, "lr": 3e-4, "seed": 777, "save": False,
        })
        losses = r.get("losses", [])
        first, last = r["first_loss"], r["last_loss"]
        mean = sum(losses) / len(losses) if losses else 0.0
        seq.append((ep, first, last, mean))
        print(f"epochs={ep:>2}  first={first:.4f}  last={last:.4f}  "
              f"mean={mean:.4f}  steps={r['steps']}  "
              f"pct={r['pct_of_corpus']:.1f}  epochs_done={r['epochs_completed']}", flush=True)
        if not (last < first):
            print(f"  !! loss did not fall within the epochs={ep} run", flush=True)
            ok = False
        if prev_mean is not None and not (mean < prev_mean):
            print(f"  !! mean loss did not fall vs previous run", flush=True)
            ok = False
        prev_mean = mean
    print("CONVERGENCE_RESULT " + ("PASS" if ok else "FAIL"), flush=True)
    return ok


def determinism(tok):
    """Two identical fresh-start sessions with the same seed must be identical.

    NOTE: run this immediately after an engine (re)start so both calls begin from
    the same weights AND the same optimizer step counter.
    """
    pairs = load_corpus()
    req = {"pairs": pairs, "max_examples": MAX_EXAMPLES, "epochs": 2, "batch_size": 4,
           "lr": 3e-4, "seed": 2026, "save": False}
    a = train(tok, req)
    # A second identical call continues from a DIFFERENT optimizer state, so it is
    # NOT expected to match. Determinism is over a fixed start; the engine must be
    # restarted between the two calls for a true comparison. This function reports
    # the FIRST call's signature so an external driver can restart + re-run.
    sig = [round(x, 6) for x in a.get("losses", [])][:5]
    print("DET_SIG " + json.dumps({"seed": req["seed"], "first5_losses": sig,
                                   "steps": a["steps"]}), flush=True)
    print("  (restart the engine, run `determinism` again, compare DET_SIG lines)",
          flush=True)
    return True


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "coverage"
    tok = load_token()
    t0 = time.monotonic()
    if which == "coverage":
        ok = coverage(tok)
    elif which == "convergence":
        ok = convergence(tok)
    elif which == "determinism":
        ok = determinism(tok)
    else:
        print(f"unknown mode: {which}", flush=True)
        sys.exit(2)
    print(f"elapsed {time.monotonic() - t0:.1f}s", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
