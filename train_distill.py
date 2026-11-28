#!/usr/bin/env python3
"""Micro-train the local Rust Transformer on the distilled corpus, and MEASURE it.

WHAT THIS DOES
--------------
Reads ``data/distill_corpus.jsonl`` (produced by ``distill.py``), splits it into a
train slice and a HELD-OUT slice, then drives the engine's real training/eval
routes:

  1. ``/brain/eval``  on the held-out slice               → baseline held-out loss
  2. ``/brain/train`` on the train slice (save:true)      → gradient descent
  3. ``/brain/eval``  on the SAME held-out slice          → post-train held-out loss

The verdict is deliberately strict: the run "learned" only if the training loss
fell AND the held-out loss improved on a reference. A model can drive training
loss down while memorising (train/eval gap), so held-out is what counts.

THE REFERENCE
-------------
The serving Transformer's softmax spans its full embedding table (measured
``vocab=16000``), so an untrained model is ~uniform over that many classes: its
held-out loss sits at ``ln(16000) ≈ 9.68`` (perplexity ≈ 16000). That is the
reference a trained model must beat. Held-out loss meaningfully below it means
the model learned the teacher's byte statistics; at or above it means the run
learned nothing measurable. (Override the reference with ``--vocab-size``.)

NOTE ON THROUGHPUT
------------------
Training is CPU-bound and holds the serving weights lock for its duration, so
chat inference pauses while a step runs. Keep ``--steps`` small.

USAGE
-----
    python train_distill.py                    # 3-holdout, 20 steps, defaults
    python train_distill.py --steps 50 --batch-size 4
    python train_distill.py --no-save          # measure without writing weights
"""

import argparse
import json
import math
import os
import sys
import time
import urllib.error
import urllib.request

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

HERE = os.path.dirname(os.path.abspath(__file__))
BASE_URL = os.environ.get("ATLAS_BASE_URL", "http://localhost:8080")
DEFAULT_CORPUS = os.path.join(HERE, "data", "distill_corpus.jsonl")
# The serving model's softmax spans ALL embedding rows, not just the 256 byte ids,
# so an untrained model is ~uniform over the full vocab. Measured live:
# vocab=16000 -> untrained perplexity ~15897 (~= 16000). This is the reference a
# trained model must beat; override with --vocab-size if the architecture changes.
MODEL_VOCAB_SIZE = 16000


def load_env():
    cfg = {}
    try:
        with open(os.path.join(HERE, ".env"), "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, value = line.split("=", 1)
                cfg[key.strip()] = value.strip().strip('"').strip("'")
    except OSError:
        pass
    for key in list(cfg):
        if os.environ.get(key):
            cfg[key] = os.environ[key]
    return cfg


def post(path, payload, token, timeout):
    headers = {"Content-Type": "application/json"}
    if token:
        headers["x-atlas-token"] = token
    req = urllib.request.Request(
        f"{BASE_URL}{path}",
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", "replace")
        try:
            body = json.loads(raw)
        except json.JSONDecodeError:
            body = {"error": raw.strip() or exc.reason}
        raise RuntimeError(
            f"{path} refused (HTTP {exc.code}): "
            f"{body.get('error') or body.get('message') or raw.strip()[:200]}"
        ) from None
    except urllib.error.URLError as exc:
        raise RuntimeError(f"{path} unreachable: {getattr(exc, 'reason', exc)}") from None



def load_pairs(path):
    """Read corpus rows as (prompt, response) pairs, preserving file order."""
    pairs = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            prompt = (row.get("prompt") or "").strip()
            response = (row.get("response") or "").strip()
            if prompt and response:
                pairs.append([prompt, response])
    return pairs


def split_holdout(pairs, holdout):
    """Deterministically hold out every Nth pair so train and eval never overlap."""
    if holdout <= 0:
        return pairs, []
    step = max(2, len(pairs) // holdout)
    eval_pairs, train_pairs = [], []
    for i, pair in enumerate(pairs):
        (eval_pairs if i % step == 0 else train_pairs).append(pair)
    return train_pairs, eval_pairs


def main():
    ap = argparse.ArgumentParser(description="Micro-train + measure the local "
                                             "Transformer on the distilled corpus.")
    ap.add_argument("--corpus", default=DEFAULT_CORPUS)
    ap.add_argument("--holdout", type=int, default=3,
                    help="approx number of held-out pairs (default 3)")
    ap.add_argument("--steps", type=int, default=20,
                    help="gradient steps (default 20; keep small on CPU)")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--eval-limit", type=int, default=64,
                    help="max held-out examples scored per eval (default 64)")
    ap.add_argument("--vocab-size", type=int, default=MODEL_VOCAB_SIZE,
                    help="model output vocab for the uniform baseline "
                         "(default 16000)")
    ap.add_argument("--no-save", action="store_true",
                    help="do NOT write brain_weights.bin")
    args = ap.parse_args()
    uniform_loss = math.log(max(2, args.vocab_size))

    cfg = load_env()
    token = (cfg.get("ATLAS_API_TOKEN") or "").strip()
    if not token:
        print("[config] ATLAS_API_TOKEN is unset — /brain/train and /brain/eval "
              "will answer 401. Set it in .env.", flush=True)
        return 2

    if not os.path.exists(args.corpus):
        print(f"[error] corpus not found: {args.corpus} (run distill.py first)",
              flush=True)
        return 2

    pairs = load_pairs(args.corpus)
    if len(pairs) < 4:
        print(f"[error] need >= 4 pairs to split train/held-out, got {len(pairs)}",
              flush=True)
        return 2
    train_pairs, eval_pairs = split_holdout(pairs, args.holdout)
    print(f"[data] corpus={os.path.basename(args.corpus)} pairs={len(pairs)} "
          f"train={len(train_pairs)} heldout={len(eval_pairs)}", flush=True)

    # ── 1. baseline held-out eval ────────────────────────────────────────────
    print("\n[eval] baseline on held-out slice ...", flush=True)
    t0 = time.monotonic()
    base = post("/brain/eval",
                {"pairs": eval_pairs, "limit": args.eval_limit},
                token, timeout=300)
    if not base.get("success"):
        print(f"[error] baseline eval failed: {base.get('error')}", flush=True)
        return 1
    base_loss = float(base.get("mean_loss", 0.0))
    base_ppl = float(base.get("perplexity", 0.0))
    print(f"[eval] baseline: mean_loss={base_loss:.4f} perplexity={base_ppl:.2f} "
          f"scored={base['scored']} ({time.monotonic() - t0:.1f}s)", flush=True)

    # ── 2. train ─────────────────────────────────────────────────────────────
    print(f"\n[train] steps={args.steps} batch={args.batch_size} lr={args.lr} "
          f"save={not args.no_save} ...", flush=True)
    t0 = time.monotonic()
    train = post("/brain/train",
                 {"pairs": train_pairs, "steps": args.steps,
                  "batch_size": args.batch_size, "lr": args.lr,
                  "save": not args.no_save},
                 token, timeout=1800)
    if not train.get("success"):
        print(f"[error] train failed: {train.get('error')}", flush=True)
        return 1
    dt = time.monotonic() - t0
    first = float(train.get("first_loss", 0.0))
    last = float(train.get("last_loss", 0.0))
    print(f"[train] examples={train['examples']} "
          f"optimizer_steps={train['optimizer_steps']}", flush=True)
    print(f"[train] train_loss {first:.4f} -> {last:.4f} "
          f"(delta {train['loss_delta']:+.4f}) saved={train['saved']} "
          f"({dt:.1f}s)", flush=True)

    # ── 3. post-train held-out eval on the SAME slice ────────────────────────
    print("\n[eval] post-train on the same held-out slice ...", flush=True)
    t0 = time.monotonic()
    post_eval = post("/brain/eval",
                     {"pairs": eval_pairs, "limit": args.eval_limit},
                     token, timeout=300)
    if not post_eval.get("success"):
        print(f"[error] post-train eval failed: {post_eval.get('error')}",
              flush=True)
        return 1
    post_loss = float(post_eval.get("mean_loss", 0.0))
    post_ppl = float(post_eval.get("perplexity", 0.0))
    print(f"[eval] post-train: mean_loss={post_loss:.4f} "
          f"perplexity={post_ppl:.2f} ({time.monotonic() - t0:.1f}s)", flush=True)

    # ── verdict ──────────────────────────────────────────────────────────────
    train_improved = last < first
    held_improved = post_loss < base_loss
    beats_uniform = post_loss < uniform_loss
    print("\n" + "=" * 74)
    print(f"[verdict] train loss fell:      {train_improved} "
          f"({first:.4f} -> {last:.4f})")
    print(f"[verdict] held-out improved:    {held_improved} "
          f"({base_loss:.4f} -> {post_loss:.4f})")
    print(f"[verdict] beats uniform prior:  {beats_uniform} "
          f"(held-out {post_loss:.4f} vs ln({args.vocab_size})={uniform_loss:.4f})")
    ok = train_improved and held_improved and beats_uniform
    print(f"[verdict] {'LEARNED' if ok else 'INCONCLUSIVE'} "
          f"— all three conditions must hold to claim learning")
    print("=" * 74)
    return 0 if ok else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except RuntimeError as exc:
        print(f"[engine] {exc}", flush=True)
        sys.exit(1)
    except KeyboardInterrupt:
        print("\n[cancelled]", flush=True)
        sys.exit(130)
