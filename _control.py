#!/usr/bin/env python3
"""Decisive controls: is the 6.87 held-out loss language, or a byte prior?

Runs, against the CURRENT (post-train) weights, in one serialized pass:
  1. held-out English pairs
  2. TRAIN pairs (same corpus) -- if ~= held-out, no memorisation
  3. random ASCII gibberish (valid bytes, no language)
  4. random UNIFORM bytes 0..255 (including non-printable)

Interpretation:
  * If gibberish loss ~= English loss, the model only learned "valid bytes
    exist" (a byte prior / the 256-row sharpening the decode_mask doc warns of).
  * If English << gibberish, the model learned real byte *structure*.
"""
import json
import os
import random
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))


def load_token():
    with open(os.path.join(HERE, ".env"), encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("ATLAS_API_TOKEN="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    return ""


def ev(token, pairs, limit, tag):
    body = json.dumps({"pairs": pairs, "limit": limit}).encode("utf-8")
    req = urllib.request.Request(
        "http://localhost:8080/brain/eval", data=body,
        headers={"Content-Type": "application/json", "x-atlas-token": token})
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=3600) as resp:
        r = json.loads(resp.read().decode("utf-8"))
    print(f"{tag:>12}  scored={r['scored']:>4}  mean_loss={r['mean_loss']:.4f}  "
          f"ppl={r['perplexity']:.2f}  ({time.monotonic() - t0:.1f}s)", flush=True)
    return r["mean_loss"]


def main():
    tok = load_token()
    with open(os.path.join(HERE, "data", "_heldout.json"), encoding="utf-8") as fh:
        held = json.load(fh)
    with open(os.path.join(HERE, "data", "distill_corpus.jsonl"), encoding="utf-8") as fh:
        train = []
        for i, line in enumerate(fh):
            if line.strip() and i % 18 != 0:  # the non-multiples-of-18 are train
                row = json.loads(line)
                train.append([row["prompt"], row["response"]])
        train = train[:4]

    rnd = random.Random(1234)
    ascii_gib = [["".join(rnd.choice("abcdefghijklmnopqrstuvwxyz ")
                         for _ in range(len(p[0]) + len(p[1]))), ""] for p in held]
    byte_gib = [["".join(chr(rnd.randrange(32, 127)) for _ in range(400)), ""]
                for _ in held]

    print("=== controls on CURRENT weights (limit=8) ===", flush=True)
    ev(tok, held, 8, "heldout-EN")
    ev(tok, train, 8, "train-EN")
    ev(tok, ascii_gib, 8, "ascii-gib")
    ev(tok, byte_gib, 8, "byte-gib")


if __name__ == "__main__":
    main()
