#!/usr/bin/env python3
"""Measure held-out loss on the EXACT slice train_distill.py uses, then exit.

Small operator helper: reads .env, loads data/_heldout.json (written from the
same split as training), and POSTs /brain/eval. Prints one POSTEVAL line.
"""
import json
import os
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))


def load_token():
    with open(os.path.join(HERE, ".env"), encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("ATLAS_API_TOKEN="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    return ""


def main():
    tok = load_token()
    with open(os.path.join(HERE, "data", "_heldout.json"), encoding="utf-8") as fh:
        pairs = json.load(fh)
    body = json.dumps({"pairs": pairs, "limit": 8}).encode("utf-8")
    req = urllib.request.Request(
        "http://localhost:8080/brain/eval",
        data=body,
        headers={"Content-Type": "application/json", "x-atlas-token": tok},
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=1200) as resp:
        result = json.loads(resp.read().decode("utf-8"))
    print(f"POSTEVAL {json.dumps(result)}")
    print(f"elapsed {time.monotonic() - t0:.1f}s")


if __name__ == "__main__":
    main()
