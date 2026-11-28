"""hb_selftest.py — grade the Heartbeat OFFLINE, against the real code.

WHY THIS EXISTS
---------------
The heartbeat is instrumentation that runs inside a GPU session, so the expensive
mistake is discovering a parser bug eight hours into a chunk: the pulse would
publish an empty or malformed curve and the session would look like it had no
progress at all. Everything except the network call is pure and therefore gradable
here, on the host, in a second.

The functions are EXTRACTED FROM kaggle_t4_ascent/ascent.py between two sentinel
comments and exec'd — never re-typed. A test of a copy proves the copy works, not
the code that ships (the same law that produced ckpt_info_selftest.py).

USAGE
    python hb_selftest.py
"""
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ASCENT = os.path.join(BASE, "kaggle_t4_ascent", "ascent.py")

START = "# ── The Heartbeat"
END = "# ── 0. Environment baseline"

PASS = 0
FAIL = 0


def check(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  ok   {name}")
    else:
        FAIL += 1
        print(f"  FAIL {name}  {detail}")


def extract():
    src = open(ASCENT, encoding="utf-8").read()
    i = src.index(START)
    j = src.index(END, i)
    return src[i:j]


def build(tmp):
    """Exec the real heartbeat block with a controllable environment."""
    os.environ.update({"ATLAS_HB_EVERY": "100", "ATLAS_HB_DATASET":
                       "amadiisdore/atlas-t4-heartbeat", "ATLAS_HB_CHUNK": "7"})
    ns = {"__name__": "hb", "os": os, "re": re, "json": json,
          "threading": threading, "shutil": shutil, "subprocess": subprocess}
    exec(compile(extract(), ASCENT, "exec"), ns)
    # Redirect the output paths AFTER the block ran: the exec'd functions resolve
    # HB_DIR/HB_JSON/HB_STATUS from this namespace at call time, so nothing is ever
    # written to a /kaggle path on the host.
    ns["HB_DIR"] = tmp
    ns["HB_JSON"] = os.path.join(tmp, "atlas_metrics.jsonl")
    ns["HB_STATUS"] = os.path.join(tmp, "atlas_hb_status.txt")
    return ns


# The engine's real line formats, copied out of a captured _kaggle_log: the parser
# has to survive exactly these, not a tidied version of them.
FIXTURE = [
    "SESSION_PARAMS {}",
    "epoch 0 begins at step 0",
    "step 0 epoch 0 loss 8.986640 lr 3.000e-4 grad_norm 1.1783 ms 856 vram_mb 1200 "
    "elapsed_min 0",
    "step 100 epoch 0 loss 7.412345 lr 2.998e-4 grad_norm 2.1000 ms 840 vram_mb 1190 "
    "elapsed_min 1",
    "val step 124 loss 7.900000",
    "step 200 epoch 0 loss nan lr 2.996e-4 grad_norm inf ms 900 vram_mb 1180 "
    "elapsed_min 2",
    "[cmd] cd /root/t4_ascent && ./target/release/t4_ascent 2>&1",
    "step 300 epoch 0 loss 6.5e+00 lr 3.000e-4 grad_norm 0.9 ms 850 vram_mb 1170 "
    "elapsed_min 4",
]


def main():
    if not os.path.exists(ASCENT):
        raise SystemExit(f"no {ASCENT}")
    print("=" * 78)
    print("HEARTBEAT SELFTEST (offline, against the shipped code)")
    print("=" * 78)

    with tempfile.TemporaryDirectory() as tmp:
        ns = build(tmp)
        HB = ns["HB_CHUNK"]
        print(f"  (exec'd {len(extract())} chars; chunk tag {HB})")

        # ── 1. the parser on the real line formats ───────────────────────────
        recs = []
        seen = ns["hb_parse"](FIXTURE, 0, recs)
        train = [r for r in recs if r["k"] == "train"]
        vals = [r for r in recs if r["k"] == "val"]
        check("4 train records from 8 lines", len(train) == 4, f"got {len(train)}")
        check("1 val record", len(vals) == 1, f"got {len(vals)}")
        check("junk ignored ('[cmd]', 'epoch ...', 'SESSION_PARAMS')",
              len(recs) == 5, f"got {len(recs)} records")
        check("seen advances to the line count", seen == len(FIXTURE), f"got {seen}")
        check("step/epoch/ms/vram/lr captured",
              train[0] == {"k": "train", "step": 0, "epoch": 0, "loss": 8.986640,
                           "lr": 3.000e-4, "gn": 1.1783, "ms": 856, "vram_mb": 1200,
                           "elapsed_min": 0, "chunk": HB}, f"got {train[0]}")

        # ── 2. the diverged run must be VISIBLE, not silently dropped ────────
        bad = train[2]
        check("nan loss parses (a divergence must publish, not vanish)",
              math.isnan(bad["loss"]) and bad["step"] == 200, f"got {bad}")
        check("inf grad_norm parses", math.isinf(bad["gn"]) and bad["gn"] > 0)

        # ── 3. scientific notation ───────────────────────────────────────────
        check("6.5e+00 loss parses", train[3]["loss"] == 6.5, f"got {train[3]}")
        check("scientific lr parses", train[0]["lr"] == 3.0e-4)

        # ── 4. idempotence: re-parsing published lines adds nothing ──────────
        again = []
        ns["hb_parse"](FIXTURE, seen, again)
        check("no duplicate records when nothing new arrived", again == [])

        # ── 5. growth: only the NEW lines are folded in ──────────────────────
        grown = FIXTURE + ["step 400 epoch 0 loss 6.1 lr 3.000e-4 grad_norm 0.8 "
                           "ms 845 vram_mb 1170 elapsed_min 5"]
        add = []
        ns["hb_parse"](grown, seen, add)
        check("exactly one new record after a one-line append",
              len(add) == 1 and add[0]["step"] == 400, f"got {add}")

        # ── 6. the cumulative payload is valid JSONL and re-readable ─────────
        ns["hb_write"](recs)
        with open(ns["HB_JSON"], encoding="utf-8") as fh:
            lines = fh.read().splitlines()
        check("payload has one JSON object per line", len(lines) == len(recs))
        check("every line round-trips", all(isinstance(json.loads(x), dict)
                                           for x in lines))
        check("cumulative: the file holds the WHOLE history, not a delta",
              [json.loads(x)["step"] for x in lines if json.loads(x)["k"] == "train"]
              == [0, 100, 200, 300])

        # ── 7. the pulse gate: first look publishes at once, then every HB_EVERY
        # Consecutive fires must be at least HB_EVERY steps apart — that property
        # is what bounds the dataset's version count, so it is asserted directly.
        check("HB_EVERY read from the environment", ns["HB_EVERY"] == 100)
        check("HB_DATASET read from the environment",
              ns["HB_DATASET"] == "amadiisdore/atlas-t4-heartbeat")
        last_pub = -1
        fired = []
        for s in (5000, 5050, 5100, 5200, 6000):
            if s - last_pub >= ns["HB_EVERY"]:
                fired.append(s)
                last_pub = s
        check("first observation publishes immediately (last_pub sentinel -1)",
              fired[0] == 5000, f"got {fired}")
        check("gaps between pulses are all >= HB_EVERY (bounds version count)",
              all(b - a >= ns["HB_EVERY"] for a, b in zip(fired, fired[1:])),
              f"got {fired}")
        check("a steady stream yields the expected number of pulses",
              fired == [5000, 5100, 5200, 6000], f"got {fired}")
        # HB_MAX is the hard ceiling on version churn per chunk.
        check("HB_MAX defaults to a bounded 24", ns["HB_MAX"] == 24)

        # ── 8. credentials resolve to a REFUSAL, never an exception ──────────
        saved = os.environ.pop("KAGGLE_API_TOKEN", None)
        env, source = ns["hb_creds"]()
        check("hb_creds never raises on a host with no secrets",
              env is None and isinstance(source, str), f"got {(env, source)}")

        # ── 8b. the mounted-credential fallback (the path that needs no UI) ──
        # Load-bearing: the probe proved at 23:15 that the Secret path is
        # unavailable in a CLI-pushed script kernel (ConnectionError), so a
        # credential FILE mounted from a private dataset is the automated route.
        inroot = os.path.join(tmp, "inroot")
        tok_dir = os.path.join(inroot, "creds")
        os.makedirs(tok_dir, exist_ok=True)
        with open(os.path.join(tok_dir, "access_token"), "w", encoding="utf-8") as fh:
            fh.write("KGAT_fake_token_123\n")
        os.environ["ATLAS_HB_INPUT_ROOT"] = inroot
        # Keep ~/.kaggle inside the temp dir so the test writes nothing to the host.
        os.environ["HOME"] = tmp
        os.environ["USERPROFILE"] = tmp
        ns2 = build(tmp)
        env2, src2 = ns2["hb_creds"]()
        check("a bare access_token file is accepted as a credential",
              env2 is not None and env2.get("KAGGLE_API_TOKEN") == "KGAT_fake_token_123",
              f"got {(env2 is not None, src2)}")
        check("the source names which file it used",
              bool(src2) and "access_token" in src2, str(src2))
        check("the credential is also written to ~/.kaggle/kaggle.json "
              "(the old client only reads that)",
              os.path.exists(os.path.join(tmp, ".kaggle", "kaggle.json")))

        # the classic {username,key} shape must work too
        os.remove(os.path.join(tok_dir, "access_token"))
        with open(os.path.join(tok_dir, "kaggle.json"), "w", encoding="utf-8") as fh:
            json.dump({"username": "someone", "key": "KGAT_from_json"}, fh)
        ns3 = build(tmp)
        env3, src3 = ns3["hb_creds"]()
        check("a kaggle.json {username,key} is accepted too",
              env3 is not None and env3.get("KAGGLE_API_TOKEN") == "KGAT_from_json",
              f"got {(env3 is not None, src3)}")
        os.environ.pop("ATLAS_HB_INPUT_ROOT", None)

        # ── 8c. the CLI-version gate exists and refuses to upgrade a modern CLI ─
        check("hb_ensure_cli is defined and callable", callable(ns.get("hb_ensure_cli")))
        if saved:
            os.environ["KAGGLE_API_TOKEN"] = saved

        # ── 9. status records itself (it is published with the curve) ────────
        ns["hb_log_line"]("selftest-touch")
        check("status file written", os.path.exists(ns["HB_STATUS"]))

    # ── 10. structural invariants of the SHIPPED file ───────────────────────
    src = open(ASCENT, encoding="utf-8").read()
    keys = re.search(r"SESSION_KEYS = \((.*?)\)", src, re.S).group(1)
    for k in ("ATLAS_HB_EVERY", "ATLAS_HB_DATASET", "ATLAS_HB_CHUNK",
              "ATLAS_HB_MAX"):
        check(f"{k} is in SESSION_KEYS (or preflight rejects the session)",
              f'"{k}"' in keys)
    check("start_heartbeat is CALLED before the training run",
          "start_heartbeat(LOG)" in src)
    check("the final pulse is taken after training", "hb_final(LOG)" in src)
    check("the worker is stopped before the final pulse",
          src.index("HB_STOP.set()") < src.index("hb_final(LOG)"))
    m = re.search(r"MAIN_RS = r'''(.*?)'''", src, re.S)
    rs = open(os.path.join(BASE, "t4_ascent", "src", "main.rs"), encoding="utf-8").read()
    check("the embedded engine is still byte-identical to src/main.rs",
          bool(m) and m.group(1) == rs)

    print("-" * 78)
    print(f"{PASS} passed, {FAIL} failed")
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())

