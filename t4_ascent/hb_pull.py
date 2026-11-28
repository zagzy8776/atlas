"""hb_pull.py — read the live curve out of the heartbeat dataset.

The heartbeat publishes from inside a running kernel; this is the telescope. It
downloads the cumulative metrics dataset and reports the three things an operator
needs to decide whether to let a chunk keep burning quota:

  * where the run actually is   (step range, wall minutes, ms/step)
  * whether it is still learning (train loss first vs last, held-out best vs last)
  * whether the pulse itself is healthy (pulse rc codes, credentials source)

The final line is machine-readable so the siege driver can consume it without
scraping prose.

USAGE
    python hb_pull.py [--dataset owner/slug] [--dest DIR] [--json]
                      [--horizon STEP] [--quiet]
"""
import json
import os
import statistics
import subprocess
import sys

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOLS = os.path.join(BASE, "t4_ascent")
DEFAULT_DATASET = "amadiisdore/atlas-t4-heartbeat"

# A Windows console is cp1252 and dies on characters this file legitimately prints
# (≈, →, ·). Caught by the fixture run, which is why the fixture run exists.
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


def kaggle_env():
    tok = open(os.path.expanduser(r"~\.kaggle\access_token"), encoding="utf-8").read().strip()
    env = dict(os.environ)
    env["KAGGLE_API_TOKEN"] = tok
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    return env


def opt(name, default=None):
    a = sys.argv[1:]
    return a[a.index(name) + 1] if name in a else default


def pull(dataset, dest):
    os.makedirs(dest, exist_ok=True)
    r = subprocess.run(["kaggle", "datasets", "download", "-d", dataset, "-p", dest,
                        "--unzip", "-o", "-q"], capture_output=True, text=True,
                       env=kaggle_env(), timeout=900)
    return r.returncode, ((r.stdout or "") + (r.stderr or "")).strip()[-400:]


def read_jsonl(path):
    recs = []
    if not os.path.exists(path):
        return recs
    with open(path, encoding="utf-8", errors="replace") as fh:
        for ln in fh:
            ln = ln.strip()
            if not ln:
                continue
            try:
                recs.append(json.loads(ln))
            except Exception:
                pass
    return recs


def summarize(recs):
    tr = [r for r in recs if r.get("k") == "train"]
    va = [r for r in recs if r.get("k") == "val"]
    out = {"train_points": len(tr), "val_points": len(va)}
    if tr:
        out["step_first"] = tr[0].get("step")
        out["step_last"] = tr[-1].get("step")
        out["loss_first"] = tr[0].get("loss")
        out["loss_last"] = tr[-1].get("loss")
        out["epoch_last"] = tr[-1].get("epoch")
        out["elapsed_min"] = tr[-1].get("elapsed_min")
        ms = [r["ms"] for r in tr if isinstance(r.get("ms"), int) and r["ms"] > 0]
        if ms:
            out["ms_median"] = int(statistics.median(ms))
    if va:
        finite = [r for r in va if isinstance(r.get("loss"), (int, float))]
        if finite:
            out["val_best"] = min(r["loss"] for r in finite)
            out["val_last"] = finite[-1]["loss"]
            out["val_best_step"] = min(finite, key=lambda r: r["loss"])["step"]
    return out


def main():
    dataset = opt("--dataset", DEFAULT_DATASET)
    replay = opt("--replay")
    dest = replay or opt("--dest", os.path.join(TOOLS, "hb_live"))
    quiet = "--quiet" in sys.argv
    if replay:
        print(f"HB_REPLAY {dest} (no download)")
        rc, msg = 0, "replay"
    else:
        rc, msg = pull(dataset, dest)
    if rc != 0:
        print(f"HB_PULL_FAIL rc={rc} {msg}")
        return 1

    recs = read_jsonl(os.path.join(dest, "atlas_metrics.jsonl"))
    s = summarize(recs)
    s["dataset"] = dataset
    s["dest"] = dest

    if not quiet:
        print("=" * 78)
        print(f"HEARTBEAT {dataset}")
        print("=" * 78)
        if not recs:
            print("  (no metrics yet — the run may still be building or installing)")
        else:
            print(f"  train points {s['train_points']:>4}   val points {s['val_points']:>3}")
            if "step_first" in s:
                print(f"  steps        {s['step_first']:,} -> {s['step_last']:,}"
                      f"   (epoch {s.get('epoch_last')}, {s.get('elapsed_min')} min)")
                print(f"  train loss   {s.get('loss_first')} -> {s.get('loss_last')}")
            if "ms_median" in s:
                print(f"  ms/step      {s['ms_median']} median")
            if "val_last" in s:
                print(f"  held-out     best {s['val_best']:.6f} @ step "
                      f"{s['val_best_step']:,}   last {s['val_last']:.6f}")

        horizon = opt("--horizon")
        if horizon and "step_last" in s and s.get("ms_median"):
            left = int(horizon) - s["step_last"]
            hrs = left * s["ms_median"] / 1000.0 / 3600.0
            s["steps_left"] = left
            s["hours_left"] = round(hrs, 2)
            print(f"  to horizon   {left:,} steps left ≈ {hrs:.2f} GPU-h "
                  f"(~{hrs / 24:.1f} days at 24 h/day)")

        st = os.path.join(dest, "atlas_hb_status.txt")
        if os.path.exists(st):
            lines = open(st, encoding="utf-8", errors="replace").read().splitlines()
            pulses = [x for x in lines if x.startswith("pulse ")]
            bad = [x for x in pulses if " rc=0 " not in x]
            print(f"  pulse health {len(pulses)} published, {len(bad)} failed")
            print(f"  last pulse   {pulses[-1][:150] if pulses else '(none yet)'}")

        pr = os.path.join(dest, "probe_report.json")
        if os.path.exists(pr):
            rep = json.load(open(pr, encoding="utf-8"))
            stale = (s.get("train_points") or 0) > 0
            print("  PROBE REPORT"
                  + ("  (STALE — left by the last credential probe, NOT this run)"
                     if stale else "") + ":")
            for k, v in rep.items():
                print(f"    {k}: {v}")

    print("HB_SUMMARY " + json.dumps(s, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
