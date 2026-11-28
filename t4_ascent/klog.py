"""klog.py — fetch ONE kernel's log, decode it, write it, print the tail.

WHY THIS EXISTS SEPARATELY FROM push_logs.py
--------------------------------------------
push_logs.py pushes and polls a run to completion, which is right for a training
session and wrong for reading the log of a kernel that has ALREADY finished (an
ERRORED probe, a completed chunk). A single `kaggle kernels logs` call answers that
in seconds, with no 45-second poll cycle and no risk of a stale slug.

The decode is the load-bearing part: Kaggle returns the log as a JSON ARRAY whose
entries are separated by "\\n,", so a naive per-line parse yields 0 characters and
the reader goes blind (the bug push_logs.py was written to fix).

USAGE
    python klog.py amadiisdore/atlas-t4-heartbeat-probe [--out NAME.txt] [--grep PAT]
"""
import os
import re
import subprocess
import sys

TOOLS = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(TOOLS)

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


def decode(raw):
    import json
    try:
        arr = json.loads(raw.replace("\n,", ","))
    except Exception:
        return ""
    if isinstance(arr, dict):
        arr = [arr]
    return "".join(o.get("data", "") for o in arr if isinstance(o, dict))


def main():
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    slug = sys.argv[1]
    a = sys.argv[1:]
    out = a[a.index("--out") + 1] if "--out" in a else \
        slug.split("/")[-1] + "_log.txt"
    grep = a[a.index("--grep") + 1] if "--grep" in a else None
    tok = open(os.path.expanduser(r"~\.kaggle\access_token"),
               encoding="utf-8").read().strip()
    env = dict(os.environ)
    env["KAGGLE_API_TOKEN"] = tok
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"

    r = subprocess.run(["kaggle", "kernels", "logs", slug], capture_output=True,
                       text=True, encoding="utf-8", errors="replace", env=env,
                       timeout=300)
    log = decode((r.stdout or "") + (r.stderr or ""))
    path = out if os.path.isabs(out) else os.path.join(TOOLS, out)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(log)
    print(f"KHLOG {slug} chars={len(log)} -> {os.path.relpath(path, BASE)}")

    if grep:
        pat = re.compile(grep)
        hits = [ln for ln in log.splitlines() if pat.search(ln)]
        print(f"KHLOG {len(hits)} line(s) matching {grep!r}")
        for ln in hits[:40]:
            print("   " + ln[:200])
        return 0 if hits else 2
    print("-" * 72)
    print(log[-3000:] if log else "(empty log)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
