"""_monitor_firstword.py — wait for the FIRST WORD kernel to finish, then pull and
decode its log and extract the verdict. Runs in the background because Kaggle only
serves a kernel's log once it is FINISHED (Law: logs are JSON-lines, FINISHED only),
which can be longer than a single command window.

Writes the decoded verdict to _firstword_verdict.txt.
"""
import json
import os
import subprocess
import sys
import time

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

TOOLS = os.path.dirname(os.path.abspath(__file__))
SLUG = "amadiisdore/atlas-first-word"
OUT = os.path.join(TOOLS, "_firstword_verdict.txt")
RAW = os.path.join(TOOLS, "_firstword_raw.txt")
KEYS = ("SHARD_PATH", "CKPT_PATH", "CKPT_ABSENT_OR_NOT_ATLASCKPT1",
        "SHARD_FINGERPRINT", "EMBED", "BUILD_SECS", "GENERATE_ENV",
        "GENERATE provenance", "GENERATE params", "GENERATE prompt_text",
        "GENERATE prompt_ids", "GENERATE new_ids", "gen_probe_top8",
        "gen_ckpt", "gen_shard", "gen_vocab", "FIRST_WORD:", "VERDICT",
        "FIRSTWORD_BUILD_FAILED", "T4_ASCENT_FAILED", "ASCENT_BUILD_FAILED")

tok = open(os.path.expanduser(r"~\.kaggle\access_token"), encoding="utf-8").read().strip()
ENV = dict(os.environ)
ENV["KAGGLE_API_TOKEN"] = tok
ENV["PYTHONIOENCODING"] = "utf-8"
ENV["PYTHONUTF8"] = "1"

DEADLINE = time.time() + 100 * 60  # CPU build (~5 min) + 96-token CPU generation


def run(args):
    r = subprocess.run(args, capture_output=True, text=True, encoding="utf-8",
                       errors="replace", env=ENV, timeout=900)
    return (r.stdout or "") + (r.stderr or "")


def decode(raw):
    """Kaggle serves the log as a JSON array of {stream_name,time,data} records,
    sometimes line-delimited. Try both; fall back to the raw text."""
    for cand in (raw, raw.replace("\n,", ",")):
        try:
            arr = json.loads(cand)
        except Exception:
            continue
        if isinstance(arr, dict):
            arr = [arr]
        if isinstance(arr, list) and arr and isinstance(arr[0], dict):
            return "".join(o.get("data", "") for o in arr if isinstance(o, dict))
    return raw


last = None
while time.time() < DEADLINE:
    st = run(["kaggle", "kernels", "status", SLUG]).strip()
    terminal = any(s in st for s in ("COMPLETE", "ERROR", "CANCELLED"))
    if terminal:
        raw = run(["kaggle", "kernels", "logs", SLUG])
        with open(RAW, "w", encoding="utf-8") as fh:
            fh.write(raw)
        log = decode(raw)
        lines = []
        for key in KEYS:
            for ln in log.splitlines():
                if ln.startswith(key):
                    lines.append(ln)
        verdict = f"STATUS {st[-60:]}\nchars={len(log)}\n" + "\n".join(lines) + "\n"
        with open(OUT, "w", encoding="utf-8") as fh:
            fh.write(verdict)
        print(verdict, flush=True)
        break
    if st != last:
        print("POLL", st[-60:], flush=True)
        last = st
    time.sleep(45)
else:
    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write("MONITOR_TIMEOUT\n")
    print("MONITOR_TIMEOUT", flush=True)
