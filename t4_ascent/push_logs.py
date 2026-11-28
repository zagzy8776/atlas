"""Push the t4_ascent kernel and poll its logs.

Fixes over the previous version: Kaggle CLI 2.2.4 has no `kernels pull -l` verb —
logs come from `kaggle kernels logs <owner>/<name>` and progress from
`kaggle kernels status <owner>/<name>`. The log payload is a JSON ARRAY whose
entries are separated by "\\n," so it must be normalised before json.loads;
the old per-line parse silently yielded 0 chars and the poll loop was blind.

Usage:  python push_logs.py          # push + poll
        python push_logs.py logs     # poll the current run only
"""
import json
import os
import subprocess
import sys
import time

base = r"e:\realssabot-main (1)\realssabot-main"
# Usage: python push_logs.py [--dir <kernel dir>] [logs]
# The kernel DIRECTORY selects the slug that is pushed and polled, so this one
# verified poller serves every phase (smoke, resume gate, generalization) and each
# phase keeps its own status ledger and captured log.
_argv = list(sys.argv[1:])
kdir_name = "kaggle_t4_ascent"
if "--dir" in _argv:
    _i = _argv.index("--dir")
    kdir_name = _argv[_i + 1]
    del _argv[_i:_i + 2]
kdir = base + "\\" + kdir_name
meta = json.load(open(kdir + r"\kernel-metadata.json", encoding="utf-8"))
slug = meta["id"]
tag = kdir_name.replace("kaggle_t4_", "")
print("kernel:", slug, "dir:", kdir_name, flush=True)

tok = open(os.path.expanduser(r"~\.kaggle\access_token"), encoding="utf-8").read().strip()
env = dict(os.environ)
env["KAGGLE_API_TOKEN"] = tok
env["PYTHONIOENCODING"] = "utf-8"
env["PYTHONUTF8"] = "1"

status_path = base + "\\t4_ascent\\push_status_" + tag + ".txt"


def say(msg):
    print(msg, flush=True)
    with open(status_path, "a", encoding="utf-8") as fh:
        fh.write(msg + "\n")


def decode(raw):
    norm = raw.replace("\n,", ",")
    try:
        arr = json.loads(norm)
    except Exception:
        arr = []
    if isinstance(arr, dict):
        arr = [arr]
    return "".join(o.get("data", "") for o in arr if isinstance(o, dict))


def fetch_logs():
    # encoding/errors are explicit: on Windows `text=True` alone decodes with cp1252,
    # and a single non-ASCII byte in the payload raises UnicodeDecodeError INSIDE the
    # reader thread — which killed a log fetch during the probe run. A poll loop that
    # can die on a stray byte is a poll loop that can lose a campaign's evidence.
    r = subprocess.run(["kaggle", "kernels", "logs", slug], capture_output=True,
                       text=True, encoding="utf-8", errors="replace", env=env)
    return decode(r.stdout + r.stderr)


def fetch_status():
    r = subprocess.run(["kaggle", "kernels", "status", slug], capture_output=True,
                       text=True, encoding="utf-8", errors="replace", env=env)
    return (r.stdout + r.stderr).strip()


# Endurance polling: mid-run markers (GRADCHECK_OK, XRAY_VERDICT, gpu_loss_step0) appear
# long before a 1-2 hour run finishes, so the loop keys on TRUE completion — either a
# final marker or the kernel status going COMPLETE/ERROR — with a multi-hour window.
END_MARKERS = ("T4_TRAIN_OK", "T4_ASCENT_OK", "T4_ASCENT_FAILED", "ASCENT_OK",
               "ASCENT_FAILED", "LOSS_PARITY_FAIL", "RESUME_PARITY_FAIL",
               "CKPT_FILE_MISSING")
STATUS_DONE = ("COMPLETE", "ERROR", "CANCELLED", "CANCELED")
POLL_EVERY = 45
POLL_MAX = 12 * 60 * 60 // POLL_EVERY  # 12 h ceiling

open(status_path, "w", encoding="utf-8").close()
if _argv and _argv[0] == "logs":
    say("POLL_ONLY")
else:
    r = subprocess.run(["kaggle", "kernels", "push", "-p", kdir], capture_output=True, text=True, env=env)
    say(f"PUSH: {r.returncode}")
    say((r.stdout or "").strip()[-600:])
    if r.stderr.strip():
        say("PUSH_ERR: " + r.stderr.strip()[-600:])
    time.sleep(10)

log = ""
for attempt in range(POLL_MAX):
    time.sleep(POLL_EVERY)
    log = fetch_logs()
    st = fetch_status()
    done = any(m in log for m in END_MARKERS) or any(s in st for s in STATUS_DONE)
    tail = ""
    for probe in ("step ", "val step ", "CKPT_WRITTEN", "TIME_BUDGET", "epoch "):
        k = log.rfind(probe)
        if k >= 0:
            tail = log[k:k + 120].splitlines()[0]
            break
    say(f"[poll {attempt}] chars={len(log)} done={done} status={st[-40:]!r} | {tail}")
    if done:
        break

open(base + "\\t4_ascent\\_kaggle_log_" + tag + ".txt", "w", encoding="utf-8").write(log)

print("=" * 72)
for marker in ("XRAY_VERDICT", "cpu_loss", "gpu_loss", "abs_diff_vs_cpu",
               "TARGET_STREAM", "final_norm (", "logits (output_proj)", "T4_ASCENT"):
    i = log.find(marker)
    if i >= 0:
        print(f"--- {marker} @ {i} ---")
        print(log[max(0, i - 400): i + 1200])
print("=" * 72)
print("tail:")
print(log[-1500:])
