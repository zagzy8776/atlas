"""voice_watch.py — arm the CHRONOLOGICAL VOICE TEST so it fires by itself.

The whole point of a longitudinal study is that the observation happens EVERY time. An
operator who must remember to run `voice_run.py` at 03:00 will eventually not, and the
ledger will silently develop a hole exactly where the interesting change was. This
watcher closes that hole: it waits for the source chunk to reach COMPLETE, then runs the
driver, and it refuses to fire twice.

It is deliberately dumb about ONE thing and careful about two:
  * dumb: it does not decide whether a voice is "good" — that is the instrument's job.
  * careful: it never fires before the source is COMPLETE (a RUNNING kernel has no
    published checkpoint), and it RETRIES on the driver's "output still finalising"
    code rather than recording a false failure, because a just-COMPLETED version can
    legitimately not have its manifest ready for a minute or two.

Offline-testable: the decision helpers below are PURE, and `voice_selftest.py` grades
them against the REAL status strings Kaggle returned.

USAGE
    python voice_watch.py [--source SLUG] [--label L] [--deadline-min 600]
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
STATE = os.path.join(TOOLS, "_voice_watch_state.json")
OUT = os.path.join(TOOLS, "_voice_watch_out.txt")
DRIVER = os.path.join(TOOLS, "voice_run.py")

DEFAULT_SOURCE = "amadiisdore/atlas-t4-siege-a"
DEFAULT_LABEL = "phase_d_c1"
POLL_SECS = 60
# Driver exit codes that mean "try again", not "give up":
#   2 = gate blocked (a just-COMPLETED version can still be finalising its manifest)
#   3 = the PUSH failed before creating a version (transient api.kaggle.com fault)
RETRY_CODES = (2, 3)
RETRY_ATTEMPTS = 8
RETRY_SLEEP = 120


def opt(name, default=None):
    a = sys.argv[1:]
    return a[a.index(name) + 1] if name in a else default


def classify(status_text):
    """Map a `kaggle kernels status` line onto a decision.

    Graded against the real strings observed live:
      'KernelWorkerStatus.RUNNING'  -> pending
      'KernelWorkerStatus.COMPLETE' -> complete
      'KernelWorkerStatus.ERROR'    -> terminal_bad
    """
    st = (status_text or "").upper()
    if "COMPLETE" in st:
        return "complete"
    if "ERROR" in st or "CANCELLED" in st:
        return "terminal_bad"
    return "pending"


def should_fire(decision, already_fired):
    """Fire ONLY on a clean COMPLETE, and ONLY once."""
    return decision == "complete" and not already_fired


def load_state():
    if os.path.exists(STATE):
        try:
            with open(STATE, encoding="utf-8") as fh:
                return json.load(fh)
        except Exception:
            return {}
    return {}


def save_state(d):
    with open(STATE, "w", encoding="utf-8") as fh:
        json.dump(d, fh, indent=2)


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    try:
        with open(OUT, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")
    except Exception:
        pass


def kaggle(args, timeout=600):
    tok = open(os.path.expanduser(r"~\.kaggle\access_token"), encoding="utf-8").read().strip()
    env = dict(os.environ)
    env["KAGGLE_API_TOKEN"] = tok
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    r = subprocess.run(["kaggle"] + args, capture_output=True, text=True,
                       encoding="utf-8", errors="replace", env=env, timeout=timeout)
    return (r.stdout or "") + (r.stderr or "")


def main():
    source = opt("--source", DEFAULT_SOURCE)
    label = opt("--label", DEFAULT_LABEL)
    deadline_min = float(opt("--deadline-min", "600"))

    state = load_state()
    key = f"{source}|{label}"
    if state.get(key, {}).get("fired"):
        log(f"ALREADY_FIRED for {key} at {state[key].get('at')} — refusing to double-push")
        return 0

    log(f"ARMED source={source} label={label} deadline={deadline_min:.0f} min")
    deadline = time.time() + deadline_min * 60
    last = None
    while time.time() < deadline:
        st = kaggle(["kernels", "status", source]).strip()
        decision = classify(st)
        if st != last:
            log(f"status {st[-70:]} -> {decision}")
            last = st
        if should_fire(decision, False):
            break
        if decision == "terminal_bad":
            log(f"ABORT source reached a terminal FAILURE state: {st[-70:]}")
            save_state({**state, key: {"fired": False, "reason": "source failed",
                                      "at": time.strftime("%Y-%m-%d %H:%M:%S")}})
            return 1
        time.sleep(POLL_SECS)
    else:
        log("DEADLINE reached without a COMPLETE source — nothing fired")
        return 1

    # ── Fire, tolerating "output still finalising" ────────────────────────────
    for attempt in range(1, RETRY_ATTEMPTS + 1):
        log(f"driver attempt {attempt}/{RETRY_ATTEMPTS}: {label}")
        r = subprocess.run([sys.executable, DRIVER, "--source", source, "--label", label],
                           capture_output=True, text=True, encoding="utf-8",
                           errors="replace", timeout=9000)
        tail = (r.stdout or "")[-1500:]
        print(tail, flush=True)
        try:
            with open(OUT, "a", encoding="utf-8") as fh:
                fh.write(tail + "\n")
        except Exception:
            pass
        if r.returncode == 0 and "VOICE_RUN_OK" in (r.stdout or ""):
            save_state({**state, key: {"fired": True, "label": label,
                                       "at": time.strftime("%Y-%m-%d %H:%M:%S")}})
            log(f"FIRED_OK — voice_ledger/{label}.json written; delta table above")
            return 0
        if r.returncode in RETRY_CODES:
            log(f"retryable (exit {r.returncode}: gate blocked / push fault / output "
                f"finalising) — waiting {RETRY_SLEEP}s")
            time.sleep(RETRY_SLEEP)
            continue
        log(f"NON_RETRYABLE exit {r.returncode} — stopping")
        return 1
    log("exhausted retries; the source may never publish a checkpoint")
    return 1


if __name__ == "__main__":
    sys.exit(main())

