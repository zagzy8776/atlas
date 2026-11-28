"""watch_handoff.py — keep the watch, then hand off. Start once; leave it alone.

The order is "execute Phase B v2 immediately upon Phase C's completion". A 6-hour GPU
run can end while nobody is looking, so the transition is driven by a watchdog rather
than by whoever happens to check the poller.

Contract with run_phase_b_v2.py:
    0 -> pushed and polling (stop, success)
    2 -> Phase C not finished yet (wait and retry)
    1 -> a hard gate failed (persisted-state / preflight) -> STOP, human decision

Every observation is appended to t4_ascent/handoff_watch.log.
"""
import datetime
import os
import subprocess
import sys
import time

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOLS = os.path.join(BASE, "t4_ascent")
LOG = os.path.join(TOOLS, "handoff_watch.log")
INTERVAL = 300          # 5 minutes
MAX_HOURS = 12          # give up after 12 h of watching


def log(msg):
    line = f"[{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def main():
    log(f"WATCH_STARTED interval={INTERVAL}s max={MAX_HOURS}h")
    deadline = time.time() + MAX_HOURS * 3600
    while time.time() < deadline:
        r = subprocess.run([sys.executable, os.path.join(TOOLS, "run_phase_b_v2.py")],
                           capture_output=True, text=True, cwd=BASE)
        out = (r.stdout or "") + (r.stderr or "")
        tail = out.strip().splitlines()[-1] if out.strip() else "(no output)"
        if r.returncode == 0:
            log("HANDOFF_SUCCEEDED — Phase B v2 is running")
            log(out[-2000:])
            return 0
        if r.returncode == 2:
            log(f"waiting on Phase C: {tail}")
        else:
            log(f"HARD_FAILURE rc={r.returncode} — stopping, human decision required")
            log(out[-3000:])
            return r.returncode
        time.sleep(INTERVAL)
    log("WATCH_TIMEOUT — Phase C did not complete within the watch window")
    return 1


if __name__ == "__main__":
    sys.exit(main())
