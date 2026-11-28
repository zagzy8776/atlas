"""Background monitor: poll the siege kernel log until SESSION_PARAMS / SHARD_PATH /
an error appears, then write the decoded verdict to a file and exit. Verifies the
re-pushed chunk 1 actually mounted the session config (the publish fix worked)."""
import json, os, subprocess, sys, time
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
tok = open(os.path.expanduser(r"~\.kaggle\access_token"), encoding="utf-8").read().strip()
env = dict(os.environ); env["KAGGLE_API_TOKEN"] = tok
slug = "amadiisdore/atlas-t4-siege-a"
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_siege_v2_verdict.txt")
deadline = time.time() + 3 * 60 * 60  # 3 h ceiling (was 40 min — expired mid-watch once)


def decode(raw):
    norm = raw.replace("\n,", ",")
    try:
        arr = json.loads(norm)
    except Exception:
        arr = []
    if isinstance(arr, dict):
        arr = [arr]
    return "".join(o.get("data", "") for o in arr if isinstance(o, dict))


def status():
    r = subprocess.run(["kaggle", "kernels", "status", slug], capture_output=True,
                       text=True, encoding="utf-8", errors="replace", env=env)
    return (r.stdout + r.stderr).strip()


last = ""
while time.time() < deadline:
    r = subprocess.run(["kaggle", "kernels", "logs", slug], capture_output=True,
                       text=True, encoding="utf-8", errors="replace", env=env)
    log = decode(r.stdout + r.stderr)
    st = status()
    keys = {}
    for key in ("SESSION_FILE", "SESSION_PARAMS", "SESSION_PARSE_FAIL", "SHARD_PATH",
                "XRAY_VERDICT", "GRADCHECK", "ATLAS_SHARD"):
        i = log.find(key)
        if i >= 0:
            keys[key] = log[i:i + 500].splitlines()[0]
    tail = ""
    for probe in ("step ", "val step ", "CKPT_WRITTEN", "TIME_BUDGET"):
        k = log.rfind(probe)
        if k >= 0:
            tail = log[k:k + 140].splitlines()[0]
            break
    verdict = f"chars={len(log)} status={st[-40:]!r}\n"
    for k, v in keys.items():
        verdict += f"{k}: {v}\n"
    if tail:
        verdict += f"TAIL: {tail}\n"
    if verdict != last:
        with open(out, "w", encoding="utf-8") as fh:
            fh.write(verdict)
        last = verdict
    # done when the config is confirmed AND we see real training steps, or on terminal state
    configured = "ATLAS_TOTAL" in log and "496713" in log
    training = "step " in log and "val step " in log
    done_state = any(s in st for s in ("COMPLETE", "ERROR", "CANCELLED"))
    if (configured and training) or done_state or "SESSION_PARSE_FAIL" in log:
        with open(out, "a", encoding="utf-8") as fh:
            fh.write(f"\n=== MONITOR_EXIT configured={configured} training={training} "
                     f"done={done_state} ===\n")
        break
    time.sleep(45)
