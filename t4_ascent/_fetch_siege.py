"""fetch one-shot: decode the running siege kernel's log and show SESSION_PARAMS."""
import json, os, subprocess, sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
tok = open(os.path.expanduser(r"~\.kaggle\access_token"), encoding="utf-8").read().strip()
env = dict(os.environ); env["KAGGLE_API_TOKEN"] = tok
slug = "amadiisdore/atlas-t4-siege-a"
r = subprocess.run(["kaggle", "kernels", "logs", slug], capture_output=True, text=True,
                   encoding="utf-8", errors="replace", env=env)
raw = r.stdout + r.stderr
norm = raw.replace("\n,", ",")
try:
    arr = json.loads(norm)
except Exception:
    arr = []
if isinstance(arr, dict):
    arr = [arr]
log = "".join(o.get("data", "") for o in arr if isinstance(o, dict))
print(f"=== decoded {len(log)} chars (raw {len(raw)}) ===")
for key in ("SESSION_FILE", "SESSION_PARAMS", "SESSION_PARSE_FAIL"):
    i = log.find(key)
    if i >= 0:
        print(log[i:i+400].splitlines()[0])
for probe in ("step ", "val step ", "CKPT_WRITTEN", "shard", "XRAY", "GRADCHECK"):
    k = log.rfind(probe)
    if k >= 0:
        print("TAIL:", log[k:k+140].splitlines()[0])
print("--- last 800 chars ---")
print(log[-800:])
