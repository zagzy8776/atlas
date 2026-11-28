"""_list_kernels.py — confirm the exact slugs of my kernels (the chain parent for
the FIRST WORD probe must be a COMPLETE run whose output carries atlas_ckpt.bin)."""
import os
import subprocess
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

tok = open(os.path.expanduser(r"~\.kaggle\access_token"), encoding="utf-8").read().strip()
env = dict(os.environ)
env["KAGGLE_API_TOKEN"] = tok
env["PYTHONIOENCODING"] = "utf-8"
env["PYTHONUTF8"] = "1"

r = subprocess.run(["kaggle", "kernels", "list", "--mine", "-v"],
                   capture_output=True, text=True, encoding="utf-8",
                   errors="replace", env=env, timeout=600)
print("rc", r.returncode)
print((r.stdout or "")[:6000])
print("STDERR", (r.stderr or "")[:2000])
