"""_push_firstword.py — push the FIRST WORD kernel (CPU-only) and report the slug.

Separated from the shell so the token is attached without quoting games, and the
result is captured even when the push outlives a single command window.
"""
import os
import subprocess
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KDIR = os.path.join(BASE, "kaggle_t4_firstword")

tok = open(os.path.expanduser(r"~\.kaggle\access_token"), encoding="utf-8").read().strip()
env = dict(os.environ)
env["KAGGLE_API_TOKEN"] = tok
env["PYTHONIOENCODING"] = "utf-8"
env["PYTHONUTF8"] = "1"

r = subprocess.run(["kaggle", "kernels", "push", "-p", KDIR],
                   capture_output=True, text=True, encoding="utf-8",
                   errors="replace", env=env, timeout=900)
print("PUSH_RC", r.returncode)
print((r.stdout or "")[:4000])
print("STDERR", (r.stderr or "")[:2000])
