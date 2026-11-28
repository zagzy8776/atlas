"""_kfiles.py — list a kernel's output manifest (Gate 3, metadata-only and cheap).

A checkpoint that is not in the parent's output manifest does not exist, whatever the
run's log said. This is the check to run BEFORE chaining a probe off a parent.

USAGE
    python _kfiles.py [kernel-slug]
"""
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

slug = sys.argv[1] if len(sys.argv) > 1 else "amadiisdore/atlas-t4-generalize"
r = subprocess.run(["kaggle", "kernels", "files", slug, "-v"],
                   capture_output=True, text=True, encoding="utf-8",
                   errors="replace", env=env, timeout=300)
print("rc", r.returncode)
print((r.stdout or "")[:4000])
print("STDERR", (r.stderr or "")[:1000])
print("HAS_CKPT", "atlas_ckpt.bin" in (r.stdout or ""))
