"""_kstatus.py — one-shot kernel status (for a poll loop that survives the 30 s
command window). Law v18: the SLUG comes from the TITLE, so poll the slug Kaggle
actually created, not the id the metadata declared.

USAGE
    python _kstatus.py [slug]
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

slug = sys.argv[1] if len(sys.argv) > 1 else "amadiisdore/atlas-first-word"
r = subprocess.run(["kaggle", "kernels", "status", slug], capture_output=True,
                   text=True, encoding="utf-8", errors="replace", env=env, timeout=300)
print(f"{slug}: {(r.stdout or '').strip()} {(r.stderr or '').strip()[:200]}")
