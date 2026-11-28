"""_dl_ckpt.py — pull a COMPLETE kernel's output (the 702 MB ATLASCKPT1 checkpoint)
to local disk, so Operation FIRST WORD can run on the local box's CPU with NO
Kaggle GPU quota.

The earlier stub download broke mid-transfer (IncompleteRead); this retries and
verifies the file we got is actually an ATLASGPCKPT1 checkpoint of the expected
size, because a truncated artifact must not be mistaken for weights.

USAGE
    python _dl_ckpt.py [kernel-slug] [--dest DIR]
"""
import os
import subprocess
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

BASE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_SLUG = "amadiisdore/atlas-t4-generalize"
EXPECTED = 702438312  # 40 hdr + 111*8 lens + 58,536,448*3*4 + 8 trailer


def opt(name, default=None):
    a = sys.argv[1:]
    return a[a.index(name) + 1] if name in a else default


def kaggle_env():
    tok = open(os.path.expanduser(r"~\.kaggle\access_token"), encoding="utf-8").read().strip()
    env = dict(os.environ)
    env["KAGGLE_API_TOKEN"] = tok
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    return env


def main():
    pos = [a for a in sys.argv[1:] if not a.startswith("--")]
    slug = pos[0] if pos else DEFAULT_SLUG
    dest = opt("--dest", os.path.join(BASE, "_ckpt_dl"))
    os.makedirs(dest, exist_ok=True)

    # A COMPLETE run is required; Kaggle only serves output for finished kernels.
    st = subprocess.run(["kaggle", "kernels", "status", slug], capture_output=True,
                        text=True, encoding="utf-8", errors="replace",
                        env=kaggle_env(), timeout=300)
    print("STATUS", (st.stdout or "").strip()[-80:], (st.stderr or "").strip()[-200:])

    r = subprocess.run(["kaggle", "kernels", "output", slug, "-p", dest],
                       capture_output=True, text=True, encoding="utf-8",
                       errors="replace", env=kaggle_env(), timeout=3600)
    print("OUTPUT_RC", r.returncode)
    print((r.stdout or "")[-1500:])
    print((r.stderr or "")[-1500:])

    ck = os.path.join(dest, "atlas_ckpt.bin")
    if not os.path.exists(ck):
        print("CKPT_MISSING", ck)
        return 1
    size = os.path.getsize(ck)
    with open(ck, "rb") as fh:
        magic = fh.read(12)
    ok = (size == EXPECTED) and (magic == b"ATLASGPCKPT1")
    print(f"CKPT size {size:,} expected {EXPECTED:,} magic {magic!r} "
          f"VERDICT {'OK' if ok else 'BAD'}")
    print("CKPT_PATH", ck)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
