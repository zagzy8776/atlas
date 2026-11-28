"""ckpt_info_selftest.py — validate ckpt_info.py against synthetic ATLASCKPT1 files.

The checkpoint format is fully specified (magic + version + step + shard_tokens +
tensor count, then per tensor a length and its w/m/v f32 blocks, then an FNV-1a
trailer), so a correct writer is a few lines and the reader can be graded without a
GPU. Four artifacts are built and the reported verdicts are asserted:

  GOOD     -> size EXACT, moments non-zero
  RESUMED  -> --compare reports CONTINUATION with the right step delta
  ZEROED   -> --compare reports RESTART (the silent-corruption case)
  SHORT    -> refuses: truncated mid-tensor
"""
import os
import struct
import subprocess
import sys
import tempfile

import numpy as np

MAGIC = b"ATLASGPCKPT1"
FNV_OFFSET = 0xCBF29CE484222325
FNV_PRIME = 0x100000001B3
HERE = os.path.dirname(os.path.abspath(__file__))


def fnv(state, b):
    h = state
    for x in b:
        h ^= int(x)
        h = (h * FNV_PRIME) & 0xFFFFFFFFFFFFFFFF
    return h


def write_ckpt(path, step, ntok, tensors, truncate=False):
    out = bytearray()
    out += MAGIC
    out += struct.pack("<I", 1)
    out += struct.pack("<QQQ", step, ntok, len(tensors))
    h = FNV_OFFSET
    for (w, m, v) in tensors:
        out += struct.pack("<Q", len(w))
        for buf in (w, m, v):
            b = np.asarray(buf, dtype="<f4").tobytes()
            h = fnv(h, b)
            out += b
    out += struct.pack("<Q", h)
    if truncate:
        out = out[: len(out) // 2]
    with open(path, "wb") as fh:
        fh.write(bytes(out))
    return len(out)


def run(*a):
    r = subprocess.run([sys.executable, os.path.join(HERE, "ckpt_info.py"), *a],
                       capture_output=True, text=True)
    return r.returncode, r.stdout + r.stderr


def main():
    tmp = tempfile.mkdtemp(prefix="atlas_ckpt_test_")
    rng = np.random.default_rng(7)
    lens = [4, 8, 2, 3]
    base = [
        (rng.normal(0, 0.02, n).astype("<f4"),
         rng.normal(0, 0.001, n).astype("<f4"),
         rng.normal(0, 0.0001, n).astype("<f4"))
        for n in lens
    ]
    resumed = [
        ((w + rng.normal(0, 1e-5, len(w))).astype("<f4"),
         (m + rng.normal(0, 1e-5, len(m))).astype("<f4"),
         (v + rng.normal(0, 1e-6, len(v))).astype("<f4"))
        for (w, m, v) in base
    ]
    zeroed = [(rng.normal(0, 0.02, n).astype("<f4"), np.zeros(n, dtype="<f4"),
               rng.normal(0, 0.0001, n).astype("<f4")) for n in lens]

    p_good = os.path.join(tmp, "good.bin")
    p_res = os.path.join(tmp, "resumed.bin")
    p_zero = os.path.join(tmp, "zeroed.bin")
    p_short = os.path.join(tmp, "short.bin")
    n_good = write_ckpt(p_good, 4000, 97622, base)
    write_ckpt(p_res, 4035, 97622, resumed)
    write_ckpt(p_zero, 4000, 97622, zeroed)
    write_ckpt(p_short, 4000, 97622, base, truncate=True)

    checks = []

    rc, out = run(p_good, "--hash")
    checks.append(("good: exact size reported", "EXACT" in out, rc, out))
    checks.append(("good: step parsed", "step 4,000" in out, rc, out))
    checks.append(("good: shard parsed", "shard_tokens 97,622" in out, rc, out))
    checks.append(("good: 4 tensors", "tensors 4" in out, rc, out))
    checks.append(("good: moments non-zero", "all-zero m tensors 0" in out, rc, out))
    checks.append(("good: sha256 printed", "sha256 " in out, rc, out))
    checks.append(("good: declared bytes == written", f"{n_good:,}" in out, rc, out))

    rc, out = run(p_good, "--compare", p_res)
    checks.append(("resumed: step delta +35", "delta +35" in out, rc, out))
    checks.append(("resumed: CONTINUATION verdict", "VERDICT CONTINUATION" in out, rc, out))
    checks.append(("resumed: all tensors moved", "4/4" in out, rc, out))

    rc, out = run(p_good, "--compare", p_zero)
    checks.append(("zeroed: RESTART verdict", "VERDICT RESTART" in out, rc, out))

    rc, out = run(p_short)
    checks.append(("short: refused (nonzero exit)", rc != 0, rc, out))
    checks.append(("short: says truncated", "truncated" in out.lower(), rc, out))

    bad = 0
    for name, ok, rc, out in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
        if not ok:
            bad += 1
            print("        --- output was ---")
            for line in out.strip().splitlines()[-12:]:
                print("        " + line)
    print(f"ckpt_info selftest: {len(checks) - bad}/{len(checks)} passed "
          f"(artifacts in {tmp})")
    raise SystemExit(1 if bad else 0)


if __name__ == "__main__":
    main()
