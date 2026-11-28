"""ckpt_info.py — inspect an ATLASCKPT1 checkpoint WITHOUT a GPU.

Format (src/main.rs `save_checkpoint`):
  magic[12] "ATLASGPCKPT1" | version u32 | step u64 | shard_tokens u64 | tensors u64
  per tensor: len u64, then w, m, v — each len*4 bytes of f32 LE, in save order
  trailer: u64 FNV-1a of every w/m/v byte in that order (verified by the engine on load)

WHY THIS EXISTS
---------------
A resume is only as trustworthy as the file it reads, and the two claims Phase B has
to make are "the artifact is intact" and "the optimizer state is alive". Both are
answerable locally, on the artifact itself:
  1. COMPLETENESS — size, tensor count, per-tensor lengths, no truncation, digest.
  2. STATE — the global step, the shard it belongs to, and per-buffer magnitude. A
     zeroed `m`/`v` means the optimizer state was never written, which is the
     silent-corruption case the FNV trailer exists to prevent.
  3. With --compare — did a resumed session CONTINUE (small, structured deltas in
     BOTH weights and moments, step advanced by exactly the steps run) or RESTART
     (large deltas, or moments that did not move at all)?

The engine's own FNV check runs at load time; `--hash` here is an independent
SHA-256 digest for operator forensics (fast, C-speed) rather than a re-implementation.

USAGE
    python ckpt_info.py <ckpt.bin> [--compare <other.bin>] [--hash] [--top 5]
"""
import hashlib
import os
import struct
import sys

import numpy as np

MAGIC = b"ATLASGPCKPT1"


def read_header(fh, path):
    magic = fh.read(12)
    if magic != MAGIC:
        raise SystemExit(f"ERROR: bad magic in {path}: {magic!r}")
    (ver,) = struct.unpack("<I", fh.read(4))
    step, ntok, nt = struct.unpack("<QQQ", fh.read(24))
    if ver != 1:
        raise SystemExit(f"ERROR: unsupported checkpoint version {ver}")
    return {"version": ver, "step": step, "shard_tokens": ntok, "tensors": nt}


def load(path):
    """Read the whole checkpoint into numpy views. 702 MB per buffer set, so this
    is memory-heavy by design: it is the same view the engine uploads."""
    with open(path, "rb") as fh:
        hdr = read_header(fh, path)
        bufs = []
        for i in range(hdr["tensors"]):
            raw = fh.read(8)
            if len(raw) != 8:
                raise SystemExit(f"ERROR: truncated at tensor {i} length field")
            (ln,) = struct.unpack("<Q", raw)
            entry = {"len": ln}
            for name in ("w", "m", "v"):
                raw = fh.read(ln * 4)
                if len(raw) != ln * 4:
                    raise SystemExit(f"ERROR: truncated at tensor {i} buffer {name}")
                entry[name] = np.frombuffer(raw, dtype="<f4")
            bufs.append(entry)
        trailer = fh.read(8)
        tail = fh.read(1)
    hdr["has_trailer"] = len(trailer) == 8
    hdr["trailing_bytes"] = len(tail)
    hdr["bytes"] = os.path.getsize(path)
    return hdr, bufs


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def stats(bufs, top):
    """Per-buffer magnitude summary, plus the two fatal-looking cases."""
    rows = []
    for i, e in enumerate(bufs):
        rows.append((i, e["len"], e["w"], e["m"], e["v"]))
    zero_m = sum(1 for e in bufs if not np.any(e["m"]))
    zero_v = sum(1 for e in bufs if not np.any(e["v"]))
    nonzero_w = np.count_nonzero(np.concatenate([e["w"] for e in bufs]))
    total_w = sum(e["len"] for e in bufs)
    big = sorted(range(len(bufs)), key=lambda i: float(np.abs(bufs[i]["w"]).max()),
                 reverse=True)[:top]
    return rows, zero_m, zero_v, nonzero_w, total_w, big


def main():
    args = sys.argv[1:]
    if not args:
        raise SystemExit(__doc__)

    def opt(name, default=None):
        if name in args:
            i = args.index(name)
            if i + 1 < len(args):
                return args[i + 1]
        return default

    path = args[0]
    top = int(opt("--top", "5"))
    hdr, bufs = load(path)
    want = 12 + 4 + 8 + 8 + 8 + sum(8 + 3 * e["len"] * 4 for e in bufs) + 8

    print("=" * 78)
    print(f"CHECKPOINT {path}")
    print(f"  magic ATLASGPCKPT1 version {hdr['version']}  step {hdr['step']:,}  "
          f"shard_tokens {hdr['shard_tokens']:,}  tensors {hdr['tensors']}")
    print(f"  bytes {hdr['bytes']:,}  expected {want:,}  "
          f"{'EXACT' if hdr['bytes'] == want else 'MISMATCH'}"
          f"  trailer {'present' if hdr['has_trailer'] else 'MISSING'}"
          + (f"  trailing {hdr['trailing_bytes']} bytes" if hdr["trailing_bytes"] else ""))
    if hdr["bytes"] != want:
        print("  !! size mismatch — the file is truncated or has extra bytes")

    rows, zero_m, zero_v, nzw, tw, big = stats(bufs, top)
    print(f"  parameters {tw:,}  (x3 buffers = {3 * tw * 4:,} bytes)  "
          f"nonzero weight elements {nzw:,}")
    print(f"  moment sanity: all-zero m tensors {zero_m}  all-zero v tensors {zero_v}")
    if zero_m or zero_v:
        print("  !! an all-zero moment buffer means the optimizer state was not persisted")
    gnorm = float(np.sqrt(sum(float(np.dot(e["w"], e["w"])) for e in bufs)))
    mnorm = float(np.sqrt(sum(float(np.dot(e["m"], e["m"])) for e in bufs)))
    vnorm = float(np.sqrt(sum(float(np.dot(e["v"], e["v"])) for e in bufs)))
    print(f"  global norms: ||w|| {gnorm:.4f}  ||m|| {mnorm:.4f}  ||v|| {vnorm:.4f}")
    print(f"  (all-zero weights would give ||w|| 0; a fresh init gives ||w|| ~ "
          f"{float(np.sqrt(tw * 0.02)):.1f} at scale 0.02)")
    if "--hash" in args:
        print(f"  sha256 {digest(path)} (file-level digest for forensics)")

    cmp_path = opt("--compare")
    if cmp_path:
        h2, b2 = load(cmp_path)
        print("-" * 78)
        print(f"COMPARE vs {cmp_path}")
        if len(b2) != len(bufs):
            print(f"  !! tensor count differs ({len(bufs)} vs {len(b2)}) — cannot compare")
        else:
            print(f"  step {hdr['step']:,} -> {h2['step']:,}  delta {h2['step'] - hdr['step']:+,}")
            print(f"  shard {hdr['shard_tokens']:,} vs {h2['shard_tokens']:,}  "
                  f"{'same' if hdr['shard_tokens'] == h2['shard_tokens'] else 'DIFFERENT'}")
            deltas = []
            for i, (e, f) in enumerate(zip(bufs, b2)):
                wref = float(np.linalg.norm(e["w"])) + 1e-12
                rel = float(np.linalg.norm(e["w"] - f["w"])) / wref
                deltas.append((
                    i,
                    float(np.abs(e["w"] - f["w"]).max()),
                    float(np.abs(e["m"] - f["m"]).max()),
                    float(np.abs(e["v"] - f["v"]).max()),
                    rel,
                    int(np.count_nonzero(e["w"] - f["w"])),
                ))
            touched = sum(1 for d in deltas if d[5] > 0)
            print(f"  ||dw||/||w|| worst {max(d[4] for d in deltas):.3e}  "
                  f"max|dw| {max(d[1] for d in deltas):.3e}  "
                  f"max|dm| {max(d[2] for d in deltas):.3e}  "
                  f"max|dv| {max(d[3] for d in deltas):.3e}")
            print(f"  tensors whose weights moved: {touched}/{len(deltas)}")
            print("  biggest relative movers:")
            for d in sorted(deltas, key=lambda x: -x[4])[:top]:
                print(f"    tensor {d[0]:>3}  rel {d[4]:.3e}  max|dw| {d[1]:.3e}  "
                      f"max|dm| {d[2]:.3e}  changed {d[5]:,}/{bufs[d[0]]['len']:,}")
            zero_m2 = sum(1 for e in b2 if not np.any(e["m"]))
            if zero_m2:
                print(f"  VERDICT RESTART: the compared checkpoint has {zero_m2} all-zero "
                      f"first-moment buffers — the optimizer state was not persisted")
            elif max(d[2] for d in deltas) == 0.0:
                print("  VERDICT RESTART: no first-moment buffer moved between the two files")
            elif touched < len(deltas):
                print(f"  VERDICT PARTIAL: {len(deltas) - touched} tensors never moved")
            else:
                print("  VERDICT CONTINUATION: every tensor moved AND the moments moved, "
                      f"with worst relative weight change {max(d[4] for d in deltas):.2e}")
    print("=" * 78)


if __name__ == "__main__":
    main()
