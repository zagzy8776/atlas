#!/usr/bin/env python3
"""
READ-ONLY PROOF of the convert_t4_checkpoint.rs stream desync.

Hypothesis
----------
`convert_t4_checkpoint.rs:124-125`
    let layers_to_take = std::cmp::min(T4_LAYERS, local_layers);  // min(12,10) = 10
    for layer_idx in 0..layers_to_take {                          // reads only 10
bounds the READ loop by the LOCAL layer count while the file holds T4_LAYERS=12.
Reading consumes 10 of 12 layer groups, so the stream desyncs and:
  * `rms_final` is read from layer 10's `rms1`  (512 floats — PASSES its check!)
  * `output_proj` length is read from layer 10's `rms2` (512, not 4,096,000)
which is exactly what convert.log printed.

This script reproduces that walk byte-for-byte against the real file.
"""

import struct
import sys
from pathlib import Path

MAGIC = b"ATLASGPCKPT1"
T4_LAYERS = 12
HEADER = 12 + 4 + 8 + 8 + 8  # magic + version + step + shard_tokens + tensor_count
LAYER_TENSORS = 9


def walk(path: Path) -> int:
    buf = path.read_bytes()
    if buf[:12] != MAGIC:
        print(f"{path.name}: not an ATLASGPCKPT1 file")
        return 1

    version, step, shard_tokens, tensor_count = struct.unpack_from("<IQQQ", buf, 12)
    print(f"\n=== {path.name} ({len(buf):,} bytes) ===")
    print(f"  version={version} step={step:,} shard_tokens={shard_tokens:,} "
          f"tensor_count={tensor_count}")

    pos = HEADER
    # tensor[0] = token_embeddings
    (n,) = struct.unpack_from("<Q", buf, pos)
    pos += 8 + n * 4 * 3

    def peek(tag):
        (v,) = struct.unpack_from("<Q", buf, pos)
        print(f"  offset {pos:>12,}  next u64 = {v:>12,}   <-- {tag}")
        return v

    # --- What the converter ACTUALLY does: read only min(12,10)=10 layers ---
    print("\n  [A] AS THE CONVERTER RUNS IT: read 10 layers (min(T4_LAYERS, local_layers))")
    for _ in range(10 * LAYER_TENSORS):
        (ln,) = struct.unpack_from("<Q", buf, pos)
        pos += 8 + ln * 4 * 3
    a = peek("converter calls this 'rms_final'")
    pos += 8 + a * 4 * 3
    b = peek("converter calls this the 'output_proj' LENGTH")
    print(f"        expected 4,096,000 (8000x512) -> {'MISMATCH' if b != 4096000 else 'ok'}"
          f"  => 'output_proj length mismatch'; ABORT")

    # --- What it SHOULD do: read all 12 layers, then rms_final, then output_proj ---
    pos = HEADER
    (n,) = struct.unpack_from("<Q", buf, pos)
    pos += 8 + n * 4 * 3
    for _ in range(T4_LAYERS * LAYER_TENSORS):
        (ln,) = struct.unpack_from("<Q", buf, pos)
        pos += 8 + ln * 4 * 3
    print("\n  [B] AS IT SHOULD BE: read all 12 layers")
    c = peek("true 'rms_final'")
    pos += 8 + c * 4 * 3
    d = peek("true 'output_proj'")
    print(f"        rms_final={c} (want 512)  output_proj={d:,} "
          f"(want 4,096,000) -> {'RESOLVED' if c == 512 and d == 4096000 else 'still wrong'}")
    return 0


def main(argv):
    if len(argv) < 2:
        print(__doc__)
        return 1
    for arg in argv[1:]:
        p = Path(arg)
        if not p.exists() or p.stat().st_size == 0:
            print(f"{p}: missing or empty")
            continue
        walk(p)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
