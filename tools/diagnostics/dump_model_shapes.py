#!/usr/bin/env python3
"""
READ-ONLY DIAGNOSTIC. Writes nothing, changes nothing, trains nothing.

Purpose: settle BY MEASUREMENT the 4,096,000-parameter discrepancy between the
live serving model and its declared architecture fingerprint.

Artifact 1 - `brain_weights.bin`: a bincode dump of `TransformerWeights`:
    { config: TransformerConfig,              # 7 x usize (u64)
      token_embeddings: Vec<f32>,
      layers: Vec<TransformerLayerWeights>,   # 9 x Vec<f32> per layer
      rms_final_weight: Vec<f32>,
      output_proj: Vec<f32>,
      tokenizer: BpeTokenizer }               # serialized last; not parsed here
bincode v1 defaults: little-endian, u64 length prefixes, f32 payloads.

Artifact 2 - `atlas_ckpt.bin`: the T4 trainer checkpoint ("ATLASGPCKPT1"):
    [12B magic][u32 version][u64 step][u64 shard_tokens][u64 tensor_count]
    then per tensor: [u64 len][len f32 w][len f32 m][len f32 v]
    then [u64 FNV trailer]

Usage:  python dump_model_shapes.py FILE [FILE ...]
"""

import struct
import sys
from pathlib import Path

CONFIG_FIELDS = [
    "vocab_size", "embed_dim", "hidden_dim", "seq_len",
    "num_layers", "num_heads", "head_dim",
]
LAYER_TENSORS = ["rms1", "rms2", "wq", "wk", "wv", "wo", "w1", "w2", "w3"]
T4_MAGIC = b"ATLASGPCKPT1"


class Parser:
    """Bounds-checked cursor. Every read is verified against the buffer."""

    def __init__(self, buf: bytes, label: str):
        self.buf = buf
        self.pos = 0
        self.label = label

    def _need(self, n: int, what: str) -> None:
        if self.pos + n > len(self.buf):
            raise ValueError(
                f"{self.label}: need {n} bytes for {what} at offset {self.pos}, "
                f"only {len(self.buf) - self.pos} remain "
                f"(file is {len(self.buf)} bytes)"
            )

    def u64(self, what: str) -> int:
        self._need(8, what)
        (v,) = struct.unpack_from("<Q", self.buf, self.pos)
        self.pos += 8
        return v

    def u32(self, what: str) -> int:
        self._need(4, what)
        (v,) = struct.unpack_from("<I", self.buf, self.pos)
        self.pos += 4
        return v

    def skip_f32(self, count: int, what: str) -> None:
        self._need(count * 4, what)
        self.pos += count * 4

    def read_f32(self, count: int, what: str):
        self._need(count * 4, what)
        vals = struct.unpack_from(f"<{count}f", self.buf, self.pos)
        self.pos += count * 4
        return vals



def dump_bincode(path: Path) -> None:
    buf = path.read_bytes()
    p = Parser(buf, path.name)
    print(f"\n=== {path.name}  ({len(buf):,} bytes) - bincode TransformerWeights ===")

    config = {f: p.u64(f"config.{f}") for f in CONFIG_FIELDS}
    print("  config:")
    for f in CONFIG_FIELDS:
        print(f"    {f:<14} = {config[f]:,}")

    d = config["embed_dim"]
    v = config["vocab_size"]
    h = config["hidden_dim"]
    declared_pairs = v * d

    # --- token_embeddings ---
    n_emb = p.u64("token_embeddings.len")
    emb_rows = n_emb // d if d else -1
    print(f"  token_embeddings: {n_emb:>12,} floats   ({emb_rows:,} rows x {d})")
    p.skip_f32(n_emb, "token_embeddings payload")

    # --- layers ---
    n_layers = p.u64("layers.len")
    print(f"  layers          : {n_layers}  (config.num_layers = {config['num_layers']})")
    totals = {t: 0 for t in LAYER_TENSORS}
    per_layer_first = {}
    for li in range(n_layers):
        row = []
        for t in LAYER_TENSORS:
            ln = p.u64(f"layer[{li}].{t}.len")
            totals[t] += ln
            row.append(f"{t}={ln:,}")
            p.skip_f32(ln, f"layer[{li}].{t} payload")
        if li == 0:
            per_layer_first = dict(zip(LAYER_TENSORS, row))
    print("  layer[0] tensors:")
    for t in LAYER_TENSORS:
        print(f"    {t:<5} {per_layer_first.get(t, '?')}")

    # --- rms_final_weight ---
    n_final = p.u64("rms_final_weight.len")
    print(f"  rms_final_weight: {n_final:>12,} floats")
    p.skip_f32(n_final, "rms_final_weight payload")

    # --- output_proj ---
    n_out = p.u64("output_proj.len")
    out_rows = n_out // d if d else -1
    print(f"  output_proj     : {n_out:>12,} floats   ({out_rows:,} rows x {d})")

    trailing = len(buf) - p.pos - n_out * 4
    print(f"  tokenizer (tail): ~{trailing:,} bytes  (not parsed)")

    # --- verdict: measured vs the file's OWN config ---
    layers_declared = n_layers * (2 * d + 4 * d * d + 2 * d * h + h * d)
    declared_total = 2 * declared_pairs + d + layers_declared
    counted = n_emb + sum(totals.values()) + n_final + n_out

    print("  --- MEASURED vs DECLARED (declared derived from THIS file's config) ---")
    print(f"    measured total : {counted:>14,}")
    print(f"    declared total : {declared_total:>14,}")
    delta = declared_total - counted
    print(f"    delta          : {delta:>+14,}")
    if delta:
        if d:
            print(f"    => short by {delta // d:,} rows x {d} = {delta:,}")
        which = []
        if emb_rows * d != declared_pairs:
            which.append(f"token_embeddings ({emb_rows:,} rows, want {v:,})")
        if n_out != declared_pairs:
            which.append(f"output_proj ({out_rows:,} rows, want {v:,})")
        for t in LAYER_TENSORS:
            want = {
                "rms1": d, "rms2": d, "wq": d * d, "wk": d * d, "wv": d * d,
                "wo": d * d, "w1": d * h, "w2": h * d, "w3": d * h,
            }[t] * n_layers
            if totals[t] != want:
                which.append(f"layer.{t} (got {totals[t]:,}, want {want:,})")
        if n_final != d:
            which.append(f"rms_final (got {n_final:,}, want {d:,})")
        print(f"    => OFFENDING TENSOR(S): {'; '.join(which) if which else 'NONE FOUND (delta from length headers)'}")
    else:
        print("    => CONSISTENT: every tensor matches its config-derived shape.")


def dump_t4(path: Path) -> None:
    buf = path.read_bytes()
    print(f"\n=== {path.name}  ({len(buf):,} bytes) - T4 trainer checkpoint ===")
    print(f"  first 16 bytes: {buf[:16].hex(' ')}")

    p = Parser(buf, path.name)
    magic = buf[:12]
    if magic != T4_MAGIC:
        print(f"  NOT an ATLASGPCKPT1 file (magic = {magic!r})")
        return
    p.pos = 12
    version = p.u32("version")
    step = p.u64("step")
    shard_tokens = p.u64("shard_tokens")
    tensor_count = p.u64("tensor_count")
    print(f"  magic        : {magic.decode()}")
    print(f"  version      : {version}")
    print(f"  step         : {step:,}")
    print(f"  shard_tokens : {shard_tokens:,}")
    print(f"  tensor_count : {tensor_count:,}")

    lens = []
    per_tensor_bytes = 0
    for i in range(tensor_count):
        ln = p.u64(f"tensor[{i}].len")
        lens.append(ln)
        per_tensor_bytes += ln * 4 * 3
        p.skip_f32(ln * 3, f"tensor[{i}] w/m/v payload")

    total_w = sum(lens)
    print(f"  weights total: {total_w:,} params   (w+m+v = {per_tensor_bytes:,} bytes)")
    print("  per-tensor lengths:")
    for i, ln in enumerate(lens):
        print(f"    [{i:>3}] {ln:>12,}")

    trailer_off = p.pos
    import struct as _s
    (_t,) = _s.unpack_from("<Q", buf, trailer_off)
    expected_end = trailer_off + 8
    print(f"  FNV trailer  : {_t:#018x} @ offset {trailer_off:,}")
    if expected_end == len(buf):
        print(f"  file length  : {len(buf):,} - EXACT match (well-formed record)")
    else:
        print(f"  file length  : {len(buf):,} - MISMATCH by {len(buf) - expected_end:+,} bytes")

    # Cross-check against the shapes the converter assumed.
    print("  --- shape sanity (as a set) ---")
    for name, want in (
        ("T4 token_embeddings 8000x512", 8000 * 512),
        ("T4 output_proj      8000x512", 8000 * 512),
        ("T4 rms_final             512", 512),
        ("T4 wq/wk/wv/wo      512x512", 512 * 512),
        ("T4 w1/w2/w3      512x2048", 512 * 2048),
    ):
        hits = sum(1 for ln in lens if ln == want)
        print(f"    {name:<32} expected count in file: {hits}")


def main(argv):
    if len(argv) < 2:
        print(__doc__)
        return 1
    for arg in argv[1:]:
        path = Path(arg)
        if not path.exists():
            print(f"\n=== {path} - NOT FOUND ===")
            continue
        if path.stat().st_size == 0:
            print(f"\n=== {path.name} - EMPTY (0 bytes) ===")
            continue
        with open(path, "rb") as fh:
            head = fh.read(12)
        try:
            if head.startswith(T4_MAGIC):
                dump_t4(path)
            else:
                dump_bincode(path)
        except Exception as exc:  # noqa: BLE001 - diagnostic: report, never crash
            print(f"  PARSE ERROR: {type(exc).__name__}: {exc}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))


