"""slice_shard.py — forge a training slice from a large ATLASSHD v1 token shard.

WHY THIS EXISTS
---------------
The 97,622-token smoke shard cannot show generalization: 58.5M parameters against
97.6k tokens is ~600 parameters per token, so the model memorises it (trained loss
runs to zero while held-out loss stalls or turns up). A slice that is large against
what the model can memorise in a few epochs, but small enough to actually finish,
shows the OTHER regime: held-out loss falling WITH trained loss. That is the
generalization curve, and it is the one number the smoke shard structurally cannot
produce.

WHAT IT DOES
------------
Reads a source shard, selects `--tokens` tokens as 256-token windows spread with a
uniform stride across the whole source (so the slice is distributionally
representative rather than "the first N tokens"), and writes a byte-valid ATLASSHD
v1 shard carrying the SOURCE's fingerprint and vocab VERBATIM — the ids mean
exactly what they meant, so the same model, tokenizer and checkpoint format apply
with no re-tokenization and no new fingerprint to reconcile.

The token count is forced to a multiple of 256, which makes the engine's held-out
segment a FULL 256-token window (255 predictions) instead of a short tail.

USAGE
    python slice_shard.py --src <big.shard.bin> --out <out.shard.bin>
                         [--tokens 2000128] [--contiguous] [--offset 0]
"""
import os
import struct
import sys

MAGIC = b"ATLASSHD"
WINDOW = 256  # must equal SEQ in t4_ascent/src/main.rs
HEADER_PROBE = 64


def read_header(path):
    """Parse the ATLASSHD v1 header. Mirrors src/train/shard.rs layout:
       [0..8) magic | [8..12) version | [12..16) header_len | [16..16+H) bincode
       (version u32, vocab_size u32, fingerprint String<u64 len>, token_count u64)
       then the payload at a 64-byte boundary."""
    with open(path, "rb") as fh:
        head = fh.read(HEADER_PROBE)
    if head[:8] != MAGIC:
        raise SystemExit(f"ERROR: {path} is not an ATLASSHD shard")
    version = struct.unpack_from("<I", head, 8)[0]
    header_len = struct.unpack_from("<I", head, 12)[0]
    meta_version, vocab = struct.unpack_from("<II", head, 16)
    fp_len = struct.unpack_from("<Q", head, 24)[0]
    if fp_len > HEADER_PROBE - 32:
        raise SystemExit(f"ERROR: implausible fingerprint length {fp_len}")
    fingerprint = head[32:32 + fp_len]
    count_off = 32 + fp_len
    token_count = struct.unpack_from("<Q", head, count_off)[0]
    payload_off = (16 + header_len + 63) // 64 * 64
    size = os.path.getsize(path)
    if version != 1 or meta_version != 1:
        raise SystemExit(f"ERROR: unsupported shard version {version}/{meta_version}")
    if (size - payload_off) // 4 != token_count:
        raise SystemExit(
            f"ERROR: header token_count {token_count} disagrees with payload "
            f"({size - payload_off} bytes = {(size - payload_off) // 4} tokens)"
        )
    return {
        "version": version, "header_len": header_len, "vocab": vocab,
        "fingerprint": fingerprint, "token_count": token_count,
        "count_off": count_off, "payload_off": payload_off, "bytes": size,
    }


def read_tokens(path, hdr, start, count):
    """Read `count` u32 LE ids starting at token index `start`."""
    with open(path, "rb") as fh:
        fh.seek(hdr["payload_off"] + start * 4)
        raw = fh.read(count * 4)
    if len(raw) != count * 4:
        raise SystemExit(f"ERROR: short read at token {start} (+{count})")
    return list(struct.unpack(f"<{count}I", raw))


def segment_starts(n, window=WINDOW):
    """EXACTLY the engine's partitioning (segment_starts in main.rs): contiguous
    windows, keeping a final short window as long as >= 2 tokens remain."""
    starts, i = [], 0
    while i + 1 < n:
        end = min(i + window, n)
        if end - i >= 2:
            starts.append(i)
        i = end
    return starts


def select(hdr, want, contiguous, offset):
    """Return (start, count) picks in output order.

    Strided mode (default) takes `want // WINDOW` windows spaced uniformly over the
    whole source, so the slice spans the corpus instead of its opening pages. Every
    window is a coherent 256-token snippet and the model only ever sees 255 tokens
    of context, so striding costs nothing in text quality and buys
    representativeness.
    """
    nsrc = hdr["token_count"]
    nwin = want // WINDOW
    if contiguous:
        if offset + want > nsrc:
            raise SystemExit(f"ERROR: offset {offset} + {want} exceeds {nsrc} tokens")
        return [(offset + w * WINDOW, WINDOW) for w in range(nwin)]
    if nwin > nsrc // WINDOW:
        raise SystemExit(f"ERROR: need {nwin} windows but source holds {nsrc // WINDOW}")
    stride = nsrc // nwin  # uniform spacing; the last window lands near the corpus end
    return [(w * stride, WINDOW) for w in range(nwin)]


def main():
    args = sys.argv[1:]

    def opt(name, default=None):
        if name in args:
            i = args.index(name)
            if i + 1 < len(args):
                return args[i + 1]
        return default

    src, out = opt("--src"), opt("--out")
    if not src or not out:
        raise SystemExit(__doc__)
    want = int(opt("--tokens", "2000128"))
    contiguous = "--contiguous" in args
    offset = int(opt("--offset", "0"))
    want = want // WINDOW * WINDOW  # a full trailing window, never a stub

    hdr = read_header(src)
    print(f"SOURCE {src}")
    print(f"  magic {MAGIC.decode()} version {hdr['version']} header_len {hdr['header_len']} "
          f"vocab {hdr['vocab']} fingerprint {hdr['fingerprint'].decode()} "
          f"tokens {hdr['token_count']:,} bytes {hdr['bytes']:,}")
    print(f"  payload_off {hdr['payload_off']} count_off {hdr['count_off']}")

    picks = select(hdr, want, contiguous, offset)
    n = len(picks) * WINDOW
    toks = []
    for (start, count) in picks:
        toks.extend(read_tokens(src, hdr, start, count))
    assert len(toks) == n, (len(toks), n)
    print(f"MODE {'contiguous' if contiguous else 'strided'} windows {len(picks)} "
          f"stride {hdr['token_count'] // len(picks)} tokens {n:,}")

    # Header: copy the source's first payload_off bytes VERBATIM (magic, version,
    # header_len, bincode meta incl. fingerprint) and patch only token_count, so the
    # slice is indistinguishable from something pack_shard itself wrote.
    with open(src, "rb") as fh:
        head = bytearray(fh.read(hdr["payload_off"]))
    struct.pack_into("<Q", head, hdr["count_off"], n)
    with open(out, "wb") as fh:
        fh.write(head)
        fh.write(struct.pack(f"<{n}I", *toks))

    # ── Verify by re-reading with the ENGINE'S logic, not ours ────────────────
    vh = read_header(out)
    with open(out, "rb") as fh:
        fh.seek(vh["payload_off"])
        vraw = fh.read()
    vt = list(struct.unpack(f"<{len(vraw) // 4}I", vraw))
    assert vh["fingerprint"] == hdr["fingerprint"], "fingerprint drifted"
    assert vh["vocab"] == hdr["vocab"], "vocab drifted"
    assert vh["token_count"] == n, "header count drifted"
    assert vt == toks, "payload drifted"
    starts = segment_starts(len(vt))
    nseg = len(starts) - 1
    val_off = starts[nseg]
    print(f"WROTE {out} ({os.path.getsize(out):,} bytes, {n:,} tokens, vocab {vh['vocab']})")
    print(f"  VERIFIED fingerprint {vh['fingerprint'].decode()} payload_identical "
          f"vocab_identical header_consistent")
    print(f"  geometry starts {len(starts)} train_segments {nseg} "
          f"tokens_per_epoch {sum(starts[k + 1] - starts[k] for k in range(nseg)):,} "
          f"val_tokens {len(vt) - val_off} val_predictions {len(vt) - val_off - 1}")
    for ep in (1, 3):
        print(f"  {ep} epoch(s) = {ep * nseg:,} steps "
              f"= {ep * nseg * 0.84 / 3600:.2f} h at 840 ms/step")


if __name__ == "__main__":
    main()

