"""Atlas FIRST WORD — Operation "FIRST WORD": hear the model say something.

The training engine could MEASURE loss but never SAMPLE, so a 58.5M-parameter Atlas
had a held-out curve and no voice. This kernel gives it one, with NO FORK of the
engine: the SAME scalar forward path that the GPU loss is parity-proven against is
used to expose the next-token distribution, then temperature+top-p samples, and the
fingerprint-verified BPE table decodes ids back to text.

Three properties this probe is built to guarantee:
  * SAME ENGINE — main.rs is embedded verbatim below (byte-identical to
    t4_ascent/src/main.rs), exactly like every other Atlas kernel.
  * SAME VOCABULARY — the decode table embedded here was exported from the SAME
    tokenizer artifact the shard was packed with. That identity is NOT assumed: it
    is the fingerprint `fe79f45ee334796d`, printed by the exporter and re-checked
    against the shard header here.
  * CPU ONLY — generation needs no GPU, so this kernel is enable_gpu=false and
    spends no scarce T4 quota.

Pipeline:
  1. Rust toolchain.
  2. Write the t4_ascent crate (main.rs + the decode table, embedded verbatim).
  3. Build (cudarc dynamic-loading; no CUDA libraries needed at build time).
  4. Mount a COMPLETE parent's output (kernel_sources) to obtain atlas_ckpt.bin.
  5. Run ATLAS_GENERATE and print FIRST_WORD.

If no checkpoint is mounted, the engine still runs and says PLUMBING ONLY. A run
that cannot show real text must SAY so rather than pass noise off as speech.
"""
import json
import os
import subprocess

WORK = os.path.expanduser("~/t4_ascent")
OUTDIR = "/kaggle/working"
LOG = os.path.join(OUTDIR, "firstword_output.txt")
EXPECTED_FP = "fe79f45ee334796d"

log_lines = []


def sh(cmd, timeout=3600):
    print(f"[cmd] {cmd}", flush=True)
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    print(r.stdout[-8000:])
    print(r.stderr[-4000:], flush=True)
    log_lines.append(f"$ {cmd}\n{r.stdout}\n{r.stderr}\n[exit {r.returncode}]")
    return r.returncode, r.stdout


def flush_log(extra=None):
    try:
        with open(LOG, "w", encoding="utf-8") as f:
            f.write("\n".join(log_lines + (extra or [])))
    except Exception as e:
        print(f"LOG_FLUSH_FAIL {e}")


def sh_run(cmd, flush_every=20):
    """Stream a LONG job line by line, flushing the log every N lines. A CPU-only
    generation of ~100 tokens is minutes long; a log only written at the end is a
    log lost when the session dies."""
    print(f"[cmd] {cmd}", flush=True)
    p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True, bufsize=1)
    lines = []
    for line in p.stdout:
        line = line.rstrip("\n")
        print(line, flush=True)
        lines.append(line)
        if flush_every and len(lines) % flush_every == 0:
            flush_log(lines)
    rc = p.wait()
    out = "\n".join(lines)
    log_lines.append(f"$ {cmd}\n{out}\n[exit {rc}]")
    flush_log()
    return rc, out


sh("nvidia-smi || true")
sh("free -b || true")

# ── 1. Rust toolchain (minimal profile) ──────────────────────────────────────
sh("curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal "
   "--default-toolchain stable")
CARGO = os.path.expanduser("~/.cargo/bin/cargo")
sh(f"{CARGO} --version")

# ── 2. Write the crate ───────────────────────────────────────────────────────
os.makedirs(os.path.join(WORK, "src"), exist_ok=True)
with open(os.path.join(WORK, "Cargo.toml"), "w") as f:
    f.write("""[package]
name = "t4_ascent"
version = "0.1.0"
edition = "2021"

[dependencies]
cudarc = { version = "0.19", default-features = false, features = [
    "std", "driver", "nvrtc", "cublas", "cuda-12010", "fallback-dynamic-loading",
] }

[profile.release]
opt-level = 3
""")

# The verified engine, embedded verbatim (byte-identical to src/main.rs).
MAIN_RS = r'''__MAIN_RS__'''

# The decode table: `id hexbytes` per line, exported from the BPE artifact whose
# fingerprint equals the shard header's. Embedded so the kernel needs no extra
# dataset and cannot silently pair a table with the wrong shard.
VOCAB_TXT = r'''__VOCAB_TXT__'''

with open(os.path.join(WORK, "src", "main.rs"), "w", encoding="utf-8",
          newline="\n") as f:
    f.write(MAIN_RS)
os.makedirs(os.path.join(WORK, "data"), exist_ok=True)
VOCAB_PATH = os.path.join(WORK, "data", "atlas_vocab.txt")
with open(VOCAB_PATH, "w", encoding="utf-8", newline="\n") as f:
    f.write(VOCAB_TXT)
print(f"EMBED main_rs_bytes={len(MAIN_RS)} vocab_bytes={len(VOCAB_TXT)}")
log_lines.append(f"EMBED main_rs_bytes={len(MAIN_RS)} vocab_bytes={len(VOCAB_TXT)}")

# ── 3. Build ─────────────────────────────────────────────────────────────────
import time as _time
_t0 = _time.time()
rc, _ = sh(f"cd {WORK} && {CARGO} build --release 2>&1")
print(f"BUILD_SECS {int(_time.time() - _t0)}")
if rc != 0:
    print("FIRSTWORD_BUILD_FAILED")
    flush_log()
    raise SystemExit(1)

# ── 4. Locate the fuel ───────────────────────────────────────────────────────
def walk_under(root, pred):
    hits = []
    for r, _d, fs in os.walk(root):
        for fn in fs:
            try:
                if pred(fn, os.path.join(r, fn)):
                    hits.append(os.path.join(r, fn))
            except OSError:
                pass
    return hits


def find_shard():
    p = os.environ.get("ATLAS_SHARD", "")
    if p and os.path.exists(p):
        return p
    hits = walk_under("/kaggle/input", lambda fn, _p: fn == "wikitext103.shard.bin")
    if not hits:
        hits = walk_under("/kaggle/input", lambda fn, _p: fn.endswith(".shard.bin"))
    return max(hits, key=os.path.getsize) if hits else None


def is_real_ckpt(path):
    """An ATLASCKPT1 file starts with its magic. A same-named file that is not one
    (a stub, a truncation, an unrelated artifact) must be treated as ABSENT — not
    handed to the loader to fail on, and above all not mistaken for weights."""
    try:
        with open(path, "rb") as fh:
            return fh.read(12) == b"ATLASGPCKPT1"
    except OSError:
        return False


def find_ckpt():
    p = os.environ.get("ATLAS_CKPT", "")
    if p and os.path.exists(p) and is_real_ckpt(p):
        return p
    hits = [h for h in walk_under("/kaggle/input",
                                  lambda fn, _p: fn == "atlas_ckpt.bin")
            if is_real_ckpt(h)]
    if not hits:
        print("CKPT_ABSENT_OR_NOT_ATLASCKPT1 — the run will report PLUMBING ONLY")
        return None
    return max(hits, key=os.path.getsize)


shard = find_shard()
ckpt = find_ckpt()
print("SHARD_PATH", shard)
print("CKPT_PATH", ckpt)
log_lines.append(f"SHARD_PATH {shard}")
log_lines.append(f"CKPT_PATH {ckpt}")
if not shard:
    print("FIRSTWORD_NO_SHARD")
    flush_log()
    raise SystemExit(1)

# The shard header carries the tokenizer fingerprint it was packed with; print it
# so the log is self-evidencing about which vocabulary the ids belong to.
try:
    import struct
    with open(shard, "rb") as fh:
        head = fh.read(80)
    flen = struct.unpack_from("<Q", head, 24)[0]
    fp = head[32:32 + flen].decode("ascii", "replace")
    print(f"SHARD_FINGERPRINT {fp} EXPECTED {EXPECTED_FP} MATCH {fp == EXPECTED_FP}")
    log_lines.append(f"SHARD_FINGERPRINT {fp} MATCH {fp == EXPECTED_FP}")
except Exception as e:
    print(f"SHARD_FINGERPRINT_UNREADABLE {e}")

# ── 5. Generate ──────────────────────────────────────────────────────────────
os.environ["ATLAS_GENERATE"] = "1"
os.environ["ATLAS_SHARD"] = shard
os.environ["ATLAS_VOCAB"] = VOCAB_PATH
if ckpt:
    os.environ["ATLAS_CKPT"] = ckpt
os.environ.setdefault("ATLAS_PROMPT_TOKENS", "128")
os.environ.setdefault("ATLAS_GEN_TOKENS", "96")
os.environ.setdefault("ATLAS_TEMPERATURE", "0.9")
os.environ.setdefault("ATLAS_TOP_P", "0.95")
os.environ.setdefault("ATLAS_SEED", "20261013")
print("GENERATE_ENV", json.dumps({k: os.environ[k] for k in (
    "ATLAS_PROMPT_TOKENS", "ATLAS_GEN_TOKENS", "ATLAS_TEMPERATURE",
    "ATLAS_TOP_P", "ATLAS_SEED")}))

rc, out = sh_run(f"cd {WORK} && ./target/release/t4_ascent", flush_every=10)

# ── 6. Verdict ───────────────────────────────────────────────────────────────
prov = [ln for ln in out.splitlines() if ln.startswith("GENERATE provenance")]
first = [ln for ln in out.splitlines() if ln.startswith("FIRST_WORD:")]
print("=" * 78)
for ln in prov + first:
    print(ln)
print("=" * 78)
with open(os.path.join(OUTDIR, "firstword.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(prov + first) + "\n")
plumbing = bool(prov) and "PLUMBING" in prov[0]
verdict = ("FIRSTWORD_PLUMBING_ONLY" if plumbing
           else "FIRSTWORD_REAL" if (ckpt and first) else "FIRSTWORD_NO_OUTPUT")
print("VERDICT", verdict)
flush_log()
if rc != 0:
    raise SystemExit(1)



