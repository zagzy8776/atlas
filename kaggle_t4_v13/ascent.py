"""Atlas ASCENT — Kaggle T4 edition (v12: RESUME ONTO THE EXPANDED CORPUS).

v11.1 verdict history (same engine, different slug per generation):
  v2 smoke  — B=32 accumulation correct (val ahead of B=1 at equal steps) but
              G3 FAIL: 23,114 ms/step = 353 tok/s, only 4.6x. ATLAS_PROFILE
              probe attributed ~96% of window time to the two fused attention
              kernels (bwd 605 ms/window: per-thread sc[256]/da[256] local
              arrays + ~50M atomicAdds onto ~130K addresses; fwd 85 ms).
  v3 probe  — attention rewritten as tiled atomic-free kernels (scores /
              softmax / da / dotsum / dq / dkdv) with the original serial
              reduction orders preserved. XRAY + GRADCHECK green, LOSS_PARITY
              diff=0.000000, grad_norm and loss identical to the fused path.
              1,974 ms/step = 4,134 tok/s = 55x the B=1 baseline. G3 PASS.
  v4        — REAL SESSION on the 59.6M-token corpus: val 9.680 -> 3.146 at
              step 16000 (ppl ~23) when the 12-h wall stopped it gracefully.
              Corpus was again the binding constraint (2.24 epochs in, val
              flattening ~3.15 with LR barely decayed).
  v12 (this)— RESUME from the v4 ckpt (step 16000, weights + BOTH moments)
              onto the ~106M-token domain_v12 corpus (more code languages,
              wider science/behaviour scans). Shard change is DELIBERATE:
              ATLAS_ALLOW_SHARD_CHANGE=1 (the ntok seal refuses it silently
              otherwise); the epoch walk restarts on the new shard and the
              global step / LR schedule continue uninterrupted.

Runs the GPU-native Atlas training engine end-to-end on a real T4 and reports the
three numbers the operator asked for: VRAM, time-per-step, and a CPU-vs-GPU loss
parity check.

Pipeline:
  1. Install a minimal Rust toolchain.
  2. Write the t4_ascent crate (main.rs is embedded verbatim below).
  3. Build with cudarc dynamic-loading (no CUDA libs needed at build time).
  4. Attach the atlas-domain-v12 dataset + the v4 ckpt (kernel output), run the
     gates, train, persist the log.

The engine ports src/train/backprop.rs to CUDA: RMSNorm -> RoPE -> causal
attention (final-query only) -> SwiGLU FFN -> residual, all-position cross-entropy,
AdamW (b2=0.98, decoupled wd). GEMMs via cuBLAS; pointwise/reduction via NVRTC
kernels compiled at runtime.
"""
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time

WORK = os.path.expanduser("~/t4_ascent")
LOG = "/kaggle/working/ascent_output.txt"

log_lines = []


def sh(cmd, timeout=3600):
    print(f"[cmd] {cmd}", flush=True)
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    print(r.stdout[-8000:])
    print(r.stderr[-4000:], flush=True)
    log_lines.append(f"$ {cmd}\n{r.stdout}\n{r.stderr}\n[exit {r.returncode}]")
    return r.returncode, r.stdout


def _flush_log(live_lines):
    """Write the log so far, including a long run's live lines, to disk."""
    try:
        with open(LOG, "w") as f:
            f.write("\n".join(log_lines + live_lines))
    except Exception as e:
        print(f"LOG_FLUSH_FAIL {e}")


def sh_run(cmd, flush_every=25):
    """Run a LONG job (the endurance run) streaming its output.

    Two failure modes this exists to prevent:
      * `subprocess.run(timeout=...)` KILLS the process when the wall-clock budget
        is exceeded. v11 died exactly this way at 3600 s with ~4000 good steps and a
        checkpoint on disk — and because the output lived only inside a pipe, the
        entire training curve was lost with it. The engine's own ATLAS_MAX_MINUTES
        is the only stop condition; Kaggle's session limit is the outer bound.
      * A log that is only written at the END is a log you lose when the session
        dies. Every line here goes to stdout immediately (so it is visible live) and
        the accumulated log is rewritten to disk every `flush_every` lines.
    """
    print(f"[cmd] {cmd}", flush=True)
    p = subprocess.Popen(
        cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, bufsize=1,
    )
    lines = []
    for line in p.stdout:
        line = line.rstrip("\n")
        print(line, flush=True)
        lines.append(line)
        if flush_every and len(lines) % flush_every == 0:
            _flush_log(lines)
    rc = p.wait()
    out = "\n".join(lines)
    log_lines.append(f"$ {cmd}\n{out}\n[exit {rc}]")
    _flush_log([])
    return rc, out


# ── Session parameters ───────────────────────────────────────────────────────
# A run is defined by DATA, not by editing this script. If an `atlas_session.json`
# is visible under /kaggle/input its keys are merged into os.environ (an explicit
# env var still wins), so ONE kernel slug can play every role — smoke, resume
# gate, 3-epoch generalization, long haul — with no code fork, and every run
# prints the parameters it actually ran with.
# Precedence: explicit env  >  session file  >  the defaults in this script.
SESSION_KEYS = (
    "ATLAS_SHARD", "ATLAS_STEPS", "ATLAS_TOTAL", "ATLAS_MAX_MINUTES", "ATLAS_LR",
    "ATLAS_WARMUP", "ATLAS_VAL_EVERY", "ATLAS_VAL_SEGS", "ATLAS_CKPT_EVERY",
    "ATLAS_LOG_EVERY", "ATLAS_SEED", "ATLAS_RESUME", "ATLAS_MOMENT_CONTROL",
    "ATLAS_HB_EVERY", "ATLAS_HB_DATASET", "ATLAS_HB_CHUNK", "ATLAS_HB_MAX",
    "ATLAS_BATCH", "ATLAS_PROFILE", "ATLAS_ALLOW_SHARD_CHANGE",
)
_session = {}
for _r, _d, _fs in os.walk("/kaggle/input"):
    if "atlas_session.json" in _fs:
        _sp = os.path.join(_r, "atlas_session.json")
        try:
            with open(_sp, encoding="utf-8") as _fh:
                _session = json.load(_fh)
            print(f"SESSION_FILE {_sp}")
        except Exception as _e:
            print(f"SESSION_PARSE_FAIL {_sp}: {_e}")
        break
for _k in SESSION_KEYS:
    if _k in _session and not os.environ.get(_k):
        os.environ[_k] = str(_session[_k])
ACTIVE = json.dumps({k: os.environ[k] for k in SESSION_KEYS if os.environ.get(k)})
print("SESSION_PARAMS", ACTIVE)
log_lines.append("SESSION_PARAMS " + ACTIVE)


# ── The Heartbeat: micro-telemetry from inside a RUNNING session ──────────────
# A long run whose only evidence arrives at COMPLETE is a run observed in the past
# tense: if the loss diverges at step 3,000 the operator learns it eight hours
# later, quota already spent. This publishes the live curve by versioning a tiny
# dataset from INSIDE the kernel, every ATLAS_HB_EVERY steps.
#
# Three rules, each one earned:
#   * CUMULATIVE payload — one JSONL that only ever grows, so a single download
#     always yields the WHOLE curve and the host never reconstructs history.
#   * BEST EFFORT — every exception is swallowed and recorded. A heartbeat that
#     can stop the heart is not telemetry: nothing here may kill the run.
#   * CREDENTIALS ARE OPTIONAL AND THE RUN KNOWS IT — Kaggle Secrets first (clean,
#     native), a mounted kaggle.json second (script kernels are not guaranteed a
#     secrets client). If neither resolves, the run proceeds fully instrumented
#     except for the pulse — exactly the state Phase C was in.
HB_DIR = "/kaggle/working/hb"
HB_JSON = os.path.join(HB_DIR, "atlas_metrics.jsonl")
HB_STATUS = os.path.join(HB_DIR, "atlas_hb_status.txt")
# A credential may arrive as any of these, mounted read-only from a private dataset.
HB_TOKEN_FILES = ("access_token", "kaggle.json", "kaggle_token")
# Where a mounted credential is looked for. Overridable so the fallback path can be
# exercised by an offline test instead of only by a live kernel.
HB_INPUT = os.environ.get("ATLAS_HB_INPUT_ROOT", "/kaggle/input")
HB_EVERY = int(os.environ.get("ATLAS_HB_EVERY", "0"))     # 0 disables the pulse
HB_DATASET = os.environ.get("ATLAS_HB_DATASET", "")
HB_CHUNK = os.environ.get("ATLAS_HB_CHUNK", "0")
HB_MAX = int(os.environ.get("ATLAS_HB_MAX", "24"))
HB_PERIOD = int(os.environ.get("ATLAS_HB_PERIOD", "60"))  # seconds between checks
HB_STOP = threading.Event()

_STEP_RE = re.compile(
    r"^step (\d+) epoch (\d+) loss ([-\w.+]+) lr ([-\w.+]+) "
    r"grad_norm ([-\w.+]+) ms (\d+) vram_mb (\d+) elapsed_min (\d+)$")
_VAL_RE = re.compile(r"^val step (\d+) loss ([-\w.+]+)$")


def hb_log_line(msg):
    """Status travels INSIDE the published dataset, so pulse health is visible
    from the same download as the curve — no second channel to trust."""
    try:
        os.makedirs(HB_DIR, exist_ok=True)
        with open(HB_STATUS, "a", encoding="utf-8") as fh:
            fh.write(msg + "\n")
    except Exception:
        pass
    print("HB " + msg, flush=True)


def hb_creds():
    """Return (env-for-the-kaggle-CLI, source). Never raises.

    Delivery, in order of preference:
      1. Kaggle Secret `KAGGLE_API_TOKEN` — clean and native, but Secrets are
         attached in the notebook UI and a CLI-pushed script kernel has none:
         `get_secret` then raises ConnectionError against a service that was never
         started. MEASURED, not assumed (probe run, 23:15: `no module
         (ConnectionError)`, `NO_CREDS`).
      2. A credential FILE mounted read-only from a private dataset (`access_token`,
         `kaggle.json` or `kaggle_token` anywhere under /kaggle/input) — the path
         that needs no UI action at all.
      3. An explicit ATLAS_HB_TOKEN.

    The token is new-style (prefix KGAT_), so it is passed BOTH as KAGGLE_API_TOKEN
    and written to ~/.kaggle/kaggle.json, and hb_ensure_cli upgrades the client:
    the stock image ships kaggle 2.0.2, which predates this token format.
    """
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    why, tok, src = [], "", None
    try:
        from kaggle_secrets import UserSecretsClient
        t = UserSecretsClient().get_secret("KAGGLE_API_TOKEN")
        if t and t.strip():
            tok, src = t.strip(), "secret"
        else:
            why.append("secret-empty")
    except Exception as e:
        why.append(f"secret unavailable ({type(e).__name__})")
    if not tok:
        for root, _d, files in os.walk(HB_INPUT):
            for fn in HB_TOKEN_FILES:
                if fn not in files:
                    continue
                try:
                    raw = open(os.path.join(root, fn), encoding="utf-8").read().strip()
                    if raw.startswith("{"):
                        d = json.loads(raw)
                        raw = (d.get("key") or d.get("access_token")
                               or d.get("token") or "").strip()
                    if raw:
                        tok, src = raw, f"{fn} from /kaggle/input"
                        break
                    why.append(f"{fn}-empty")
                except Exception as e2:
                    why.append(f"{fn}-unreadable({type(e2).__name__})")
            if tok:
                break
    if not tok:
        tok = (os.environ.get("ATLAS_HB_TOKEN") or "").strip()
        if tok:
            src = "ATLAS_HB_TOKEN"
    if not tok:
        return None, "no-credential (" + "; ".join(why) + ")"
    env["KAGGLE_API_TOKEN"] = tok
    try:
        d = os.path.expanduser("~/.kaggle")
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "kaggle.json"), "w", encoding="utf-8") as fh:
            json.dump({"username": os.environ.get("KAGGLE_USERNAME", ""),
                       "key": tok}, fh)
    except Exception:
        pass
    return env, src


def hb_ensure_cli(env):
    """The stock Kaggle image ships kaggle 2.0.2, which cannot present a new-style
    KGAT_ token. Upgrade once, best effort, and SAY what happened either way — a
    silent old client would fail every pulse with an auth error and look like a
    network problem."""
    def version():
        try:
            r = subprocess.run(["kaggle", "--version"], capture_output=True,
                               text=True, env=env, timeout=180)
            m = re.search(r"(\d+)\.(\d+)\.(\d+)",
                          (r.stdout or "") + (r.stderr or ""))
            return tuple(int(x) for x in m.groups()) if m else (0, 0, 0)
        except Exception:
            return (0, 0, 0)

    v = version()
    pretty = ".".join(str(x) for x in v)
    if v >= (2, 2, 0):
        hb_log_line(f"CLI {pretty} is modern enough for a KGAT_ token")
        return True
    hb_log_line(f"CLI {pretty} predates the KGAT_ token format — upgrading")
    try:
        r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--upgrade",
                            "--disable-pip-version-check", "kaggle"],
                           capture_output=True, text=True, env=env, timeout=900)
        if r.returncode != 0:
            hb_log_line(f"CLI upgrade FAILED rc={r.returncode}: "
                        f"{(r.stderr or '').strip()[-160:]}")
            return False
    except Exception as e:
        hb_log_line(f"CLI upgrade FAILED {type(e).__name__}: {str(e)[:120]}")
        return False
    v = version()
    hb_log_line("CLI now " + ".".join(str(x) for x in v))
    return v >= (2, 2, 0)


def hb_parse(lines, seen, records):
    """Fold new training-log lines into metric records. Pure, so it can be graded
    against a fixture instead of only against a live GPU."""
    for ln in lines[seen:]:
        m = _STEP_RE.match(ln.strip())
        if m:
            records.append({"k": "train", "step": int(m.group(1)),
                            "epoch": int(m.group(2)), "loss": float(m.group(3)),
                            "lr": float(m.group(4)), "gn": float(m.group(5)),
                            "ms": int(m.group(6)), "vram_mb": int(m.group(7)),
                            "elapsed_min": int(m.group(8)), "chunk": HB_CHUNK})
            continue
        m = _VAL_RE.match(ln.strip())
        if m:
            records.append({"k": "val", "step": int(m.group(1)),
                            "loss": float(m.group(2)), "chunk": HB_CHUNK})
    return len(lines)


def hb_write(records):
    os.makedirs(HB_DIR, exist_ok=True)
    with open(HB_JSON, "w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec) + "\n")


def hb_publish(env, step, n):
    """Version the cumulative metrics dataset. Best effort, bounded, quiet.

    No `-q`: the flag's availability varies across CLI versions and the stock image
    is old enough that a rejected flag would read as a publish failure."""
    r = subprocess.run(
        ["kaggle", "datasets", "version", "-p", HB_DIR,
         "-m", f"chunk {HB_CHUNK} step {step} pulse {n}"],
        capture_output=True, text=True, env=env, timeout=420)
    msg = ((r.stdout or "") + (r.stderr or "")).strip().replace("\n", " ")[:200]
    hb_log_line(f"pulse {n} step {step} rc={r.returncode} {msg}")
    return r.returncode == 0


def hb_loop(log_path):
    env, source = hb_creds()
    hb_log_line(f"STARTED every={HB_EVERY} max={HB_MAX} dataset={HB_DATASET!r} "
                f"creds={source}")
    if HB_EVERY <= 0 or not HB_DATASET:
        hb_log_line("DISABLED (no ATLAS_HB_EVERY or ATLAS_HB_DATASET)")
        return
    if env is None:
        hb_log_line("NO_CREDS — the curve stays on the session disk; training is "
                    "unaffected")
        return
    try:
        os.makedirs(HB_DIR, exist_ok=True)
        with open(os.path.join(HB_DIR, "dataset-metadata.json"), "w",
                  encoding="utf-8") as fh:
            json.dump({"title": "Atlas T4 Heartbeat", "id": HB_DATASET,
                       "licenses": [{"name": "CC0-1.0"}]}, fh)
    except Exception as e:
        hb_log_line(f"DIR_FAIL {type(e).__name__}: {e}")
        return

    # A KGAT_ token and a 2.0.2 client cannot talk to each other; fix that before
    # the first pulse rather than misreading the resulting 401 as a network fault.
    try:
        hb_ensure_cli(env)
    except Exception as e:
        hb_log_line(f"CLI_CHECK_FAIL {type(e).__name__}: {str(e)[:120]}")

    records, seen, last_pub, n = [], 0, -1, 0
    while not HB_STOP.wait(HB_PERIOD):
        try:
            with open(log_path, encoding="utf-8", errors="replace") as fh:
                lines = fh.read().splitlines()
        except Exception:
            continue
        # _flush_log REWRITES the log, so track a LINE COUNT rather than a byte
        # offset: the file only grows in content, so the count is stable and a
        # rewrite is indistinguishable from an append.
        if len(lines) < seen:
            seen, records = 0, []
        try:
            seen = hb_parse(lines, seen, records)
            hb_write(records)
        except Exception as e:
            hb_log_line(f"PARSE_FAIL {type(e).__name__}: {e}")
            continue
        if not records or n >= HB_MAX:
            continue
        cur = records[-1]["step"]
        if cur - last_pub < HB_EVERY:
            continue
        last_pub = cur
        n += 1
        try:
            hb_publish(env, cur, n)
        except Exception as e:
            hb_log_line(f"PUBLISH_FAIL pulse {n} {type(e).__name__}: {str(e)[:120]}")
    hb_log_line("STOPPED")


def start_heartbeat(log_path):
    if HB_EVERY <= 0:
        print("HB_DISABLED (ATLAS_HB_EVERY unset)")
        return
    t = threading.Thread(target=hb_loop, args=(log_path,), daemon=True,
                         name="atlas-heartbeat")
    t.start()
    print(f"HB_STARTED thread={t.name} every={HB_EVERY} dataset={HB_DATASET}")


def hb_final(log_path):
    """One last pulse so the published curve ends where the RUN ended, not at the
    last multiple of HB_EVERY. Called after HB_STOP is set, so it cannot race the
    worker thread's write of the same file."""
    if HB_EVERY <= 0 or not HB_DATASET:
        return
    env, source = hb_creds()
    if env is None:
        hb_log_line(f"FINAL_SKIPPED ({source})")
        return
    try:
        with open(log_path, encoding="utf-8", errors="replace") as fh:
            lines = fh.read().splitlines()
        records = []
        hb_parse(lines, 0, records)
        hb_write(records)
        last = records[-1]["step"] if records else 0
        hb_publish(env, last, "final")
        hb_log_line(f"FINAL records={len(records)} last_step={last}")
    except Exception as e:
        hb_log_line(f"FINAL_FAIL {type(e).__name__}: {str(e)[:120]}")


# ── 0. Environment baseline ──────────────────────────────────────────────────
sh("nvidia-smi")
sh("free -b")

# ── 1. Rust toolchain (minimal profile) ──────────────────────────────────────
sh("curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain stable")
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

# The verified engine, embedded verbatim.
MAIN_RS = r'''// t4_ascent — PHASE 5.1: THE T4 ASCENT.
//
// GPU-native port of Atlas training math. Faithful reproduction of
// src/train/backprop.rs (forward_core + backward) + AdamW (β2=0.98), on one T4.
// GEMMs via cuBLAS; pointwise/reduction work via NVRTC kernels compiled at
// runtime. No CUDA libs needed at build time (dynamic loading) — same
// deployment shape as the certified gpu_probe handshake.
//
// The smoke test runs the SAME batch through (1) a scalar CPU reference
// (bit-faithful to backprop.rs) and (2) the GPU path, then compares losses.
// Target: GPU loss mirrors CPU loss to ~1e-4. Then it times GPU steps.

use cudarc::cublas::safe::{Gemm, GemmConfig};
use cudarc::driver::{CudaContext, CudaStream, LaunchConfig, PushKernelArg};
use std::sync::Arc;

const D: usize = 512;
const H: usize = 2048;
const LAYERS: usize = 12;
const HEADS: usize = 8;
const HD: usize = D / HEADS;
const VOCAB: usize = 16000;
const SEQ: usize = 256; // chunk size; context = SEQ-1, target = last token

// ── Deterministic init (mirrors TransformerWeights::new; seed = xorshift) ─────
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn unit(&mut self) -> f32 {
        // [0,1) with 24 bits of entropy — enough for init.
        ((self.next() >> 40) as f32) / (1u64 << 24) as f32
    }
}

/// One parameter tensor: name (for reporting), host storage, device mirror.
/// The device slice only exists after `upload_all` (context must exist first),
/// so init stays deterministic and the binary can build without CUDA present.
struct Tensor {
    name: &'static str,
    host: Vec<f32>,
    dev: Option<cudarc::driver::CudaSlice<f32>>,
}

fn init_model(seed: u64) -> (Vec<Tensor>, Vec<(usize, usize)>) {
    // Returns tensors + per-tensor (out_dim, in_dim) GEMM meta, in the exact
    // order of backprop::param_tensors().
    let mut rng = Rng(seed ^ 0x9e37_79b9_7f4a_7c15);
    let scale = (2.0f32 / D as f32).sqrt() * 0.02;
    let residual_scale = scale / (LAYERS as f32).sqrt().max(1.0);
    let mut tensors: Vec<Tensor> = Vec::new();
    let mut meta: Vec<(usize, usize)> = Vec::new();
    let mut push = |name: &'static str, len: usize, s: f32, one: bool, out_in: (usize, usize)| {
        let host: Vec<f32> = if one {
            vec![1.0; len]
        } else {
            (0..len).map(|_| rng.unit() * 2.0 * s - s).collect()
        };
        tensors.push(Tensor { name, host, dev: None });
        meta.push(out_in);
    };
    push("token_embeddings", VOCAB * D, scale, false, (VOCAB, D));
    for _ in 0..LAYERS {
        push("rms1_weight", D, 0.0, true, (D, D));
        push("rms2_weight", D, 0.0, true, (D, D));
        push("wq", D * D, scale, false, (D, D));
        push("wk", D * D, scale, false, (D, D));
        push("wv", D * D, scale, false, (D, D));
        push("wo", D * D, residual_scale, false, (D, D));
        push("w1", D * H, scale, false, (H, D));
        push("w3", D * H, scale, false, (H, D));
        push("w2", H * D, residual_scale, false, (D, H));
    }
    push("rms_final_weight", D, 0.0, true, (D, D));
    push("output_proj", VOCAB * D, scale, false, (VOCAB, D));
    (tensors, meta)
}

// ── Shard loader (ATLASSHD v1: magic, version, header_len, bincode meta, pad,
// payload of u32 LE token ids). We don't need bincode — we read the fields we
// need by offset and take the payload after the 64-byte alignment.
fn load_shard_tokens(path: &str) -> std::io::Result<Vec<u32>> {
    let buf = std::fs::read(path)?;
    if buf.len() < 16 || &buf[0..8] != b"ATLASSHD" {
        return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "not an ATLASSHD v1 shard"));
    }
    let header_len = u32::from_le_bytes([buf[12], buf[13], buf[14], buf[15]]) as usize;
    let payload = (16 + header_len + 63) / 64 * 64;
    let mut tokens = Vec::with_capacity((buf.len().saturating_sub(payload)) / 4);
    for c in buf[payload..].chunks_exact(4) {
        tokens.push(u32::from_le_bytes([c[0], c[1], c[2], c[3]]));
    }
    Ok(tokens)
}

// ── CUDA kernels (NVRTC, compiled at runtime) ────────────────────────────────
// Math mirrors src/train/backprop.rs exactly:
//   RMSNorm (eps=1e-6, no mean subtraction), RoPE (1/10000^(2i/hd)),
//   causal softmax with branch-free exp2 trick, SwiGLU = g·sig(g)·u,
//   AdamW with bias correction + decoupled wd (non-finite grads skipped).
const KERNELS: &str = r#"
extern "C" __global__ void rmsnorm_fwd(const float* x, const float* w, float* y, int rows, int d) {
    int r = blockIdx.x; if (r >= rows) return;
    const float* xr = x + (long)r * d; float* yr = y + (long)r * d;
    float sum = 0.0f;
    for (int j = threadIdx.x; j < d; j += blockDim.x) sum += xr[j] * xr[j];
    __shared__ float red[256];
    red[threadIdx.x] = sum; __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s];
        __syncthreads();
    }
    float inv = 1.0f / sqrtf(red[0] / (float)d + 1e-6f);
    for (int j = threadIdx.x; j < d; j += blockDim.x) yr[j] = xr[j] * inv * w[j];
}

// dw accumulation uses atomics: reduction order differs from CPU (float
// non-associativity) — expected, and the smoke gate tolerates ~1e-4.
extern "C" __global__ void rmsnorm_bwd(const float* x, const float* w, const float* y,
                                       const float* dy, float* dw, float* dx, int rows, int d) {
    int r = blockIdx.x; if (r >= rows) return;
    const float* xr = x + (long)r * d; const float* yr = y + (long)r * d;
    const float* dyr = dy + (long)r * d; float* dxr = dx + (long)r * d;
    float sq = 0.0f, c = 0.0f;
    for (int j = threadIdx.x; j < d; j += blockDim.x) { sq += xr[j] * xr[j]; c += dyr[j] * yr[j]; }
    __shared__ float red[256], redc[256];
    red[threadIdx.x] = sq; redc[threadIdx.x] = c; __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) { red[threadIdx.x] += red[threadIdx.x + s]; redc[threadIdx.x] += redc[threadIdx.x + s]; }
        __syncthreads();
    }
    float inv = 1.0f / sqrtf(red[0] / (float)d + 1e-6f);
    float cc = redc[0];
    for (int j = threadIdx.x; j < d; j += blockDim.x) {
        atomicAdd(&dw[j], dyr[j] * xr[j] * inv);
        dxr[j] = inv * w[j] * dyr[j] - cc * inv * inv * xr[j] / (float)d;
    }
}

extern "C" __global__ void rope_fwd(float* v, int rows, int d, int nh, int hd) {
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    long total = (long)rows * nh * (hd / 2);
    if (idx >= total) return;
    int half = hd / 2;
    int p = (int)(idx % half); idx /= half;
    int head = (int)(idx % nh); int row = (int)(idx / nh);
    long off = ((long)row * d + (long)head * hd) + p;
    float freq = 1.0f / powf(10000.0f, 2.0f * (float)p / (float)hd);
    float ang = (float)row * freq;
    float sn = sinf(ang), cs = cosf(ang);
    float a = v[off], b = v[off + half];
    v[off] = a * cs - b * sn;
    v[off + half] = a * sn + b * cs;
}

extern "C" __global__ void rope_bwd(float* dv, int rows, int d, int nh, int hd) {
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    long total = (long)rows * nh * (hd / 2);
    if (idx >= total) return;
    int half = hd / 2;
    int p = (int)(idx % half); idx /= half;
    int head = (int)(idx % nh); int row = (int)(idx / nh);
    long off = ((long)row * d + (long)head * hd) + p;
    float freq = 1.0f / powf(10000.0f, 2.0f * (float)p / (float)hd);
    float ang = (float)row * freq;
    float sn = sinf(ang), cs = cosf(ang);
    // Backward of a rotation is its transpose (negate the angle).
    float a = dv[off], b = dv[off + half];
    dv[off] = a * cs + b * sn;
    dv[off + half] = -a * sn + b * cs;
}
"#;

const KERNELS2: &str = r#"
// Tiled causal attention. The fused one-thread-per-(row,head) kernels spent ~96%
// of step time in two local-memory/latency pathologies: per-thread sc[256]/da[256]
// arrays spilled to local memory, and attn_bwd issued ~50M atomicAdds onto ~130K
// dk/dv addresses (256-way serialized collisions). This split keeps every
// deterministic reduction in its original ascending order (bit-identical forward,
// identical per-element addition sequences for dq; dk/dv move from nondeterministic
// atomic order to deterministic ascending-i), uses register accumulation with one
// final store, and never holds a per-thread array.
//
// Scratch layout everywhere: ((hh * rows + i) * rows + j).

// Scaled scores q[i]·k[j]·inv_sqrt_hd for j<=i, one thread per (i,j,hh).
extern "C" __global__ void attn_scores(const float* q, const float* k, float* scr,
                                       int rows, int d, int nh, int hd, float inv_sqrt_hd) {
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    long total = (long)nh * rows * rows;
    if (idx >= total) return;
    int j = (int)(idx % rows); idx /= rows;
    int i = (int)(idx % rows); int hh = (int)(idx / rows);
    if (j > i) return;
    long qi = (long)i * d + (long)hh * hd;
    long kj = (long)j * d + (long)hh * hd;
    float s = 0.0f;
    for (int t = 0; t < hd; t++) s += q[qi + t] * k[kj + t];
    scr[((long)hh * rows + i) * rows + j] = s * inv_sqrt_hd;
}

// attn[i] = softmax(sc[i])·v. Block = (row i, head hh). Thread 0 replays the exact
// serial max/sum of the fused kernel; hd threads then accumulate the v-weighted sum
// per output dim in the same ascending-j order (exp2f is recomputed, not stored —
// same input bits, same output bits).
extern "C" __global__ void attn_softmax_fwd(const float* scr, const float* v, float* attn,
                                            int rows, int d, int nh, int hd) {
    int i = blockIdx.x % rows; int hh = blockIdx.x / rows;
    long base = ((long)hh * rows + i) * rows;
    __shared__ float red[2];
    if (threadIdx.x == 0) {
        float mx = -1e30f;
        for (int j = 0; j <= i; j++) { float s = scr[base + j]; if (s > mx) mx = s; }
        float sum = 0.0f;
        for (int j = 0; j <= i; j++) sum += exp2f((scr[base + j] - mx) * 1.4426950f);
        red[0] = mx; red[1] = sum;
    }
    __syncthreads();
    float mx = red[0], sum = red[1];
    int t = threadIdx.x;
    if (t < hd) {
        long oi = (long)i * d + (long)hh * hd;
        float acc = 0.0f;
        for (int j = 0; j <= i; j++)
            acc += exp2f((scr[base + j] - mx) * 1.4426950f) * v[(long)j * d + (long)hh * hd + t];
        attn[oi + t] = acc / sum;
    }
}

// Backward prep: overwrite the scores scratch with p = softmax(sc) (same serial
// max/sum order as the fused backward's normalization).
extern "C" __global__ void attn_softmax_prep(float* scr, int rows, int nh) {
    int i = blockIdx.x % rows; int hh = blockIdx.x / rows;
    long base = ((long)hh * rows + i) * rows;
    __shared__ float red[2];
    if (threadIdx.x == 0) {
        float mx = -1e30f;
        for (int j = 0; j <= i; j++) { float s = scr[base + j]; if (s > mx) mx = s; }
        float sum = 0.0f;
        for (int j = 0; j <= i; j++) sum += exp2f((scr[base + j] - mx) * 1.4426950f);
        red[0] = mx; red[1] = sum;
    }
    __syncthreads();
    float mx = red[0], sum = red[1];
    int j = threadIdx.x;
    if (j <= i) scr[base + j] = exp2f((scr[base + j] - mx) * 1.4426950f) / sum;
}

// da[i][j] = d_attn[i]·v[j] for j<=i (serial hd dot, same order as fused).
extern "C" __global__ void attn_da(const float* d_attn, const float* v, float* da_scr,
                                   int rows, int d, int nh, int hd) {
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    long total = (long)nh * rows * rows;
    if (idx >= total) return;
    int j = (int)(idx % rows); idx /= rows;
    int i = (int)(idx % rows); int hh = (int)(idx / rows);
    if (j > i) return;
    long qi = (long)i * d + (long)hh * hd;
    long kj = (long)j * d + (long)hh * hd;
    float s = 0.0f;
    for (int t = 0; t < hd; t++) s += d_attn[qi + t] * v[kj + t];
    da_scr[((long)hh * rows + i) * rows + j] = s;
}

// dot[i,hh] = Σ_j p[i,j]·da[i,j]  (ascending j, as in the fused backward).
extern "C" __global__ void attn_dotsum(const float* p_scr, const float* da_scr, float* dot,
                                       int rows, int nh) {
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    long total = (long)nh * rows;
    if (idx >= total) return;
    int i = (int)(idx % rows); int hh = (int)(idx / rows);
    long base = ((long)hh * rows + i) * rows;
    float s = 0.0f;
    for (int j = 0; j <= i; j++) s += p_scr[base + j] * da_scr[base + j];
    dot[(long)hh * rows + i] = s;
}

// dq[i,t] = Σ_j dsc[i,j]·k[j,t] with dsc = p·(da−dot)·inv_sqrt_hd. Register
// accumulation in ascending j — the identical addition sequence the fused kernel
// performed via atomicAdd into a zeroed buffer (single writer per element).
extern "C" __global__ void attn_dq(const float* p_scr, const float* da_scr, const float* dot,
                                   const float* k, float* dq,
                                   int rows, int d, int nh, int hd, float inv_sqrt_hd) {
    int i = blockIdx.x % rows; int hh = blockIdx.x / rows;
    int t = threadIdx.x;
    if (t >= hd) return;
    long qi = (long)i * d + (long)hh * hd;
    long pbase = ((long)hh * rows + i) * rows;
    float d_row = dot[(long)hh * rows + i];
    float acc = 0.0f;
    for (int j = 0; j <= i; j++) {
        float dsc = p_scr[pbase + j] * (da_scr[pbase + j] - d_row) * inv_sqrt_hd;
        acc += dsc * k[(long)j * d + (long)hh * hd + t];
    }
    dq[qi + t] = acc;
}

// dk[j,t] = Σ_{i>=j} dsc[i,j]·q[i,t]; dv[j,t] = Σ_{i>=j} p[i,j]·d_attn[i,t].
// Register accumulation with one final store — removes the atomicAdd storm that
// dominated the old kernel. Reduction order is now i-ascending (the old atomic
// order was nondeterministic anyway).
extern "C" __global__ void attn_dkdv(const float* p_scr, const float* da_scr, const float* dot,
                                     const float* q, const float* d_attn, float* dk, float* dv,
                                     int rows, int d, int nh, int hd, float inv_sqrt_hd) {
    int j = blockIdx.x % rows; int hh = blockIdx.x / rows;
    int t = threadIdx.x;
    if (t >= hd) return;
    long kj = (long)j * d + (long)hh * hd;
    float ak = 0.0f, av = 0.0f;
    for (int i = j; i < rows; i++) {
        long pbase = ((long)hh * rows + i) * rows + j;
        float p = p_scr[pbase];
        float dsc = p * (da_scr[pbase] - dot[(long)hh * rows + i]) * inv_sqrt_hd;
        ak += dsc * q[(long)i * d + (long)hh * hd + t];
        av += p * d_attn[(long)i * d + (long)hh * hd + t];
    }
    dk[kj + t] = ak;
    dv[kj + t] = av;
}
extern "C" __global__ void silu_mul_fwd(const float* g, const float* u, float* out, long n) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float gi = g[i];
    float sig = 1.0f / (1.0f + exp2f(-gi * 1.4426950f));
    out[i] = gi * sig * u[i];
}

// d_g = dg * silu'(g) * u ;  d_u = dg * silu(g)
// silu'(g) = sig(g) * (1 + g*(1-sig(g)))
extern "C" __global__ void silu_mul_bwd(const float* dg, const float* g, const float* u,
                                        float* d_g, float* d_u, long n) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float gi = g[i];
    float sig = 1.0f / (1.0f + exp2f(-gi * 1.4426950f));
    float dgi = dg[i];
    d_g[i] = dgi * (sig * (1.0f + gi * (1.0f - sig))) * u[i];
    d_u[i] = dgi * (gi * sig);
}

// All-position CE: logits[p, v] computed by cuBLAS. Writes loss (unnormalized
// sum) and dlogits = (softmax - onehot)/n. Mirrors backprop.rs lines 1238-1271.
extern "C" __global__ void ce_allpos_bwd(const float* logits, const int* targets, int p, int v,
                                         float n, float* loss_out, float* dlogits) {
    int row = blockIdx.x; if (row >= p) return;
    const float* lg = logits + (long)row * v; float* dgl = dlogits + (long)row * v;
    __shared__ float red[256];
    float mx = -1e30f;
    for (int j = threadIdx.x; j < v; j += blockDim.x) if (lg[j] > mx) mx = lg[j];
    red[threadIdx.x] = mx; __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) red[threadIdx.x] = fmaxf(red[threadIdx.x], red[threadIdx.x + s]);
        __syncthreads();
    }
    mx = red[0];
    float sum = 0.0f;
    for (int j = threadIdx.x; j < v; j += blockDim.x) sum += exp2f((lg[j] - mx) * 1.4426950f);
    red[threadIdx.x] = sum; __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s];
        __syncthreads();
    }
    // NATURAL log of the sum. Dividing logf() by log2(e) (= 1.4426950) scales it by
    // ln(2) => lse = mx + ln(2)*ln(sum) instead of mx + ln(sum). That single missing
    // bracket cost 2.744 nats: the T4 reported 6.242290 where the CPU says 8.986644.
    float lse = mx + logf(red[0]);
    // Row r predicts token r+1 (next-token), mirroring backprop.rs:1249
    // (`let tgt = tokens[p + 1]`). `targets` holds the raw UN-shifted segment.
    int tgt = targets[row + 1];
    if (threadIdx.x == 0) atomicAdd(loss_out, lse - lg[tgt]);
    for (int j = threadIdx.x; j < v; j += blockDim.x)
        dgl[j] = exp2f((lg[j] - lse) * 1.4426950f) / n;
    __syncthreads();
    if (threadIdx.x == 0) dgl[tgt] -= 1.0f / n;
}

extern "C" __global__ void embed_gather(const float* table, const int* ids, float* x, int s, int d) {
    int i = blockIdx.x; if (i >= s) return;
    const float* row = table + (long)ids[i] * d; float* out = x + (long)i * d;
    for (int j = threadIdx.x; j < d; j += blockDim.x) out[j] = row[j];
}

extern "C" __global__ void embed_scatter_bwd(const int* ids, const float* dx, float* dw, int s, int d) {
    int i = blockIdx.x; if (i >= s) return;
    const float* src = dx + (long)i * d; float* row = dw + (long)ids[i] * d;
    for (int j = threadIdx.x; j < d; j += blockDim.x) atomicAdd(&row[j], src[j]);
}

// AdamW over a flat buffer with bias correction. Non-finite grads skipped
// (mirrors optimizer.rs). p/g/m/v same length; c1/c2 = bias-correction terms.
extern "C" __global__ void adamw_step(float* p, const float* g, float* m, float* v,
                                      float lr, float b1, float b2, float eps, float wd,
                                      float c1, float c2, long n) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float gi = g[i];
    if (!isfinite(gi)) return;
    float mi = m[i] = b1 * m[i] + (1.0f - b1) * gi;
    float vi = v[i] = b2 * v[i] + (1.0f - b2) * gi * gi;
    float mh = mi / c1, vh = vi / c2;
    p[i] -= lr * (mh / (sqrtf(vh) + eps) + wd * p[i]);
}

// Global grad-norm reduction: one block per chunk -> partials, then a second
// pass reduces partials to a single scalar.
extern "C" __global__ void sq_partial(const float* g, float* out, long n) {
    extern __shared__ float red[];
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    red[threadIdx.x] = (i < n) ? g[i] * g[i] : 0.0f;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) out[blockIdx.x] = red[0];
}

extern "C" __global__ void reduce_sum(const float* x, float* out, long n) {
    extern __shared__ float red[];
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    red[threadIdx.x] = (i < n) ? x[i] : 0.0f;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) out[blockIdx.x] = red[0];
}

// dst = src (overwrite), dst += src (accumulate), dst *= k, dst = 0.
extern "C" __global__ void vec_copy(float* dst, const float* src, long n) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = src[i];
}
extern "C" __global__ void vec_add(float* dst, const float* src, long n) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}
extern "C" __global__ void vec_scale(float* dst, float k, long n) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] *= k;
}
extern "C" __global__ void vec_zero(float* dst, long n) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = 0.0f;
}
// Global sum-of-squares into out[0] (grid-stride; single atomic per element —
// nondeterministic reduction order, acceptable for a clip-norm scalar).
extern "C" __global__ void sq_acc(const float* g, float* out, long n) {
    for (long i = (long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (long)gridDim.x * blockDim.x) {
        atomicAdd(&out[0], g[i] * g[i]);
    }
}
"#;

// ══════════════════════════════════════════════════════════════════════════════
// CPU scalar reference — bit-faithful port of backprop.rs `forward_core` +
// the Phase Delta all-position head. Used ONLY to cross-check the GPU loss on
// the same weights + same batch. Not a training path.
// ══════════════════════════════════════════════════════════════════════════════

/// exp2_f32 + fast_exp — exact copy of backprop.rs (degree-5 minimax).
fn exp2_f32(x: f32) -> f32 {
    let x = x.clamp(-126.0, 127.0);
    let n = (x + 0.5).floor();
    let f = x - n;
    let p = 1.0
        + f * (0.693_147_2 + f * (0.240_226_5 + f * (0.055_504_11 + f * (0.009_618_129 + f * 0.001_333_355_8))));
    let scale = f32::from_bits((((n as i32) + 127) as u32) << 23);
    p * scale
}
#[inline]
fn fast_exp(x: f32) -> f32 {
    exp2_f32(x * 1.442_695_0)
}

/// out(s×n) = a(s×k) · b(k×n), row-major. b is (k×n).
fn cpu_matmul(a: &[f32], b: &[f32], s: usize, k: usize, n: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; s * n];
    for i in 0..s {
        for l in 0..k {
            let av = a[i * k + l];
            if av == 0.0 { continue; }
            let brow = &b[l * n..(l + 1) * n];
            let orow = &mut out[i * n..(i + 1) * n];
            for j in 0..n { orow[j] += av * brow[j]; }
        }
    }
    out
}

fn cpu_rms(x: &[f32], w: &[f32], rows: usize, d: usize) -> Vec<f32> {
    assert!(x.len() >= rows * d && w.len() >= d, "cpu_rms shape");
    let mut out = vec![0.0f32; rows * d];
    for r in 0..rows {
        let xr = &x[r * d..(r + 1) * d];
        let sq: f32 = xr.iter().map(|&v| v * v).sum();
        let inv = 1.0 / (sq / d as f32 + 1e-6).sqrt();
        for j in 0..d {
            out[r * d + j] = xr[j] * inv * w[j];
        }
    }
    out
}

/// In-place RoPE over q or k (s×D, HEADS heads). Mirrors rope_apply.
fn cpu_rope(v: &mut [f32], s: usize) {
    for i in 0..s {
        for hh in 0..HEADS {
            let st = i * D + hh * HD;
            for p in 0..HD / 2 {
                let freq = 1.0 / 10000f32.powf(2.0 * p as f32 / HD as f32);
                let (sn, cs) = (i as f32 * freq).sin_cos();
                let a = v[st + p];
                let b = v[st + p + HD / 2];
                v[st + p] = a * cs - b * sn;
                v[st + p + HD / 2] = a * sn + b * cs;
            }
        }
    }
}

/// Causal multi-head attention, final-query structure over all rows.
fn cpu_attention(q: &[f32], k: &[f32], v: &[f32], s: usize) -> Vec<f32> {
    let inv_sqrt_hd = 1.0 / (HD as f32).sqrt();
    let mut out = vec![0.0f32; s * D];
    for hh in 0..HEADS {
        let base = hh * HD;
        for i in 0..s {
            let mut sc = vec![0.0f32; i + 1];
            let mut mx = f32::NEG_INFINITY;
            for j in 0..=i {
                let mut d = 0.0f32;
                for t in 0..HD { d += q[i * D + base + t] * k[j * D + base + t]; }
                sc[j] = d * inv_sqrt_hd;
                if sc[j] > mx { mx = sc[j]; }
            }
            let mut sum = 0.0f32;
            for j in 0..=i { sc[j] = fast_exp(sc[j] - mx); sum += sc[j]; }
            for t in 0..HD {
                let mut acc = 0.0f32;
                for j in 0..=i { acc += (sc[j] / sum) * v[j * D + base + t]; }
                out[i * D + base + t] = acc;
            }
        }
    }
    out
}

/// All-position average loss over one token segment. Mirrors the loss loop of
/// `forward_loss_grads_segmented` (backprop.rs 1238–1287) — no gradients.
fn cpu_forward_loss(t: &[Tensor], tokens: &[u32]) -> f32 {
    let s = tokens.len().min(SEQ);
    if s < 2 { return 0.0; }
    // Embedding.
    let mut x = vec![0.0f32; s * D];
    for i in 0..s {
        let tok = (tokens[i] as usize).min(VOCAB - 1);
        x[i * D..(i + 1) * D].copy_from_slice(&t[0].host[tok * D..(tok + 1) * D]);
    }
    let lf = 1 + LAYERS * 9; // index of rms_final_weight
    for l in 0..LAYERS {
        let b = 1 + l * 9;
        let n1 = cpu_rms(&x, &t[b].host, s, D);
        let mut q = cpu_matmul(&n1, &t[b + 2].host, s, D, D);
        let mut k = cpu_matmul(&n1, &t[b + 3].host, s, D, D);
        let vv = cpu_matmul(&n1, &t[b + 4].host, s, D, D);
        cpu_rope(&mut q, s);
        cpu_rope(&mut k, s);
        let attn = cpu_attention(&q, &k, &vv, s);
        let mut xm = cpu_matmul(&attn, &t[b + 5].host, s, D, D);
        for i in 0..s * D { xm[i] += x[i]; }
        let n2 = cpu_rms(&xm, &t[b + 1].host, s, D);
        let g = cpu_matmul(&n2, &t[b + 6].host, s, D, H);
        let u = cpu_matmul(&n2, &t[b + 7].host, s, D, H);
        let mut gate = vec![0.0f32; s * H];
        for i in 0..s * H {
            let gi = g[i];
            let sig = 1.0 / (1.0 + fast_exp(-gi));
            gate[i] = gi * sig * u[i];
        }
        x = cpu_matmul(&gate, &t[b + 8].host, s, H, D);
        for i in 0..s * D { x[i] += xm[i]; }
    }
    let wout = &t[lf + 1].host;
    let rmsf = &t[lf].host;
    let n = (s - 1) as f32;
    let mut loss_sum = 0.0f32;
    for p in 0..s - 1 {
        let fnm = cpu_rms(&x[p * D..(p + 1) * D], rmsf, 1, D);
        let mut logits = vec![0.0f32; VOCAB];
        for i in 0..VOCAB {
            let mut acc = 0.0f32;
            for j in 0..D { acc += fnm[j] * wout[i * D + j]; }
            logits[i] = acc;
        }
        let tgt = (tokens[p + 1] as usize).min(VOCAB - 1);
        let mx = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let mut sum = 0.0;
        for &l in &logits {
            sum += fast_exp(l - mx);
        }
        let logsumexp = mx + sum.ln();
        loss_sum += logsumexp - logits[tgt];
    }
    loss_sum / n
}

// ══════════════════════════════════════════════════════════════════════════════
// f64 loss oracle for the GRADIENT PARITY GATE.
//
// Same math as `cpu_forward_loss` (which the GPU loss is proven to equal to 1e-6),
// evaluated in f64. Why f64 matters: at init every |dL/dw| is ~1e-4, so an f32
// central-difference signal of 2*eps*|g| ~ 2e-7 is completely swamped by ~1e-6 of
// f32 loss rounding. In f64 the same probe has ~1e-13 of noise and is limited only
// by truncation. Weights stay f32 BECAUSE they are the exact values the GPU holds
// and the perturbation is applied to the f32 host tensor — so the CPU oracle and
// the device see bit-identical perturbed weights.
// ══════════════════════════════════════════════════════════════════════════════
fn f64_rms(x: &[f64], w: &[f32], rows: usize, d: usize) -> Vec<f64> {
    let mut out = vec![0.0f64; rows * d];
    for r in 0..rows {
        let xr = &x[r * d..(r + 1) * d];
        let sq: f64 = xr.iter().map(|&v| v * v).sum();
        let inv = 1.0 / (sq / d as f64 + 1e-6).sqrt();
        for j in 0..d {
            out[r * d + j] = xr[j] * inv * w[j] as f64;
        }
    }
    out
}

/// out(s×n) = a(s×k) · b(k×n) with `b` a row-major f32 weight (k×n).
fn f64_matmul(a: &[f64], b: &[f32], s: usize, k: usize, n: usize) -> Vec<f64> {
    let mut out = vec![0.0f64; s * n];
    for i in 0..s {
        for l in 0..k {
            let av = a[i * k + l];
            if av == 0.0 { continue; }
            let brow = &b[l * n..(l + 1) * n];
            let orow = &mut out[i * n..(i + 1) * n];
            for j in 0..n { orow[j] += av * brow[j] as f64; }
        }
    }
    out
}

fn f64_rope(v: &mut [f64], s: usize) {
    for i in 0..s {
        for hh in 0..HEADS {
            let st = i * D + hh * HD;
            for p in 0..HD / 2 {
                let freq = 1.0 / 10000f64.powf(2.0 * p as f64 / HD as f64);
                let (sn, cs) = (i as f64 * freq).sin_cos();
                let a = v[st + p];
                let b = v[st + p + HD / 2];
                v[st + p] = a * cs - b * sn;
                v[st + p + HD / 2] = a * sn + b * cs;
            }
        }
    }
}

fn f64_attention(q: &[f64], k: &[f64], v: &[f64], s: usize) -> Vec<f64> {
    let inv_sqrt_hd = 1.0 / (HD as f64).sqrt();
    let mut out = vec![0.0f64; s * D];
    for hh in 0..HEADS {
        let base = hh * HD;
        for i in 0..s {
            let mut sc = vec![0.0f64; i + 1];
            let mut mx = f64::NEG_INFINITY;
            for j in 0..=i {
                let mut dot = 0.0f64;
                for t in 0..HD { dot += q[i * D + base + t] * k[j * D + base + t]; }
                sc[j] = dot * inv_sqrt_hd;
                if sc[j] > mx { mx = sc[j]; }
            }
            let mut sum = 0.0f64;
            for j in 0..=i { sc[j] = (sc[j] - mx).exp(); sum += sc[j]; }
            for t in 0..HD {
                let mut acc = 0.0f64;
                for j in 0..=i { acc += (sc[j] / sum) * v[j * D + base + t]; }
                out[i * D + base + t] = acc;
            }
        }
    }
    out
}

/// f64 twin of `cpu_forward_loss` — the finite-difference oracle.
fn cpu_forward_loss_f64(t: &[Tensor], tokens: &[u32]) -> f64 {
    let s = tokens.len().min(SEQ);
    if s < 2 { return 0.0; }
    let mut x = vec![0.0f64; s * D];
    for i in 0..s {
        let tok = (tokens[i] as usize).min(VOCAB - 1);
        for j in 0..D { x[i * D + j] = t[0].host[tok * D + j] as f64; }
    }
    let lf = 1 + LAYERS * 9;
    for l in 0..LAYERS {
        let b = 1 + l * 9;
        let n1 = f64_rms(&x, &t[b].host, s, D);
        let mut q = f64_matmul(&n1, &t[b + 2].host, s, D, D);
        let mut k = f64_matmul(&n1, &t[b + 3].host, s, D, D);
        let vv = f64_matmul(&n1, &t[b + 4].host, s, D, D);
        f64_rope(&mut q, s);
        f64_rope(&mut k, s);
        let attn = f64_attention(&q, &k, &vv, s);
        let mut xm = f64_matmul(&attn, &t[b + 5].host, s, D, D);
        for i in 0..s * D { xm[i] += x[i]; }
        let n2 = f64_rms(&xm, &t[b + 1].host, s, D);
        let g = f64_matmul(&n2, &t[b + 6].host, s, D, H);
        let u = f64_matmul(&n2, &t[b + 7].host, s, D, H);
        let mut gate = vec![0.0f64; s * H];
        for i in 0..s * H {
            let gi = g[i];
            gate[i] = gi * (1.0 / (1.0 + (-gi).exp())) * u[i];
        }
        x = f64_matmul(&gate, &t[b + 8].host, s, H, D);
        for i in 0..s * D { x[i] += xm[i]; }
    }
    let wout = &t[lf + 1].host;
    let rmsf = &t[lf].host;
    let n = (s - 1) as f64;
    let mut loss_sum = 0.0f64;
    for p in 0..s - 1 {
        let row: Vec<f64> = (0..D).map(|j| x[p * D + j]).collect();
        let fnm = f64_rms(&row, rmsf, 1, D);
        let mut logits = vec![0.0f64; VOCAB];
        for i in 0..VOCAB {
            let mut acc = 0.0f64;
            let off = i * D;
            for j in 0..D { acc += fnm[j] * wout[off + j] as f64; }
            logits[i] = acc;
        }
        let tgt = (tokens[p + 1] as usize).min(VOCAB - 1);
        let mx = logits.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let mut sum = 0.0f64;
        for &l in &logits { sum += (l - mx).exp(); }
        loss_sum += (mx + sum.ln()) - logits[tgt];
    }
    loss_sum / n
}

/// Write ONE weight element on the device (used by the finite-difference probe).
fn poke_w(eng: &mut Engine, t: usize, i: usize, v: f32) -> Result<(), String> {
    let st = eng.stream.clone();
    let mut view = eng.w[t].slice_mut(i..i + 1);
    let src = [v];
    st.memcpy_htod(&src[..], &mut view).map_err(|e| format!("poke: {e}"))?;
    st.synchronize().map_err(|e| format!("sync: {e}"))
}


use cudarc::cublas::result::CublasError;
use cudarc::cublas::sys as cublas_sys;
use cudarc::cublas::CudaBlas;
use cudarc::driver::{CudaFunction, CudaModule, CudaSlice};
use std::ffi::c_int;
use std::time::Instant;

/// Row-major GEMM: C(m×n) = op_a(A)·op_b(B) + beta·C.
///   - op_a(A) is (m×k). If `op_a_t`, A is stored (k×m) (i.e. we use A^T).
///   - op_b(B) is (k×n). If `op_b_t`, B is stored (n×k) (i.e. we use B^T).
/// All buffers are dense row-major; a whole tensor per buffer (no sub-views),
/// so cuBLAS reads from offset 0 with the natural leading dims.
unsafe fn gemm_rm(
    blas: &CudaBlas,
    op_a_t: bool,
    op_b_t: bool,
    m: usize,
    n: usize,
    k: usize,
    alpha: f32,
    beta: f32,
    a: &CudaSlice<f32>,
    b: &CudaSlice<f32>,
    c: &mut CudaSlice<f32>,
) -> Result<(), CublasError> {
    use cublas_sys::cublasOperation_t::{CUBLAS_OP_N, CUBLAS_OP_T};
    // Column-major identity: C_rm = op_a(A)·op_b(B)  <=>  C_col(n×m) = op_b(B)^T · op_a(A)^T.
    let (transa, lda) = if op_b_t { (CUBLAS_OP_T, k) } else { (CUBLAS_OP_N, n) };
    let (transb, ldb) = if op_a_t { (CUBLAS_OP_T, m) } else { (CUBLAS_OP_N, k) };
    let cfg = GemmConfig::<f32> {
        transa,
        transb,
        m: n as c_int,   // C_col rows = n
        n: m as c_int,   // C_col cols = m
        k: k as c_int,
        alpha,
        lda: lda as c_int,
        ldb: ldb as c_int,
        beta,
        ldc: n as c_int,
    };
    // cuBLAS first operand is op_b(B)^T ⇒ pass B as `a`; second is op_a(A)^T ⇒ pass A as `b`.
    blas.gemm(cfg, b, a, c)
}

const B1: f32 = 0.9;
const B2: f32 = 0.98;
const EPS: f32 = 1e-8;

struct Kernels {
    _m: Arc<CudaModule>,
    rmsnorm_fwd: CudaFunction,
    rmsnorm_bwd: CudaFunction,
    rope_fwd: CudaFunction,
    rope_bwd: CudaFunction,
    attn_scores: CudaFunction,
    attn_softmax_fwd: CudaFunction,
    attn_softmax_prep: CudaFunction,
    attn_da: CudaFunction,
    attn_dotsum: CudaFunction,
    attn_dq: CudaFunction,
    attn_dkdv: CudaFunction,
    silu_mul_fwd: CudaFunction,
    silu_mul_bwd: CudaFunction,
    ce_allpos_bwd: CudaFunction,
    embed_gather: CudaFunction,
    embed_scatter_bwd: CudaFunction,
    adamw_step: CudaFunction,
    sq_partial: CudaFunction,
    reduce_sum: CudaFunction,
    vec_copy: CudaFunction,
    vec_add: CudaFunction,
    vec_scale: CudaFunction,
    vec_zero: CudaFunction,
    sq_acc: CudaFunction,
}

fn compile_kernels(ctx: &Arc<CudaContext>) -> Result<Kernels, String> {
    let src = format!("{KERNELS}\n{KERNELS2}");
    let ptx = cudarc::nvrtc::compile_ptx(&src).map_err(|e| format!("NVRTC: {e}"))?;
    let m = ctx.load_module(ptx).map_err(|e| format!("load module: {e}"))?;
    let f = |name: &str| m.load_function(name).map_err(|e| format!("load {name}: {e}"));
    Ok(Kernels {
        rmsnorm_fwd: f("rmsnorm_fwd")?,
        rmsnorm_bwd: f("rmsnorm_bwd")?,
        rope_fwd: f("rope_fwd")?,
        rope_bwd: f("rope_bwd")?,
        attn_scores: f("attn_scores")?,
        attn_softmax_fwd: f("attn_softmax_fwd")?,
        attn_softmax_prep: f("attn_softmax_prep")?,
        attn_da: f("attn_da")?,
        attn_dotsum: f("attn_dotsum")?,
        attn_dq: f("attn_dq")?,
        attn_dkdv: f("attn_dkdv")?,
        silu_mul_fwd: f("silu_mul_fwd")?,
        silu_mul_bwd: f("silu_mul_bwd")?,
        ce_allpos_bwd: f("ce_allpos_bwd")?,
        embed_gather: f("embed_gather")?,
        embed_scatter_bwd: f("embed_scatter_bwd")?,
        adamw_step: f("adamw_step")?,
        sq_partial: f("sq_partial")?,
        reduce_sum: f("reduce_sum")?,
        vec_copy: f("vec_copy")?,
        vec_add: f("vec_add")?,
        vec_scale: f("vec_scale")?,
        vec_zero: f("vec_zero")?,
        sq_acc: f("sq_acc")?,
        _m: m,
    })
}

// Per-layer saved forward activations (needed by the reverse pass).
struct LayerActs {
    x_in: CudaSlice<f32>,  // s×D
    n1: CudaSlice<f32>,    // s×D
    q: CudaSlice<f32>,     // s×D
    k: CudaSlice<f32>,     // s×D
    vv: CudaSlice<f32>,    // s×D
    attn: CudaSlice<f32>,  // s×D
    xm: CudaSlice<f32>,    // s×D
    n2: CudaSlice<f32>,    // s×D
    g: CudaSlice<f32>,     // s×H
    u: CudaSlice<f32>,     // s×H
    gate: CudaSlice<f32>,  // s×H
}

// ATLAS_PROFILE=1 turns on per-kernel-class GPU timing (adds a stream sync at
// each phase boundary, so profiled steps are SLOWER than production steps —
// diagnostics only, never on for real sessions).
#[derive(Default)]
struct ProfTimes {
    fwd_pre: f64,    // rms1 + qkv gemms + rope
    fwd_attn: f64,   // attn_fwd
    fwd_post: f64,   // wo + residual + ffn
    head: f64,       // final norm + logits + ce
    bwd_mlp: f64,    // ffn backward gemms + silu_bwd + rms2 bwd
    bwd_attn: f64,   // d_q/k/v zeroing + attn_bwd
    bwd_gemms: f64,  // rope_bwd + dWqkv + dn1 + rms1 bwd + carries
    bwd_head: f64,   // head backward + emb scatter
    clip: f64,       // per step
    adamw: f64,      // per step
    windows: u32,
}

fn sync_ms(st: &Arc<CudaStream>) -> f64 {
    let t = Instant::now();
    st.synchronize().expect("profile sync");
    t.elapsed().as_secs_f64() * 1000.0
}

struct Engine {
    stream: Arc<CudaStream>,
    blas: CudaBlas,
    k: Kernels,
    w: Vec<CudaSlice<f32>>,
    g: Vec<CudaSlice<f32>>,
    m: Vec<CudaSlice<f32>>,
    v: Vec<CudaSlice<f32>>,
    lens: Vec<usize>,
    s: usize, // live segment length (rows)
    prof: Option<ProfTimes>,
    // saved forward activations per layer
    acts: Vec<LayerActs>,
    // forward scratch
    x: CudaSlice<f32>,        // s×D running residual
    final_norm: CudaSlice<f32>, // (s-1)×D
    logits: CudaSlice<f32>,     // (s-1)×VOCAB
    dlogits: CudaSlice<f32>,    // (s-1)×VOCAB
    ids: CudaSlice<i32>,        // s
    loss: CudaSlice<f32>,       // 1
    // tiled-attention scratch (shared across layers, stream-ordered)
    attn_scr: CudaSlice<f32>,   // nh·s·s scaled scores, then softmax probs in bwd
    attn_da: CudaSlice<f32>,    // nh·s·s d_attn·v[j] dot products
    attn_dot: CudaSlice<f32>,   // nh·s Σ_j p·da per row
    // backward working buffers (reused across layers)
    d_x: CudaSlice<f32>,     // s×D running dL/dx
    d_xm: CudaSlice<f32>,    // s×D
    d_n1: CudaSlice<f32>,    // s×D
    d_n2: CudaSlice<f32>,    // s×D
    d_attn: CudaSlice<f32>,  // s×D
    d_q: CudaSlice<f32>,     // s×D
    d_k: CudaSlice<f32>,     // s×D
    d_v: CudaSlice<f32>,     // s×D
    d_final_norm: CudaSlice<f32>, // (s-1)×D
    d_gate: CudaSlice<f32>,  // s×H
    d_g: CudaSlice<f32>,     // s×H
    d_u: CudaSlice<f32>,     // s×H
}

fn alloc_zeros(stream: &Arc<CudaStream>, n: usize) -> CudaSlice<f32> {
    stream.alloc_zeros::<f32>(n).expect("device alloc")
}

impl Engine {
    fn new(ctx: &Arc<CudaContext>, tensors: &[Tensor], s: usize) -> Engine {
        let stream = ctx.default_stream();
        let blas = CudaBlas::new(stream.clone()).expect("cuBLAS handle");
        let k = compile_kernels(ctx).expect("compile kernels");
        let w: Vec<CudaSlice<f32>> = tensors
            .iter()
            .map(|t| stream.clone_htod(&t.host).expect("upload w"))
            .collect();
        let lens: Vec<usize> = tensors.iter().map(|t| t.host.len()).collect();
        let g: Vec<CudaSlice<f32>> = lens.iter().map(|&n| alloc_zeros(&stream, n)).collect();
        let m: Vec<CudaSlice<f32>> = lens.iter().map(|&n| alloc_zeros(&stream, n)).collect();
        let v: Vec<CudaSlice<f32>> = lens.iter().map(|&n| alloc_zeros(&stream, n)).collect();
        let acts: Vec<LayerActs> = (0..LAYERS)
            .map(|_| LayerActs {
                x_in: alloc_zeros(&stream, s * D),
                n1: alloc_zeros(&stream, s * D),
                q: alloc_zeros(&stream, s * D),
                k: alloc_zeros(&stream, s * D),
                vv: alloc_zeros(&stream, s * D),
                attn: alloc_zeros(&stream, s * D),
                xm: alloc_zeros(&stream, s * D),
                n2: alloc_zeros(&stream, s * D),
                g: alloc_zeros(&stream, s * H),
                u: alloc_zeros(&stream, s * H),
                gate: alloc_zeros(&stream, s * H),
            })
            .collect();
        Engine {
            stream: stream.clone(),
            blas,
            k,
            w,
            g,
            m,
            v,
            lens,
            s,
            acts,
            x: alloc_zeros(&stream, s * D),
            final_norm: alloc_zeros(&stream, s * D),
            logits: alloc_zeros(&stream, s * VOCAB),
            dlogits: alloc_zeros(&stream, s * VOCAB),
            ids: stream.alloc_zeros::<i32>(s).expect("ids alloc"),
            loss: alloc_zeros(&stream, 1),
            attn_scr: alloc_zeros(&stream, HEADS * s * s),
            attn_da: alloc_zeros(&stream, HEADS * s * s),
            attn_dot: alloc_zeros(&stream, HEADS * s),
            d_x: alloc_zeros(&stream, s * D),
            d_xm: alloc_zeros(&stream, s * D),
            d_n1: alloc_zeros(&stream, s * D),
            d_n2: alloc_zeros(&stream, s * D),
            d_attn: alloc_zeros(&stream, s * D),
            d_q: alloc_zeros(&stream, s * D),
            d_k: alloc_zeros(&stream, s * D),
            d_v: alloc_zeros(&stream, s * D),
            d_final_norm: alloc_zeros(&stream, s * D),
            d_gate: alloc_zeros(&stream, s * H),
            d_g: alloc_zeros(&stream, s * H),
            d_u: alloc_zeros(&stream, s * H),
            prof: if std::env::var("ATLAS_PROFILE").is_ok() {
                Some(ProfTimes::default())
            } else {
                None
            },
        }
    }

    fn zero_grads(&mut self) {
        let st = self.stream.clone();
        let kz = self.k.vec_zero.clone();
        for i in 0..self.g.len() {
            let n = self.lens[i];
            let mut b = st.launch_builder(&kz);
            b.arg(&mut self.g[i]);
            b.arg(&n);
            unsafe { b.launch(LaunchConfig::for_num_elems(n as u32)) }.expect("zero grad");
        }
    }

    /// Zero BOTH AdamW moment buffers.
    ///
    /// This exists ONLY for the control arm of the resume gate. Reloading a
    /// checkpoint and silently discarding m/v is the exact failure the ATLASCKPT1
    /// format exists to prevent — so running it ON PURPOSE turns "the moments are
    /// intact, trust me" into a measurement: same weights, same data order, same LR
    /// schedule, and the only difference between the two arms is these two buffers.
    fn zero_moments(&mut self) {
        let st = self.stream.clone();
        let kz = self.k.vec_zero.clone();
        for i in 0..self.m.len() {
            let n = self.lens[i];
            {
                let mut b = st.launch_builder(&kz);
                b.arg(&mut self.m[i]);
                b.arg(&n);
                unsafe { b.launch(LaunchConfig::for_num_elems(n as u32)) }.expect("zero m");
            }
            let mut b = st.launch_builder(&kz);
            b.arg(&mut self.v[i]);
            b.arg(&n);
            unsafe { b.launch(LaunchConfig::for_num_elems(n as u32)) }.expect("zero v");
        }
    }

    /// Launch one block per row (grid = rows, block = 256) for row-wise kernels.
    fn cfg_rows(rows: usize) -> LaunchConfig {
        LaunchConfig { grid_dim: (rows as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 }
    }

    /// Forward over a token segment. Leaves mean CE loss in `self.loss[0]` and
    /// dlogits = (softmax - onehot)/n in `self.dlogits`; saves per-layer acts.
    /// Mirrors forward_core + the all-position head (backprop.rs 843–993, 1202–1288).
    fn forward(&mut self, tokens: &[u32]) {
        let s = tokens.len().min(SEQ);
        assert!(s >= 2, "segment must be >= 2 tokens");
        self.s = s;
        let st = self.stream.clone();
        let htok: Vec<i32> = tokens[..s].iter().map(|&t| (t as i32).min(VOCAB as i32 - 1)).collect();
        // The segment is uploaded UN-shifted into the engine-owned `ids` buffer
        // (length >= s); `ce_allpos_bwd` consumes `targets[row + 1]` for the
        // next-token target. Keeping it in `self.ids` makes the delivered target
        // stream auditable — the old throwaway local left `self.ids` zeroed, so the
        // Buffer Audit was reading a dead buffer and reported false corruption.
        st.memcpy_htod(&htok, &mut self.ids).expect("upload ids");
        let s_i = s as i32;
        let d_i = D as i32;
        let nh_i = HEADS as i32;
        let hd_i = HD as i32;
        let inv_sqrt_hd: f32 = 1.0 / (HD as f32).sqrt();
        // x = embedding rows for each id.
        {
            let mut b = st.launch_builder(&self.k.embed_gather);
            b.arg(&self.w[0]);
            b.arg(&self.ids);
            b.arg(&mut self.x);
            b.arg(&s_i);
            b.arg(&d_i);
            unsafe { b.launch(Engine::cfg_rows(s)) }.expect("embed gather");
        }
        for l in 0..LAYERS {
            let base = 1 + l * 9;
            // Split the per-layer activation buffers into disjoint locals so the
            // GEMM/launch calls below never re-borrow `self.acts` inside one expr.
            let LayerActs { x_in, n1, q, k, vv, attn, xm, n2, g, u, gate } = &mut self.acts[l];
            // n1 = rmsnorm1(x)
            {
                let mut b = st.launch_builder(&self.k.rmsnorm_fwd);
                b.arg(&self.x);
                b.arg(&self.w[base]);
                b.arg(&mut *n1);
                b.arg(&s_i);
                b.arg(&d_i);
                unsafe { b.launch(Engine::cfg_rows(s)) }.expect("rms1");
            }
            // q,k,v = n1 @ wq/wk/wv
            unsafe {
                gemm_rm(&self.blas, false, false, s, D, D, 1.0, 0.0, &*n1, &self.w[base + 2], &mut *q).expect("q");
                gemm_rm(&self.blas, false, false, s, D, D, 1.0, 0.0, &*n1, &self.w[base + 3], &mut *k).expect("k");
                gemm_rm(&self.blas, false, false, s, D, D, 1.0, 0.0, &*n1, &self.w[base + 4], &mut *vv).expect("v");
            }
            // RoPE on q and k
            for buf in [&mut *q, &mut *k] {
                let mut b = st.launch_builder(&self.k.rope_fwd);
                b.arg(buf);
                b.arg(&s_i);
                b.arg(&d_i);
                b.arg(&nh_i);
                b.arg(&hd_i);
                let nthreads = (s * HEADS * (HD / 2)) as u32;
                unsafe { b.launch(LaunchConfig::for_num_elems(nthreads)) }.expect("rope");
            }
            if self.prof.is_some() {
                let ms = sync_ms(&st);
                self.prof.as_mut().unwrap().fwd_pre += ms;
            }
            // attention: scores → scratch, then softmax·v (tiled, atomic-free)
            {
                let nthreads = (HEADS * s * s) as u32;
                let mut b = st.launch_builder(&self.k.attn_scores);
                b.arg(&*q);
                b.arg(&*k);
                b.arg(&mut self.attn_scr);
                b.arg(&s_i);
                b.arg(&d_i);
                b.arg(&nh_i);
                b.arg(&hd_i);
                b.arg(&inv_sqrt_hd);
                unsafe { b.launch(LaunchConfig::for_num_elems(nthreads)) }.expect("attn scores");
            }
            {
                let cfg = LaunchConfig {
                    grid_dim: ((HEADS * s) as u32, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                };
                let mut b = st.launch_builder(&self.k.attn_softmax_fwd);
                b.arg(&self.attn_scr);
                b.arg(&*vv);
                b.arg(&mut *attn);
                b.arg(&s_i);
                b.arg(&d_i);
                b.arg(&nh_i);
                b.arg(&hd_i);
                unsafe { b.launch(cfg) }.expect("attn softmax");
            }
            if self.prof.is_some() {
                let ms = sync_ms(&st);
                self.prof.as_mut().unwrap().fwd_attn += ms;
            }
            // x_in = x (save skip), then xm = x + attn@wo
            {
                let mut b = st.launch_builder(&self.k.vec_copy);
                b.arg(&mut *x_in);
                b.arg(&self.x);
                let n = s * D;
                b.arg(&n);
                unsafe { b.launch(LaunchConfig::for_num_elems(n as u32)) }.expect("x_in");
            }
            unsafe {
                gemm_rm(&self.blas, false, false, s, D, D, 1.0, 0.0, &*attn, &self.w[base + 5], &mut *xm).expect("attn@wo");
            }
            {
                let mut b = st.launch_builder(&self.k.vec_add);
                b.arg(&mut *xm);
                b.arg(&*x_in);
                let n = s * D;
                b.arg(&n);
                unsafe { b.launch(LaunchConfig::for_num_elems(n as u32)) }.expect("xm+=x");
            }
            // n2 = rmsnorm2(xm)
            {
                let mut b = st.launch_builder(&self.k.rmsnorm_fwd);
                b.arg(&*xm);
                b.arg(&self.w[base + 1]);
                b.arg(&mut *n2);
                b.arg(&s_i);
                b.arg(&d_i);
                unsafe { b.launch(Engine::cfg_rows(s)) }.expect("rms2");
            }
            // g = n2@w1 ; u = n2@w3
            unsafe {
                gemm_rm(&self.blas, false, false, s, H, D, 1.0, 0.0, &*n2, &self.w[base + 6], &mut *g).expect("g");
                gemm_rm(&self.blas, false, false, s, H, D, 1.0, 0.0, &*n2, &self.w[base + 7], &mut *u).expect("u");
            }
            // gate = silu(g)*u
            {
                let mut b = st.launch_builder(&self.k.silu_mul_fwd);
                b.arg(&*g);
                b.arg(&*u);
                b.arg(&mut *gate);
                let n = s * H;
                b.arg(&n);
                unsafe { b.launch(LaunchConfig::for_num_elems(n as u32)) }.expect("silu");
            }
            // x = xm + gate@w2
            unsafe {
                gemm_rm(&self.blas, false, false, s, D, H, 1.0, 0.0, &*gate, &self.w[base + 8], &mut self.x).expect("gate@w2");
            }
            {
                let mut b = st.launch_builder(&self.k.vec_add);
                b.arg(&mut self.x);
                b.arg(&*xm);
                let n = s * D;
                b.arg(&n);
                unsafe { b.launch(LaunchConfig::for_num_elems(n as u32)) }.expect("x+=xm");
            }
            if self.prof.is_some() {
                let ms = sync_ms(&st);
                self.prof.as_mut().unwrap().fwd_post += ms;
            }
        }
        self.head_forward(s);
        if self.prof.is_some() {
            self.prof.as_mut().unwrap().windows += 1;
        }
    }

    /// Head: final norm over positions 0..s-2, logits, all-position CE.
    /// Targets come from `self.ids` (the raw segment uploaded by `forward`; the
    /// kernel indexes `targets[row + 1]` so row r scores token r+1).
    fn head_forward(&mut self, s: usize) {
        let st = self.stream.clone();
        let p = s - 1;
        let p_i = p as i32;
        let d_i = D as i32;
        {
            let mut b = st.launch_builder(&self.k.rmsnorm_fwd);
            b.arg(&self.x);
            b.arg(&self.w[1 + LAYERS * 9]);
            b.arg(&mut self.final_norm);
            b.arg(&p_i);
            b.arg(&d_i);
            unsafe { b.launch(Engine::cfg_rows(p)) }.expect("rms_final");
        }
        // logits[p×V] = final_norm[p×D] @ output_proj^T (output_proj is V×D).
        unsafe {
            gemm_rm(&self.blas, false, true, p, VOCAB, D, 1.0, 0.0, &self.final_norm, &self.w[2 + LAYERS * 9], &mut self.logits).expect("logits");
        }
        // `ce_allpos_bwd` accumulates with atomicAdd, so the scalar MUST be cleared
        // before every forward. Without this, read_loss() reports the CUMULATIVE sum
        // of every forward since engine creation — observed on T4 v8 as
        // `step k loss = (k+2) * 8.986644` (parity forward + each step forward all
        // adding into the same float). Gradients were unaffected; only reporting.
        {
            let mut b = st.launch_builder(&self.k.vec_zero);
            b.arg(&mut self.loss);
            let one: usize = 1;
            b.arg(&one);
            unsafe { b.launch(LaunchConfig::for_num_elems(1)) }.expect("zero loss");
        }
        // CE over all p positions: loss_sum + dlogits=(softmax-onehot)/n, n=p.
        {
            let mut b = st.launch_builder(&self.k.ce_allpos_bwd);
            b.arg(&self.logits);
            b.arg(&self.ids);
            b.arg(&p_i);
            let v_i = VOCAB as i32;
            b.arg(&v_i);
            let nf = p as f32;
            b.arg(&nf);
            b.arg(&mut self.loss);
            b.arg(&mut self.dlogits);
            unsafe { b.launch(Engine::cfg_rows(p)) }.expect("ce");
        }
        if self.prof.is_some() {
            let ms = sync_ms(&st);
            self.prof.as_mut().unwrap().head += ms;
        }
    }

// ══════════════════════════════════════════════════════════════════════════════
// Backward pass + optimizer + training step.
// ══════════════════════════════════════════════════════════════════════════════
    /// Head + all-layer reverse pass. Seeds d_x from the head, runs
    /// `backward_body` (backprop.rs 1377–1558) in reverse, scatters the
    /// embedding gradient. Leaves gradients in `self.g`.
    fn backward(&mut self, tokens: &[u32]) {
        let s = self.s;
        let st = self.stream.clone();
        let p = s - 1;
        let htok: Vec<i32> = tokens[..s].iter().map(|&t| (t as i32).min(VOCAB as i32 - 1)).collect();
        let d_ids = st.clone_htod(&htok).expect("upload ids");
        let s_i = s as i32;
        let d_i = D as i32;
        let nh_i = HEADS as i32;
        let hd_i = HD as i32;
        let p_i = p as i32;
        let inv_sqrt_hd: f32 = 1.0 / (HD as f32).sqrt();
        let op = 2 + LAYERS * 9; // output_proj index
        let rf = 1 + LAYERS * 9; // rms_final index

        // ── Head backward ──
        unsafe {
            gemm_rm(&self.blas, true, false, VOCAB, D, p, 1.0, 1.0, &self.dlogits, &self.final_norm, &mut self.g[op]).expect("dW_out");
        }
        unsafe {
            gemm_rm(&self.blas, false, false, p, D, VOCAB, 1.0, 0.0, &self.dlogits, &self.w[op], &mut self.d_final_norm).expect("d_fn");
        }
        {
            let mut b = st.launch_builder(&self.k.vec_zero);
            b.arg(&mut self.d_x);
            let n = s * D;
            b.arg(&n);
            unsafe { b.launch(LaunchConfig::for_num_elems(n as u32)) }.expect("zero d_x");
        }
        {
            let mut b = st.launch_builder(&self.k.rmsnorm_bwd);
            b.arg(&self.x);
            b.arg(&self.w[rf]);
            b.arg(&self.final_norm);
            b.arg(&self.d_final_norm);
            b.arg(&mut self.g[rf]);
            b.arg(&mut self.d_x);
            b.arg(&p_i);
            b.arg(&d_i);
            unsafe { b.launch(Engine::cfg_rows(p)) }.expect("rms_final bwd");
        }
        if self.prof.is_some() {
            let ms = sync_ms(&st);
            self.prof.as_mut().unwrap().bwd_head += ms;
        }

        // ── Layers, reverse ──
        for l in (0..LAYERS).rev() {
            let base = 1 + l * 9;
            // d_xm = d_x (skip of x_out = xm + ff)
            {
                let mut b = st.launch_builder(&self.k.vec_copy);
                b.arg(&mut self.d_xm);
                b.arg(&self.d_x);
                let n = s * D;
                b.arg(&n);
                unsafe { b.launch(LaunchConfig::for_num_elems(n as u32)) }.expect("d_xm=dx");
            }
            unsafe {
                gemm_rm(&self.blas, false, true, s, H, D, 1.0, 0.0, &self.d_x, &self.w[base + 8], &mut self.d_gate).expect("d_gate");
            }
            unsafe {
                gemm_rm(&self.blas, true, false, H, D, s, 1.0, 1.0, &self.acts[l].gate, &self.d_x, &mut self.g[base + 8]).expect("dW2");
            }
            {
                let mut b = st.launch_builder(&self.k.silu_mul_bwd);
                b.arg(&self.d_gate);
                b.arg(&self.acts[l].g);
                b.arg(&self.acts[l].u);
                b.arg(&mut self.d_g);
                b.arg(&mut self.d_u);
                let n = s * H;
                b.arg(&n);
                unsafe { b.launch(LaunchConfig::for_num_elems(n as u32)) }.expect("silu bwd");
            }
            unsafe {
                gemm_rm(&self.blas, true, false, D, H, s, 1.0, 1.0, &self.acts[l].n2, &self.d_g, &mut self.g[base + 6]).expect("dW1");
                gemm_rm(&self.blas, true, false, D, H, s, 1.0, 1.0, &self.acts[l].n2, &self.d_u, &mut self.g[base + 7]).expect("dW3");
            }
            unsafe {
                gemm_rm(&self.blas, false, true, s, D, H, 1.0, 0.0, &self.d_g, &self.w[base + 6], &mut self.d_n2).expect("dn2 g");
                gemm_rm(&self.blas, false, true, s, D, H, 1.0, 1.0, &self.d_u, &self.w[base + 7], &mut self.d_n2).expect("dn2 u");
            }
            {
                let mut b = st.launch_builder(&self.k.rmsnorm_bwd);
                b.arg(&self.acts[l].xm);
                b.arg(&self.w[base + 1]);
                b.arg(&self.acts[l].n2);
                b.arg(&self.d_n2);
                b.arg(&mut self.g[base + 1]);
                b.arg(&mut self.d_final_norm);
                b.arg(&s_i);
                b.arg(&d_i);
                unsafe { b.launch(Engine::cfg_rows(s)) }.expect("rms2 bwd");
            }
            {
                let mut b = st.launch_builder(&self.k.vec_add);
                b.arg(&mut self.d_xm);
                b.arg(&self.d_final_norm);
                let n = s * D;
                b.arg(&n);
                unsafe { b.launch(LaunchConfig::for_num_elems(n as u32)) }.expect("d_xm+=rms2");
            }
            if self.prof.is_some() {
                let ms = sync_ms(&st);
                self.prof.as_mut().unwrap().bwd_mlp += ms;
            }
            // d_attn = d_xm @ wo^T  (s×D)
            unsafe {
                gemm_rm(&self.blas, false, true, s, D, D, 1.0, 0.0, &self.d_xm, &self.w[base + 5], &mut self.d_attn).expect("d_attn");
            }
            // dWo += attn^T @ d_xm  (D×D)
            unsafe {
                gemm_rm(&self.blas, true, false, D, D, s, 1.0, 1.0, &self.acts[l].attn, &self.d_xm, &mut self.g[base + 5]).expect("dWo");
            }
            // attention backward: zero d_q/d_k/d_v (the tiled kernels store, so
            // this is belt-and-braces), then scores → probs → da → dotsum → dq/dkdv.
            for buf in [&mut self.d_q, &mut self.d_k, &mut self.d_v] {
                let mut b = st.launch_builder(&self.k.vec_zero);
                b.arg(buf);
                let n = s * D;
                b.arg(&n);
                unsafe { b.launch(LaunchConfig::for_num_elems(n as u32)) }.expect("zero qkv");
            }
            {
                let nthreads = (HEADS * s * s) as u32;
                let mut b = st.launch_builder(&self.k.attn_scores);
                b.arg(&self.acts[l].q);
                b.arg(&self.acts[l].k);
                b.arg(&mut self.attn_scr);
                b.arg(&s_i);
                b.arg(&d_i);
                b.arg(&nh_i);
                b.arg(&hd_i);
                b.arg(&inv_sqrt_hd);
                unsafe { b.launch(LaunchConfig::for_num_elems(nthreads)) }.expect("attn scores bwd");
            }
            {
                let cfg = LaunchConfig {
                    grid_dim: ((HEADS * s) as u32, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                };
                let mut b = st.launch_builder(&self.k.attn_softmax_prep);
                b.arg(&mut self.attn_scr);
                b.arg(&s_i);
                b.arg(&nh_i);
                unsafe { b.launch(cfg) }.expect("attn softmax prep");
            }
            {
                let nthreads = (HEADS * s * s) as u32;
                let mut b = st.launch_builder(&self.k.attn_da);
                b.arg(&self.d_attn);
                b.arg(&self.acts[l].vv);
                b.arg(&mut self.attn_da);
                b.arg(&s_i);
                b.arg(&d_i);
                b.arg(&nh_i);
                b.arg(&hd_i);
                unsafe { b.launch(LaunchConfig::for_num_elems(nthreads)) }.expect("attn da");
            }
            {
                let nthreads = (HEADS * s) as u32;
                let mut b = st.launch_builder(&self.k.attn_dotsum);
                b.arg(&self.attn_scr);
                b.arg(&self.attn_da);
                b.arg(&mut self.attn_dot);
                b.arg(&s_i);
                b.arg(&nh_i);
                unsafe { b.launch(LaunchConfig::for_num_elems(nthreads)) }.expect("attn dotsum");
            }
            {
                let cfg = LaunchConfig {
                    grid_dim: ((HEADS * s) as u32, 1, 1),
                    block_dim: (HD as u32, 1, 1),
                    shared_mem_bytes: 0,
                };
                let mut b = st.launch_builder(&self.k.attn_dq);
                b.arg(&self.attn_scr);
                b.arg(&self.attn_da);
                b.arg(&self.attn_dot);
                b.arg(&self.acts[l].k);
                b.arg(&mut self.d_q);
                b.arg(&s_i);
                b.arg(&d_i);
                b.arg(&nh_i);
                b.arg(&hd_i);
                b.arg(&inv_sqrt_hd);
                unsafe { b.launch(cfg) }.expect("attn dq");
            }
            {
                let cfg = LaunchConfig {
                    grid_dim: ((HEADS * s) as u32, 1, 1),
                    block_dim: (HD as u32, 1, 1),
                    shared_mem_bytes: 0,
                };
                let mut b = st.launch_builder(&self.k.attn_dkdv);
                b.arg(&self.attn_scr);
                b.arg(&self.attn_da);
                b.arg(&self.attn_dot);
                b.arg(&self.acts[l].q);
                b.arg(&self.d_attn);
                b.arg(&mut self.d_k);
                b.arg(&mut self.d_v);
                b.arg(&s_i);
                b.arg(&d_i);
                b.arg(&nh_i);
                b.arg(&hd_i);
                b.arg(&inv_sqrt_hd);
                unsafe { b.launch(cfg) }.expect("attn dkdv");
            }
            if self.prof.is_some() {
                let ms = sync_ms(&st);
                self.prof.as_mut().unwrap().bwd_attn += ms;
            }
            // RoPE backward on d_q, d_k.
            for buf in [&mut self.d_q, &mut self.d_k] {
                let mut b = st.launch_builder(&self.k.rope_bwd);
                b.arg(buf);
                b.arg(&s_i);
                b.arg(&d_i);
                b.arg(&nh_i);
                b.arg(&hd_i);
                let nthreads = (s * HEADS * (HD / 2)) as u32;
                unsafe { b.launch(LaunchConfig::for_num_elems(nthreads)) }.expect("rope bwd");
            }
            // dWq/dWk/dWv += n1^T @ d_{q,k,v}  (D×D)
            unsafe {
                gemm_rm(&self.blas, true, false, D, D, s, 1.0, 1.0, &self.acts[l].n1, &self.d_q, &mut self.g[base + 2]).expect("dWq");
                gemm_rm(&self.blas, true, false, D, D, s, 1.0, 1.0, &self.acts[l].n1, &self.d_k, &mut self.g[base + 3]).expect("dWk");
                gemm_rm(&self.blas, true, false, D, D, s, 1.0, 1.0, &self.acts[l].n1, &self.d_v, &mut self.g[base + 4]).expect("dWv");
            }
            // d_n1 = d_q @ wq^T + d_k @ wk^T + d_v @ wv^T  (s×D)
            unsafe {
                gemm_rm(&self.blas, false, true, s, D, D, 1.0, 0.0, &self.d_q, &self.w[base + 2], &mut self.d_n1).expect("dn1 q");
                gemm_rm(&self.blas, false, true, s, D, D, 1.0, 1.0, &self.d_k, &self.w[base + 3], &mut self.d_n1).expect("dn1 k");
                gemm_rm(&self.blas, false, true, s, D, D, 1.0, 1.0, &self.d_v, &self.w[base + 4], &mut self.d_n1).expect("dn1 v");
            }
            // d_xm += rmsnorm_bwd(x_in, rms1, n1, d_n1) → temp, then add.
            {
                let mut b = st.launch_builder(&self.k.rmsnorm_bwd);
                b.arg(&self.acts[l].x_in);
                b.arg(&self.w[base]);
                b.arg(&self.acts[l].n1);
                b.arg(&self.d_n1);
                b.arg(&mut self.g[base]);
                b.arg(&mut self.d_final_norm); // temp
                b.arg(&s_i);
                b.arg(&d_i);
                unsafe { b.launch(Engine::cfg_rows(s)) }.expect("rms1 bwd");
            }
            {
                let mut b = st.launch_builder(&self.k.vec_add);
                b.arg(&mut self.d_xm);
                b.arg(&self.d_final_norm);
                let n = s * D;
                b.arg(&n);
                unsafe { b.launch(LaunchConfig::for_num_elems(n as u32)) }.expect("d_xm+=rms1");
            }
            if self.prof.is_some() {
                let ms = sync_ms(&st);
                self.prof.as_mut().unwrap().bwd_gemms += ms;
            }
            // d_x = d_xm for the next (lower) layer.
            {
                let mut b = st.launch_builder(&self.k.vec_copy);
                b.arg(&mut self.d_x);
                b.arg(&self.d_xm);
                let n = s * D;
                b.arg(&n);
                unsafe { b.launch(LaunchConfig::for_num_elems(n as u32)) }.expect("dx=dxm");
            }
        }
        // Embedding scatter: dW_emb[ids[i]] += d_x[i].
        {
            let mut b = st.launch_builder(&self.k.embed_scatter_bwd);
            b.arg(&d_ids);
            b.arg(&self.d_x);
            b.arg(&mut self.g[0]);
            b.arg(&s_i);
            b.arg(&d_i);
            unsafe { b.launch(Engine::cfg_rows(s)) }.expect("emb scatter");
        }
        if self.prof.is_some() {
            let ms = sync_ms(&st);
            self.prof.as_mut().unwrap().bwd_head += ms;
        }
    }

// ══════════════════════════════════════════════════════════════════════════════
// Optimizer: global grad-norm clip + AdamW (bias-corrected, decoupled wd).
// ══════════════════════════════════════════════════════════════════════════════
const B1: f32 = 0.9;
const B2: f32 = 0.98;
const EPS: f32 = 1e-8;

    /// Read the mean per-token CE loss left by `forward` (loss_sum / n).
    fn read_loss(&self) -> f32 {
        let sum = self.stream.clone_dtoh(&self.loss).expect("read loss")[0];
        let n = (self.s - 1) as f32;
        sum / n
    }

    /// Global L2 norm of all gradients, then clip by `max_norm` (0 = no clip).
    fn grad_clip(&mut self, max_norm: f32) -> f32 {
        let prof = self.prof.is_some();
        let t0 = Instant::now();
        if prof {
            self.stream.synchronize().expect("profile sync");
        }
        let st = self.stream.clone();
        let ks = self.k.sq_acc.clone();
        let kz = self.k.vec_zero.clone();
        let mut total = alloc_zeros(&st, 1);
        {
            let mut b = st.launch_builder(&kz);
            b.arg(&mut total);
            let one: usize = 1;
            b.arg(&one);
            unsafe { b.launch(LaunchConfig::for_num_elems(1)) }.expect("zero total");
        }
        // Accumulate sum of squares of every grad tensor into `total[0]`.
        for i in 0..self.g.len() {
            let n = self.lens[i];
            let mut b = st.launch_builder(&ks);
            b.arg(&self.g[i]);
            b.arg(&mut total);
            b.arg(&n);
            let grid = ((n + 255) / 256).min(4096) as u32;
            let cfg = LaunchConfig { grid_dim: (grid, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
            unsafe { b.launch(cfg) }.expect("sq_acc");
        }
        let sq = st.clone_dtoh(&total).expect("read norm")[0];
        let norm = sq.sqrt();
        if max_norm > 0.0 && norm > max_norm {
            let scale = max_norm / (norm + 1e-6);
            let kscl = self.k.vec_scale.clone();
            for i in 0..self.g.len() {
                let n = self.lens[i];
                let mut b = st.launch_builder(&kscl);
                b.arg(&mut self.g[i]);
                b.arg(&scale);
                b.arg(&n);
                unsafe { b.launch(LaunchConfig::for_num_elems(n as u32)) }.expect("clip");
            }
        }
        if prof {
            let host = t0.elapsed().as_secs_f64() * 1000.0;
            let dev = sync_ms(&st);
            self.prof.as_mut().unwrap().clip += host + dev;
        }
        norm
    }

    /// AdamW over every tensor, bias-corrected at step `t`, decoupled wd.
    fn adamw(&mut self, lr: f32, wd: f32, t: u32) {
        let prof = self.prof.is_some();
        let t0 = Instant::now();
        let st = self.stream.clone();
        let ka = self.k.adamw_step.clone();
        let c1 = 1.0 - B1.powi(t as i32);
        let c2 = 1.0 - B2.powi(t as i32);
        for i in 0..self.w.len() {
            let n = self.lens[i];
            let mut b = st.launch_builder(&ka);
            b.arg(&mut self.w[i]);
            b.arg(&self.g[i]);
            b.arg(&mut self.m[i]);
            b.arg(&mut self.v[i]);
            b.arg(&lr);
            b.arg(&B1);
            b.arg(&B2);
            b.arg(&EPS);
            b.arg(&wd);
            b.arg(&c1);
            b.arg(&c2);
            b.arg(&n);
            unsafe { b.launch(LaunchConfig::for_num_elems(n as u32)) }.expect("adamw");
        }
        if prof {
            let host = t0.elapsed().as_secs_f64() * 1000.0;
            let dev = sync_ms(&st);
            self.prof.as_mut().unwrap().adamw += host + dev;
        }
    }
}


// ══════════════════════════════════════════════════════════════════════════════
// main — Phase 5.1 smoke test on the T4.
// ══════════════════════════════════════════════════════════════════════════════
fn main() {
    match run() {
        Ok(()) => {
            println!("T4_ASCENT_OK");
        }
        Err(e) => {
            eprintln!("T4_ASCENT_FAILED: {e}");
            std::process::exit(1);
        }
    }
}

/// Load the shard + build the model + run the CPU reference. Shared by both the
/// CPU-only validation path and the GPU parity path (same weights, same batch).
fn load_and_reference() -> Result<(Vec<Tensor>, Vec<u32>, f32), String> {
    let shard = std::env::var("ATLAS_SHARD")
        .unwrap_or_else(|_| "/kaggle/input/atlas-domain-v11/mixed_train.shard.bin".to_string());
    let tokens = load_shard_tokens(&shard).map_err(|e| format!("shard {shard}: {e}"))?;
    println!("shard_tokens {}", tokens.len());
    if tokens.len() < SEQ + 1 {
        return Err(format!("shard too short: {} tokens", tokens.len()));
    }
    let (mut tensors, _meta) = init_model(1337);
    let mut params = 0usize;
    for t in &tensors {
        params += t.host.len();
    }
    println!("model_params {params}");
    // CPU reference loss on the first segment (bit-faithful scalar port).
    let seg = &tokens[..SEQ];
    let cpu_loss = cpu_forward_loss(&tensors, seg);
    println!("cpu_reference_loss {cpu_loss:.6}");
    Ok((tensors, tokens, cpu_loss))
}

/// CPU-only validation: exercises the scalar reference with no CUDA at all. This
/// is how the parity baseline gets proven on a box whose only GPU is wedged.
fn run_cpu_only() -> Result<(), String> {
    let (_tensors, _tokens, cpu_loss) = load_and_reference()?;
    println!(
        "ATLAS_CPU_ONLY done (loss {cpu_loss:.6}, expected ~ln({VOCAB}) = {:.6})",
        (VOCAB as f32).ln()
    );
    Ok(())
}

// ══════════════════════════════════════════════════════════════════════════════
// OPERATION "FIRST WORD" — the generation bridge (ATLAS_GENERATE).
//
// The training engine could only MEASURE loss; it had no way to SAMPLE. This path
// exposes the next-token distribution at the final position using the SAME scalar
// forward math as `cpu_forward_loss` (the mirror the GPU loss is proven equal to at
// 1e-6), then samples with temperature + top-p and DECODES with the exact BPE
// tokenizer the shard was packed with.
//
// It is CPU-only and branches before ANY CUDA init, so it runs on the local box
// (whose GPU is wedged) as well as on Kaggle. It reads only the `w` buffers of an
// ATLASCKPT1 file — AdamW moments are irrelevant to inference — but still verifies
// the FNV trailer, so a truncated checkpoint is refused, not silently noised.
//
// HONESTY GATE: absent ATLAS_CKPT the weights are a FRESH INIT — the ids and text
// are then meaningless by construction and every line says PLUMBING ONLY. A real
// "first word" requires the trained checkpoint.
// ══════════════════════════════════════════════════════════════════════════════

fn env_f32(key: &str, def: f32) -> f32 {
    std::env::var(key).ok().and_then(|v| v.parse::<f32>().ok()).unwrap_or(def)
}

/// Top-level env→usize reader for the generation bridge. (`run_gpu` keeps its own
/// local closure of the same name; there it shadows this — no behaviour change.)
fn env_usize(key: &str, def: usize) -> usize {
    std::env::var(key).ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(def)
}

/// All-position residual stream after LAYERS blocks — the trunk shared by the loss
/// mirror and the sampler. Kept as a SEPARATE function (not folded into
/// `cpu_forward_loss`) so the proven loss path is not disturbed by adding
/// inference; the loop body is a verbatim copy of that path.
fn cpu_trunk(t: &[Tensor], tokens: &[u32]) -> (Vec<f32>, usize) {
    let s = tokens.len().min(SEQ);
    let mut x = vec![0.0f32; s * D];
    for i in 0..s {
        let tok = (tokens[i] as usize).min(VOCAB - 1);
        x[i * D..(i + 1) * D].copy_from_slice(&t[0].host[tok * D..(tok + 1) * D]);
    }
    for l in 0..LAYERS {
        let b = 1 + l * 9;
        let n1 = cpu_rms(&x, &t[b].host, s, D);
        let mut q = cpu_matmul(&n1, &t[b + 2].host, s, D, D);
        let mut k = cpu_matmul(&n1, &t[b + 3].host, s, D, D);
        let vv = cpu_matmul(&n1, &t[b + 4].host, s, D, D);
        cpu_rope(&mut q, s);
        cpu_rope(&mut k, s);
        let attn = cpu_attention(&q, &k, &vv, s);
        let mut xm = cpu_matmul(&attn, &t[b + 5].host, s, D, D);
        for i in 0..s * D { xm[i] += x[i]; }
        let n2 = cpu_rms(&xm, &t[b + 1].host, s, D);
        let g = cpu_matmul(&n2, &t[b + 6].host, s, D, H);
        let u = cpu_matmul(&n2, &t[b + 7].host, s, D, H);
        let mut gate = vec![0.0f32; s * H];
        for i in 0..s * H {
            let gi = g[i];
            let sig = 1.0 / (1.0 + fast_exp(-gi));
            gate[i] = gi * sig * u[i];
        }
        x = cpu_matmul(&gate, &t[b + 8].host, s, H, D);
        for i in 0..s * D { x[i] += xm[i]; }
    }
    (x, s)
}

/// Next-token logits at the FINAL position of `tokens`.
fn cpu_forward_logits(t: &[Tensor], tokens: &[u32]) -> Vec<f32> {
    let (x, s) = cpu_trunk(t, tokens);
    let lf = 1 + LAYERS * 9;
    let last = cpu_rms(&x[(s - 1) * D..s * D], &t[lf].host, 1, D);
    let wout = &t[lf + 1].host;
    let mut logits = vec![0.0f32; VOCAB];
    for i in 0..VOCAB {
        let mut acc = 0.0f32;
        for j in 0..D { acc += last[j] * wout[i * D + j]; }
        logits[i] = acc;
    }
    logits
}

/// Read ONLY the `w` buffers from an ATLASCKPT1 file into host tensors shaped by
/// `init_model` (the single source of truth for tensor order and sizes). The FNV
/// trailer is still verified over w+m+v, so corruption anywhere in the file — not
/// just in the weights — is caught before a single token is sampled.
fn load_checkpoint_weights(path: &str) -> Result<(Vec<Tensor>, u64, u64), String> {
    use std::io::Read;
    let file = std::fs::File::open(path).map_err(|e| format!("gen ckpt open {path}: {e}"))?;
    let mut r = std::io::BufReader::new(file);
    let io = |e: std::io::Error| format!("gen ckpt read: {e}");
    let mut magic = [0u8; 12];
    r.read_exact(&mut magic).map_err(io)?;
    if &magic != CKPT_MAGIC {
        return Err(format!("gen ckpt: bad magic in {path} (not ATLASGPCKPT1)"));
    }
    let mut b4 = [0u8; 4];
    let mut b8 = [0u8; 8];
    r.read_exact(&mut b4).map_err(io)?;
    let ver = u32::from_le_bytes(b4);
    if ver != 1 {
        return Err(format!("gen ckpt: unsupported version {ver}"));
    }
    r.read_exact(&mut b8).map_err(io)?;
    let step = u64::from_le_bytes(b8);
    r.read_exact(&mut b8).map_err(io)?;
    let ntok = u64::from_le_bytes(b8);
    r.read_exact(&mut b8).map_err(io)?;
    let nt = u64::from_le_bytes(b8) as usize;

    let (mut tensors, _meta) = init_model(0);
    if nt != tensors.len() {
        return Err(format!("gen ckpt: tensor count {nt} != model {}", tensors.len()));
    }
    let mut hash = FNV_SEED;
    for i in 0..nt {
        r.read_exact(&mut b8).map_err(io)?;
        let len = u64::from_le_bytes(b8) as usize;
        if len != tensors[i].host.len() {
            return Err(format!(
                "gen ckpt: tensor {i} ({}) len {len} != model {}",
                tensors[i].name,
                tensors[i].host.len()
            ));
        }
        let mut buf = vec![0u8; len * 4];
        r.read_exact(&mut buf).map_err(io)?;
        hash = fnv1a64(hash, &buf);
        tensors[i].host = bytes_to_f32(&buf);
        // m, v — feed the integrity hash but are NOT kept: inference has no use
        // for optimizer state, and holding it would triple the resident memory.
        for _ in 0..2 {
            r.read_exact(&mut buf).map_err(io)?;
            hash = fnv1a64(hash, &buf);
        }
    }
    r.read_exact(&mut b8).map_err(io)?;
    let hash_ck = u64::from_le_bytes(b8);
    if hash_ck != hash {
        return Err(format!(
            "gen ckpt: integrity hash mismatch (file {hash_ck:#018x} vs computed {hash:#018x})"
        ));
    }
    Ok((tensors, step, ntok))
}

/// Parse an `id<space>hexbytes` decode table (see src/export_vocab.rs). Any id the
/// table omits decodes to NOTHING — never to guessed bytes — so a tokenizer
/// mismatch surfaces as missing text, not as confidently-wrong text.
fn load_vocab_table(path: &str) -> Result<Vec<Vec<u8>>, String> {
    let txt = std::fs::read_to_string(path).map_err(|e| format!("gen vocab {path}: {e}"))?;
    let mut table: Vec<Vec<u8>> = vec![Vec::new(); VOCAB];
    let mut present = 0usize;
    for (n, line) in txt.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let mut it = line.split_whitespace();
        let id_s = it.next().ok_or_else(|| format!("gen vocab line {}: no id", n + 1))?;
        let hex = it.next().unwrap_or("");
        let id: usize = id_s
            .parse()
            .map_err(|_| format!("gen vocab line {}: bad id {id_s:?}", n + 1))?;
        if id >= VOCAB {
            return Err(format!("gen vocab line {}: id {id} >= VOCAB {VOCAB}", n + 1));
        }
        if hex.len() % 2 != 0 {
            return Err(format!("gen vocab line {}: odd hex length {}", n + 1, hex.len()));
        }
        let hb = hex.as_bytes();
        let mut bytes = Vec::with_capacity(hb.len() / 2);
        for p in (0..hb.len()).step_by(2) {
            let hi = (hb[p] as char)
                .to_digit(16)
                .ok_or_else(|| format!("gen vocab line {}: bad hex", n + 1))?;
            let lo = (hb[p + 1] as char)
                .to_digit(16)
                .ok_or_else(|| format!("gen vocab line {}: bad hex", n + 1))?;
            bytes.push((hi * 16 + lo) as u8);
        }
        table[id] = bytes;
        present += 1;
    }
    if present == 0 {
        return Err(format!("gen vocab {path}: table is empty"));
    }
    println!("gen_vocab ids_present {present}/{VOCAB}");
    Ok(table)
}

/// Temperature + nucleus (top-p) sampling. Deterministic given the RNG. top_p >= 1
/// keeps the full support; a tiny temperature approaches greedy. `Rng` is the
/// engine's own xorshift, so a seed reproduces a sample exactly.
fn sample_top_p(logits: &[f32], temperature: f32, top_p: f32, rng: &mut Rng) -> usize {
    let temp = if temperature > 1e-4 { temperature } else { 1e-4 };
    let mx = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut probs: Vec<f32> = logits.iter().map(|&l| fast_exp((l - mx) / temp)).collect();
    let sum: f32 = probs.iter().sum();
    if !(sum > 0.0) {
        return 0;
    }
    for p in probs.iter_mut() {
        *p /= sum;
    }
    let mut idx: Vec<usize> = (0..probs.len()).collect();
    idx.sort_by(|&a, &b| probs[b].partial_cmp(&probs[a]).unwrap_or(std::cmp::Ordering::Equal));
    let full = top_p <= 0.0 || top_p >= 1.0;
    let mut keep: Vec<usize> = Vec::new();
    let mut cum = 0.0f32;
    for &i in &idx {
        keep.push(i);
        cum += probs[i];
        if !full && cum >= top_p {
            break;
        }
    }
    let ksum: f32 = keep.iter().map(|&i| probs[i]).sum();
    let mut r = rng.unit() * ksum;
    for &i in &keep {
        r -= probs[i];
        if r <= 0.0 {
            return i;
        }
    }
    *keep.last().unwrap()
}


/// CPU twin of `save_checkpoint` — writes the SAME byte layout (magic, version,
/// step, shard_tokens, tensor count, per-tensor len + w/m/v, FNV trailer) but from
/// host tensors, with no CUDA. First moments / second moments are written as
/// zeros: they are irrelevant to what the generation bridge reads, and zeroing
/// them keeps the format total so the loader's hash path is still fully exercised.
fn write_checkpoint_weights(
    path: &str,
    tensors: &[Tensor],
    step: u64,
    ntok: u64,
) -> Result<(), String> {
    use std::io::Write;
    let file = std::fs::File::create(path).map_err(|e| format!("gen ckpt create {path}: {e}"))?;
    let mut w = std::io::BufWriter::new(file);
    let io = |e: std::io::Error| format!("gen ckpt write: {e}");
    w.write_all(CKPT_MAGIC).map_err(io)?;
    w.write_all(&1u32.to_le_bytes()).map_err(io)?;
    w.write_all(&step.to_le_bytes()).map_err(io)?;
    w.write_all(&ntok.to_le_bytes()).map_err(io)?;
    w.write_all(&(tensors.len() as u64).to_le_bytes()).map_err(io)?;
    let mut hash = FNV_SEED;
    for t in tensors {
        let nb = t.host.len() * 4;
        w.write_all(&(t.host.len() as u64).to_le_bytes()).map_err(io)?;
        let mut wbytes = Vec::with_capacity(nb);
        for &v in &t.host {
            wbytes.extend_from_slice(&v.to_le_bytes());
        }
        w.write_all(&wbytes).map_err(io)?;
        hash = fnv1a64(hash, &wbytes);
        let zeros = vec![0u8; nb];
        for _ in 0..2 {
            w.write_all(&zeros).map_err(io)?;
            hash = fnv1a64(hash, &zeros);
        }
    }
    w.write_all(&hash.to_le_bytes()).map_err(io)?;
    w.flush().map_err(io)?;
    Ok(())
}

/// GEN_SELFTEST — a closed round-trip gate for the generation bridge's checkpoint
/// path, runnable with no GPU and no trained artifact:
///   1. write a synthetic checkpoint from a fresh init,
///   2. load it back and require a BIT-IDENTICAL weight round trip,
///   3. corrupt the trailer   -> the loader MUST refuse,
///   4. corrupt the payload   -> the loader MUST refuse.
/// A loader that accepts a truncated file is worse than no loader: it would turn
/// a broken checkpoint into confident nonsense.
fn run_generate_selftest() -> Result<(), String> {
    let dir = std::env::temp_dir();
    let good = dir.join("atlas_gen_selftest.bin").to_string_lossy().to_string();
    let bad = dir.join("atlas_gen_selftest_bad.bin").to_string_lossy().to_string();

    let (tensors, _meta) = init_model(7);
    let params: usize = tensors.iter().map(|t| t.host.len()).sum();
    println!("GEN_SELFTEST writing {good} (tensors {}, params {params})", tensors.len());
    write_checkpoint_weights(&good, &tensors, 12345, 999_999)?;

    let (back, step, ntok) = load_checkpoint_weights(&good)?;
    if back.len() != tensors.len() {
        return Err(format!("GEN_SELFTEST tensor count changed {} -> {}", tensors.len(), back.len()));
    }
    let mut max_abs = 0.0f32;
    for (a, b) in tensors.iter().zip(back.iter()) {
        if a.host.len() != b.host.len() {
            return Err(format!("GEN_SELFTEST len mismatch on {}", a.name));
        }
        for (x, y) in a.host.iter().zip(b.host.iter()) {
            max_abs = max_abs.max((x - y).abs());
        }
    }
    println!(
        "GEN_SELFTEST roundtrip step {step} ntok {ntok} tensors {} max_abs_diff {max_abs:e}",
        back.len()
    );
    if max_abs != 0.0 {
        return Err(format!("GEN_SELFTEST round trip is NOT lossless: {max_abs:e}"));
    }

    // 3. trailer corruption must be refused.
    let mut bytes = std::fs::read(&good).map_err(|e| format!("GEN_SELFTEST read: {e}"))?;
    let last = bytes.len() - 1;
    bytes[last] ^= 0xFF;
    std::fs::write(&bad, &bytes).map_err(|e| format!("GEN_SELFTEST write: {e}"))?;
    match load_checkpoint_weights(&bad) {
        Ok(_) => return Err("GEN_SELFTEST FAIL: corrupted trailer was ACCEPTED".into()),
        Err(e) => println!("GEN_SELFTEST corrupt-trailer refused ok: {e}"),
    }

    // 4. payload corruption must be refused.
    let mut bytes2 = std::fs::read(&good).map_err(|e| format!("GEN_SELFTEST read2: {e}"))?;
    let mid = bytes2.len() / 2;
    bytes2[mid] ^= 0x01;
    std::fs::write(&bad, &bytes2).map_err(|e| format!("GEN_SELFTEST write2: {e}"))?;
    match load_checkpoint_weights(&bad) {
        Ok(_) => return Err("GEN_SELFTEST FAIL: corrupted payload was ACCEPTED".into()),
        Err(e) => println!("GEN_SELFTEST corrupt-payload refused ok: {e}"),
    }

    let _ = std::fs::remove_file(&good);
    let _ = std::fs::remove_file(&bad);
    println!("GEN_SELFTEST_PASS tensors={} params={params}", back.len());
    Ok(())
}

/// ids -> text via the decode table. Pieces are concatenated as BYTES first and
/// interpreted as UTF-8 once — a BPE piece may split a multi-byte character, so
/// decoding each piece independently would corrupt exactly those characters.
fn decode_ids(vocab: &[Vec<u8>], ids: &[u32]) -> String {
    let mut bytes: Vec<u8> = Vec::new();
    for &id in ids {
        if let Some(b) = vocab.get(id as usize) {
            bytes.extend_from_slice(b);
        }
    }
    String::from_utf8_lossy(&bytes).into_owned()
}

/// Operation "FIRST WORD" driver. Reads a checkpoint + the fingerprint-verified
/// decode table, seeds the context from a REAL shard prefix (so no encoder is
/// needed — the prompt is genuine contiguous corpus tokens), probes what the model
/// expects next, then samples `ATLAS_GEN_TOKENS` tokens and prints the text.
fn run_generate() -> Result<(), String> {
    let shard = std::env::var("ATLAS_SHARD")
        .unwrap_or_else(|_| "data/corpus/wikitext103.shard.bin".to_string());
    let vocab_path = std::env::var("ATLAS_VOCAB")
        .unwrap_or_else(|_| "data/tok8000/atlas_vocab.txt".to_string());
    let prompt_len = env_usize("ATLAS_PROMPT_TOKENS", 128).max(1);
    let gen_len = env_usize("ATLAS_GEN_TOKENS", 64).max(1);
    let temperature = env_f32("ATLAS_TEMPERATURE", 0.9);
    let top_p = env_f32("ATLAS_TOP_P", 0.95);
    let seed = env_usize("ATLAS_SEED", 20261013) as u64;

    let tokens = load_shard_tokens(&shard).map_err(|e| format!("gen shard {shard}: {e}"))?;
    if tokens.is_empty() {
        return Err(format!("gen shard {shard}: no tokens"));
    }
    println!("gen_shard {shard} tokens {}", tokens.len());

    let ckpt = std::env::var("ATLAS_CKPT")
        .ok()
        .filter(|p| !p.is_empty() && std::path::Path::new(p).exists());
    let (tensors, provenance) = match &ckpt {
        Some(p) => {
            let (t, step, ntok) = load_checkpoint_weights(p)?;
            println!("gen_ckpt step {step} shard_tokens {ntok} tensors {}", t.len());
            (t, format!("checkpoint {p} (step {step})"))
        }
        None => {
            eprintln!("WARN GENERATE_NO_CKPT: ATLAS_CKPT absent/unreadable -> FRESH INIT.");
            eprintln!("WARN The ids and text below are PLUMBING ONLY (untrained weights).");
            (init_model(1337).0, "fresh_init(1337) PLUMBING-ONLY".to_string())
        }
    };

    let vocab = load_vocab_table(&vocab_path)?;

    let p = prompt_len.min(tokens.len().saturating_sub(1)).max(1);
    let prompt_ids: Vec<u32> = tokens[..p].to_vec();
    let mut window: Vec<u32> = prompt_ids.clone();
    let mut rng = Rng(seed ^ 0x9e37_79b9_7f4a_7c15);

    // Show the INPUT too: the shard carries ids only, so decoding the prompt with
    // the same table is independent proof that the table and the shard share ONE
    // vocabulary (readable corpus text) rather than merely plausible-looking ids.
    println!("GENERATE prompt_text {:?}", decode_ids(&vocab, &prompt_ids));

    // Before it says anything, what does the model EXPECT? Top-8 at the prompt's
    // final position is the clearest single readout of "the murmur".
    let probe = cpu_forward_logits(&tensors, &window);
    let mut order: Vec<usize> = (0..VOCAB).collect();
    order.sort_by(|&a, &b| probe[b].partial_cmp(&probe[a]).unwrap_or(std::cmp::Ordering::Equal));
    print!("gen_probe_top8");
    for &i in order.iter().take(8) {
        let shown: String = vocab[i]
            .iter()
            .take(12)
            .map(|&x| if x.is_ascii_graphic() || x == b' ' { x as char } else { '.' })
            .collect();
        print!(" [{} {:?}]", i, shown);
    }
    println!();

    let mut out_ids: Vec<u32> = Vec::with_capacity(gen_len);
    for _ in 0..gen_len {
        let logits = cpu_forward_logits(&tensors, &window);
        let id = sample_top_p(&logits, temperature, top_p, &mut rng) as u32;
        out_ids.push(id);
        window.push(id);
        if window.len() > SEQ {
            let drop = window.len() - SEQ;
            window.drain(0..drop);
        }
    }

    // Decode the WHOLE byte stream, not each piece alone: a BPE piece may split a
    // multi-byte UTF-8 character, so only the concatenation is valid text.
    let text = decode_ids(&vocab, &out_ids);

    println!("GENERATE provenance {provenance}");
    println!(
        "GENERATE params prompt_len {p} gen_len {gen_len} temperature {temperature} top_p {top_p} seed {seed}"
    );
    println!("GENERATE prompt_ids {prompt_ids:?}");
    println!("GENERATE new_ids {out_ids:?}");
    println!("FIRST_WORD: {text}");
    println!("GENERATE_OK");
    Ok(())
}


/// Top-level entry. CPU-only mode must branch before ANY CUDA init, since the
/// local box's only device is wedged (CUDA_ERROR_NO_DEVICE on context create).
fn run() -> Result<(), String> {
    if std::env::var("ATLAS_CPU_ONLY").is_ok() {
        return run_cpu_only();
    }
    // OPERATION "FIRST WORD": the generation bridge. Also CPU-only, so it must
    // branch before ANY CUDA init for the same reason as ATLAS_CPU_ONLY.
    if std::env::var("ATLAS_GENERATE").is_ok() {
        return run_generate();
    }
    // The generation checkpoint path's own closed gate (write/load/corrupt).
    if std::env::var("ATLAS_GEN_SELFTEST").is_ok() {
        return run_generate_selftest();
    }

    // ── Device ────────────────────────────────────────────────────────────────
    let count = CudaContext::device_count().map_err(|e| format!("driver: {e}"))?;
    if count < 1 {
        return Err("no CUDA devices".into());
    }
    let ctx = CudaContext::new(0).map_err(|e| format!("context: {e}"))?;
    let name = ctx.name().map_err(|e| format!("name: {e}"))?;
    let major = ctx
        .attribute(cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)
        .map_err(|e| format!("cc: {e}"))?;
    let minor = ctx
        .attribute(cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)
        .map_err(|e| format!("cc: {e}"))?;
    println!("device {name} cc {major}.{minor}");
    let vram_total_mb = {
        let (_, t) = cudarc::driver::result::mem_get_info().map_err(|e| format!("mem: {e}"))?;
        t / (1024 * 1024)
    };
    let vram_free0_mb = {
        let (f, _) = cudarc::driver::result::mem_get_info().map_err(|e| format!("mem: {e}"))?;
        f / (1024 * 1024)
    };
    println!("vram_total_mb {vram_total_mb} vram_free_before_mb {vram_free0_mb}");

    // X-RAY: per-layer differential vs CPU mirror, then exit (no training).
    // The ce_allpos_bwd target bug stays LIVE — we observe its pristine trace.
    if std::env::var("ATLAS_XRAY").is_ok() {
        let shard = std::env::var("ATLAS_SHARD")
            .unwrap_or_else(|_| "/kaggle/input/atlas-domain-v11/mixed_train.shard.bin".to_string());
        let tokens = load_shard_tokens(&shard).map_err(|e| format!("shard {shard}: {e}"))?;
        return run_xray(&ctx, &tokens);
    }

    // GRADIENT PARITY GATE: grade the DERIVATIVE before spending compute on it.
    if std::env::var("ATLAS_GRADCHECK").is_ok() {
        let shard = std::env::var("ATLAS_SHARD")
            .unwrap_or_else(|_| "/kaggle/input/atlas-domain-v11/mixed_train.shard.bin".to_string());
        let tokens = load_shard_tokens(&shard).map_err(|e| format!("shard {shard}: {e}"))?;
        return run_gradcheck(&ctx, &tokens);
    }

    run_gpu(&ctx, vram_total_mb as u64)
}

// ══════════════════════════════════════════════════════════════════════════════
// PHASE 5.2 — ENDURANCE: data streaming, LR schedule, checkpoint/resume, telemetry.
// The engine is certified (parity 1e-6, gradients graded to 0.078%); from here on
// the only enemies are time, non-determinism across sessions, and silent drift.
// ══════════════════════════════════════════════════════════════════════════════

/// Reinterpret f32 data as bytes for bulk file writes (f32 is POD, no padding).
fn f32_as_bytes(x: &[f32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(x.as_ptr() as *const u8, x.len() * 4) }
}

/// Port of `src/train/optimizer.rs::lr_at` — linear warmup then cosine decay.
/// Identical formula so a GPU run and a CPU run share ONE schedule definition.
fn lr_at(step: u32, base_lr: f32, warmup: u32, total: u32) -> f32 {
    if warmup > 0 && step < warmup {
        return base_lr * (step as f32 + 1.0) / warmup as f32;
    }
    if total <= warmup {
        return base_lr;
    }
    let progress = ((step - warmup) as f32 / (total - warmup) as f32).min(1.0);
    0.5 * base_lr * (1.0 + (std::f32::consts::PI * progress).cos())
}

/// Start indices of the segments `segments_of` yields: contiguous, non-overlapping,
/// order-preserving, dropping a trailing single token that admits no prediction.
/// Mirrors `src/train/mod.rs::segments_of` exactly so the GPU walks the stream the
/// same way the CPU trainer does.
fn segment_starts(len: usize, seq: usize) -> Vec<usize> {
    let mut out = Vec::new();
    if seq < 2 {
        return out;
    }
    let mut i = 0usize;
    while i + 1 < len {
        let end = (i + seq).min(len);
        if end - i >= 2 {
            out.push(i);
        }
        i = end;
    }
    out
}

/// Deterministic per-epoch shuffle order. Being a pure function of (n, seed, epoch)
/// it is REPRODUCIBLE ACROSS SESSIONS — which is what makes mid-epoch resume exact:
/// a restarted process regenerates the same order instead of a fresh random one.
fn epoch_order(n: usize, seed: u64, epoch: u64) -> Vec<usize> {
    let mut order: Vec<usize> = (0..n).collect();
    let mut rng = Rng(seed ^ 0x9e37_79b9_7f4a_7c15 ^ epoch.wrapping_mul(0x2545_f491_4f6c_dd1d));
    for i in (1..n).rev() {
        let j = (rng.next() % (i as u64 + 1)) as usize;
        order.swap(i, j);
    }
    order
}

/// Little-endian f32 decode for checkpoint restore.
fn bytes_to_f32(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

const CKPT_MAGIC: &[u8; 12] = b"ATLASGPCKPT1";

/// FNV-1a (64-bit) over raw bytes — used to detect a truncated or corrupted
/// checkpoint at restore time. A silently corrupted resume is the worst possible
/// failure mode: it would keep training on nonsense with no error anywhere.
fn fnv1a64(state: u64, b: &[u8]) -> u64 {
    let mut h = state;
    for &x in b {
        h ^= x as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

const FNV_SEED: u64 = 0xcbf2_9ce4_8422_2325;

/// Persist weights + BOTH AdamW moment buffers + the global step. Saving `m` and `v`
/// is what makes resume bit-faithful: without them the second-moment estimate
/// restarts at zero and the run silently changes trajectory (a fresh warmup, not a
/// continuation). The shard token count is recorded so a resume against a DIFFERENT
/// dataset is refused rather than silently accepted.
fn save_checkpoint(eng: &Engine, path: &str, t: u64, ntok: usize) -> Result<u64, String> {
    use std::io::Write;
    let file = std::fs::File::create(path).map_err(|e| format!("ckpt create {path}: {e}"))?;
    let mut w = std::io::BufWriter::new(file);
    let io = |e: std::io::Error| format!("ckpt write: {e}");
    w.write_all(CKPT_MAGIC).map_err(io)?;
    w.write_all(&1u32.to_le_bytes()).map_err(io)?;
    w.write_all(&t.to_le_bytes()).map_err(io)?;
    w.write_all(&(ntok as u64).to_le_bytes()).map_err(io)?;
    w.write_all(&(eng.w.len() as u64).to_le_bytes()).map_err(io)?;
    let mut bytes = 0u64;
    let mut hash = FNV_SEED;
    for i in 0..eng.w.len() {
        let dw = eng.stream.clone_dtoh(&eng.w[i]).map_err(|e| format!("dtoh w: {e}"))?;
        let dm = eng.stream.clone_dtoh(&eng.m[i]).map_err(|e| format!("dtoh m: {e}"))?;
        let dv = eng.stream.clone_dtoh(&eng.v[i]).map_err(|e| format!("dtoh v: {e}"))?;
        w.write_all(&(dw.len() as u64).to_le_bytes()).map_err(io)?;
        for buf in [&dw, &dm, &dv] {
            let b = f32_as_bytes(buf);
            w.write_all(b).map_err(io)?;
            hash = fnv1a64(hash, b);
            bytes += b.len() as u64;
        }
    }
    // Trailer: integrity hash of everything above. Verified on restore.
    w.write_all(&hash.to_le_bytes()).map_err(io)?;
    w.flush().map_err(io)?;
    Ok(bytes)
}

/// Restore a checkpoint written by `save_checkpoint`. Returns the global step to
/// continue from. Refuses mismatched shard size, tensor count, or tensor lengths.
fn load_checkpoint(eng: &mut Engine, path: &str, ntok: usize) -> Result<u64, String> {
    use std::io::Read;
    let file = std::fs::File::open(path).map_err(|e| format!("ckpt open {path}: {e}"))?;
    let mut r = std::io::BufReader::new(file);
    let io = |e: std::io::Error| format!("ckpt read: {e}");
    let mut magic = [0u8; 12];
    r.read_exact(&mut magic).map_err(io)?;
    if &magic != CKPT_MAGIC {
        return Err(format!("ckpt: bad magic in {path}"));
    }
    let mut b4 = [0u8; 4];
    let mut b8 = [0u8; 8];
    r.read_exact(&mut b4).map_err(io)?;
    let ver = u32::from_le_bytes(b4);
    if ver != 1 {
        return Err(format!("ckpt: unsupported version {ver}"));
    }
    r.read_exact(&mut b8).map_err(io)?;
    let t = u64::from_le_bytes(b8);
    r.read_exact(&mut b8).map_err(io)?;
    let ntok_ck = u64::from_le_bytes(b8);
    if ntok_ck != ntok as u64 {
        // The seal exists so a corpus is never swapped under a checkpoint
        // silently. A curriculum change IS a deliberate swap: the v12 session
        // resumes the v4 weights onto a 2x corpus with a different mixture.
        // Opt in explicitly; the epoch walk restarts on the new shard.
        let allow = std::env::var("ATLAS_ALLOW_SHARD_CHANGE")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false);
        if !allow {
            return Err(format!(
                "ckpt: shard mismatch (ckpt {ntok_ck} tokens vs shard {ntok}) — refusing to \
                 resume (deliberate corpus change? set ATLAS_ALLOW_SHARD_CHANGE=1)"
            ));
        }
        println!(
            "SHARD_CHANGED_OK ckpt {ntok_ck} tokens vs shard {ntok} — explicit \
             ATLAS_ALLOW_SHARD_CHANGE=1; epoch walk restarts on the new shard"
        );
    }
    r.read_exact(&mut b8).map_err(io)?;
    let nt = u64::from_le_bytes(b8) as usize;
    if nt != eng.w.len() {
        return Err(format!("ckpt: tensor count {nt} != engine {}", eng.w.len()));
    }
    let mut hash = FNV_SEED;
    for i in 0..nt {
        r.read_exact(&mut b8).map_err(io)?;
        let len = u64::from_le_bytes(b8) as usize;
        if len != eng.lens[i] {
            return Err(format!("ckpt: tensor {i} len {len} != engine {}", eng.lens[i]));
        }
        let mut buf = vec![0u8; len * 4];
        // weights, then first moment, then second moment — in save order.
        r.read_exact(&mut buf).map_err(io)?;
        hash = fnv1a64(hash, &buf);
        eng.stream
            .memcpy_htod(&bytes_to_f32(&buf), &mut eng.w[i])
            .map_err(|e| format!("upload w: {e}"))?;
        r.read_exact(&mut buf).map_err(io)?;
        hash = fnv1a64(hash, &buf);
        eng.stream
            .memcpy_htod(&bytes_to_f32(&buf), &mut eng.m[i])
            .map_err(|e| format!("upload m: {e}"))?;
        r.read_exact(&mut buf).map_err(io)?;
        hash = fnv1a64(hash, &buf);
        eng.stream
            .memcpy_htod(&bytes_to_f32(&buf), &mut eng.v[i])
            .map_err(|e| format!("upload v: {e}"))?;
    }
    // Trailer check: refuse to continue from a truncated or corrupted file.
    r.read_exact(&mut b8).map_err(io)?;
    let hash_ck = u64::from_le_bytes(b8);
    if hash_ck != hash {
        return Err(format!(
            "ckpt: integrity hash mismatch (file {hash_ck:#018x} vs computed {hash:#018x}) — refusing to resume"
        ));
    }
    eng.stream.synchronize().map_err(|e| format!("sync: {e}"))?;
    Ok(t)
}

/// ══════════════════════════════════════════════════════════════════════════════
/// GRADIENT PARITY GATE — the seal on backprop.
///
/// A proven forward pass (X-Ray 12/12 + loss parity 1e-6) is NOT evidence that the
/// backward pass is correct: a swapped backward-GEMM transpose or a missing 1/n
/// still descends — just toward the wrong place. This gate grades the DERIVATIVE:
///   A. dlogits identity — the CE gradient must equal (softmax - onehot)/n; host
///      recomputation from the GPU logits is diffed elementwise, plus the row-sum
///      invariant (sum_j dlogits = 0) and exactly one negative entry per row.
///   B. finite-difference probe — central differences (eps = 1e-3, the CPU repo's
///      own convention) across EVERY weight class, evaluated by the f64 oracle
///      against the analytic gradient the GPU left in `self.g`. This exercises the
///      whole chain at once: CE -> head -> every backward GEMM/transpose ->
///      activation derivatives -> embedding scatter. The GPU's own f32 FD is
///      reported alongside as a noisier second opinion.
///   C. AdamW unit test at t=1, where bias correction collapses to m_hat = g,
///      v_hat = g^2, so the update is analytically known. Then the grad-clip
///      scaling mechanism is verified directly.
///
/// A SHORT SEGMENT (default 16 tokens) is deliberate: the engine's own p-row mean
/// CE *is* that loss (same code path, parity-verified), and it makes the f64 oracle
/// ~100 MFLOP instead of ~1 GFLOP, so dozens of probes stay cheap.
/// ══════════════════════════════════════════════════════════════════════════════
fn run_gradcheck(ctx: &Arc<CudaContext>, tokens: &[u32]) -> Result<(), String> {
    let gseg = std::env::var("ATLAS_GC_SEG")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(16);
    let s = gseg.min(tokens.len()).min(SEQ);
    assert!(s >= 3, "gradcheck segment too short");
    let seg = &tokens[..s];
    let p = s - 1;
    println!("GRADCHECK segment_len {s} (SEQ={SEQ}) p={p}");

    let (mut tensors, _meta) = init_model(1337);
    let mut eng = Engine::new(ctx, &tensors, SEQ);
    eng.stream.synchronize().map_err(|e| format!("sync: {e}"))?;

    // One pristine forward + backward: this is the analytic gradient under test.
    eng.zero_grads();
    eng.forward(seg);
    let loss0 = eng.read_loss();
    eng.backward(seg);
    eng.stream.synchronize().map_err(|e| format!("sync: {e}"))?;
    let oracle_loss = cpu_forward_loss_f64(&tensors, seg);
    println!(
        "gc_loss_gpu {loss0:.7}  gc_loss_oracle_f64 {oracle_loss:.7}  abs_diff {:.3e}",
        (loss0 as f64 - oracle_loss).abs()
    );
    let mut pass = true;

    // ── A. dlogits identity ───────────────────────────────────────────────────
    println!("── A. dlogits identity =(softmax - onehot)/n ──");
    {
        let dg = eng.stream.clone_dtoh(&eng.dlogits).map_err(|e| format!("dtoh dlogits: {e}"))?;
        let lg = eng.stream.clone_dtoh(&eng.logits).map_err(|e| format!("dtoh logits: {e}"))?;
        let n = p as f32;
        let mut worst_sum = 0.0f32;
        let mut worst_elem = 0.0f32;
        let mut bad_sign = 0usize;
        for r in 0..p {
            let row = &dg[r * VOCAB..(r + 1) * VOCAB];
            let rsum: f32 = row.iter().sum();
            worst_sum = worst_sum.max(rsum.abs());
            if row.iter().filter(|&&x| x < 0.0).count() != 1 { bad_sign += 1; }
            if r < 4 {
                // Host recomputation of the same quantity from the GPU's own logits.
                let lrow = &lg[r * VOCAB..(r + 1) * VOCAB];
                let mx = lrow.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let sum: f32 = lrow.iter().map(|&v| (v - mx).exp()).sum();
                let lse = mx + sum.ln();
                let tgt = (seg[r + 1] as usize).min(VOCAB - 1);
                for j in 0..VOCAB {
                    let mut e = (lrow[j] - lse).exp() / n;
                    if j == tgt { e -= 1.0 / n; }
                    worst_elem = worst_elem.max((e - row[j]).abs());
                }
            }
        }
        let ok = worst_sum < 1e-3 && worst_elem < 1e-5 && bad_sign == 0;
        pass &= ok;
        println!("  max |sum_row dlogits|      = {worst_sum:.3e}  (must be ~0)");
        println!("  max |dlogits - host calc|  = {worst_elem:.3e}  (rows 0..4)");
        println!("  rows with != 1 negative    = {bad_sign}");
        println!("  GATE_A {}", if ok { "PASS" } else { "FAIL" });
    }

    // ── B. finite-difference probe across every weight class ──────────────────
    println!("── B. finite-difference probe (eps=1e-3, f64 oracle) ──");
    let classes: Vec<(usize, &str)> = vec![
        (0, "embed"),
        (1 + 0 * 9, "L0.rms1"),
        (1 + 0 * 9 + 2, "L0.wq"),
        (1 + 0 * 9 + 5, "L0.wo"),
        (1 + 0 * 9 + 6, "L0.w1"),
        (1 + 0 * 9 + 8, "L0.w2"),
        (1 + 11 * 9, "L11.rms1"),
        (1 + 11 * 9 + 2, "L11.wq"),
        (1 + 11 * 9 + 5, "L11.wo"),
        (1 + 11 * 9 + 6, "L11.w1"),
        (1 + 11 * 9 + 8, "L11.w2"),
        (1 + LAYERS * 9, "rms_final"),
        (2 + LAYERS * 9, "output_proj"),
    ];
    let eps = 1e-3f32;
    let mut checks = 0usize;
    let mut gated = 0usize;
    let mut over = 0usize;
    let mut worst_rel = 0.0f32;
    let mut worst_desc = String::new();
    for (t, name) in classes {
        let g = eng.stream.clone_dtoh(&eng.g[t]).map_err(|e| format!("dtoh g: {e}"))?;
        let n = g.len();
        assert_eq!(n, tensors[t].host.len(), "grad/weight length mismatch on {name}");
        // Peak-gradient element plus two evenly spaced samples. The latter also
        // verify gradients are ZERO where they must be (e.g. untouched embed rows).
        // The three LARGEST |g| elements. A random index (e.g. an untouched
        // embedding row) has g == 0 and grades nothing — this keeps every probe
        // numerically resolvable, and probes three different high-gradient
        // directions per tensor instead of one.
        let mut top: [usize; 3] = [0, 0, 0];
        let mut tops: [f32; 3] = [f32::NEG_INFINITY; 3];
        for (i, &v) in g.iter().enumerate() {
            let a = v.abs();
            if a > tops[0] {
                tops[2] = tops[1]; top[2] = top[1];
                tops[1] = tops[0]; top[1] = top[0];
                tops[0] = a; top[0] = i;
            } else if a > tops[1] {
                tops[2] = tops[1]; top[2] = top[1];
                tops[1] = a; top[1] = i;
            } else if a > tops[2] {
                tops[2] = a; top[2] = i;
            }
        }
        // Embedding structural check: the scatter must touch EXACTLY the rows whose
        // tokens act as INPUTS to a loss row — positions 0..p-1. The LAST token is
        // only a target (it feeds loss row p, which does not exist), so its row
        // correctly receives zero gradient unless it repeats among the input
        // positions. Expecting every distinct token made the gate data-dependent:
        // it failed on the v10 shard (first-16 window ends in an unrepeated token,
        // 9780) even though the gradient itself was numerically perfect.
        if name == "embed" {
            let expected: std::collections::HashSet<u32> = seg[..p].iter().cloned().collect();
            let mut nonzero_rows = 0usize;
            for r in 0..VOCAB {
                if g[r * D..(r + 1) * D].iter().any(|&v| v != 0.0) { nonzero_rows += 1; }
            }
            let ok_embed = nonzero_rows == expected.len();
            pass &= ok_embed;
            println!(
                "  embed grad rows {nonzero_rows} == distinct input tokens {} : {}",
                expected.len(),
                if ok_embed { "PASS" } else { "FAIL" }
            );
        }
        for &i in top.iter() {
            let analytic = g[i];
            let w0 = tensors[t].host[i];
            // f64 oracle with the identical f32 perturbation value as the device poke.
            tensors[t].host[i] = w0 + eps;
            let lp = cpu_forward_loss_f64(&tensors, seg);
            tensors[t].host[i] = w0 - eps;
            let lm = cpu_forward_loss_f64(&tensors, seg);
            tensors[t].host[i] = w0;
            let cpu_fd = ((lp - lm) / (2.0 * eps as f64)) as f32;
            // GPU second opinion: poke the device weight and re-forward.
            poke_w(&mut eng, t, i, w0 + eps)?;
            eng.forward(seg);
            let l_plus = eng.read_loss();
            poke_w(&mut eng, t, i, w0 - eps)?;
            eng.forward(seg);
            let l_minus = eng.read_loss();
            poke_w(&mut eng, t, i, w0)?;
            let gpu_fd = (l_plus - l_minus) / (2.0 * eps);
            let rel = (cpu_fd - analytic).abs() / analytic.abs().max(1e-9);
            checks += 1;
            let is_gated = analytic.abs() >= 1e-8; // only gradable if resolvable
            if is_gated {
                gated += 1;
                if rel > worst_rel { worst_rel = rel; }
                if rel > 5e-3 {
                    over += 1;
                    worst_desc = format!(
                        "{name}[{i}] analytic={analytic:+.6e} cpu_fd={cpu_fd:+.6e} rel={rel:.2e}"
                    );
                }
            }
            if checks <= 5 || (is_gated && rel > 5e-3) {
                println!(
                    "  {name:11} i={i:8} w={w0:+.5e} analytic={analytic:+.5e} cpu_fd={cpu_fd:+.5e} rel={rel:.2e} gpu_fd={gpu_fd:+.5e}{}",
                    if is_gated { "" } else { "  SKIP(|g|<1e-8)" }
                );
            }
        }
    }
    let ok = gated >= 20 && over == 0;
    pass &= ok;
    println!("  checks {checks}  gradable {gated} (min 20)  over-threshold {over}  worst_rel {worst_rel:.2e}");
    if !worst_desc.is_empty() { println!("  worst: {worst_desc}"); }
    println!("  GATE_B {}", if ok { "PASS" } else { "FAIL" });

    // ── C. AdamW unit test at t=1, then the clip mechanism ───────────────────
    println!("── C. AdamW unit test (t=1 => m_hat=g, v_hat=g^2) ──");
    {
        let rf = 1 + LAYERS * 9; // rms_final_weight: init value 1.0 everywhere
        let g_rf = eng.stream.clone_dtoh(&eng.g[rf]).map_err(|e| format!("dtoh g: {e}"))?;
        let p0 = eng.stream.clone_dtoh(&eng.w[rf]).map_err(|e| format!("dtoh w: {e}"))?;
        let (lr, wd) = (1e-3f32, 0.1f32);
        eng.adamw(lr, wd, 1);
        eng.stream.synchronize().map_err(|e| format!("sync: {e}"))?;
        let p1 = eng.stream.clone_dtoh(&eng.w[rf]).map_err(|e| format!("dtoh w: {e}"))?;
        let m1 = eng.stream.clone_dtoh(&eng.m[rf]).map_err(|e| format!("dtoh m: {e}"))?;
        let v1 = eng.stream.clone_dtoh(&eng.v[rf]).map_err(|e| format!("dtoh v: {e}"))?;
        let (mut e_m, mut e_v, mut e_w) = (0.0f32, 0.0f32, 0.0f32);
        let mut checked = 0usize;
        for i in 0..p0.len() {
            let g = g_rf[i];
            if !g.is_finite() || g.abs() < 1e-12 { continue; }
            checked += 1;
            let m_exp = (1.0 - 0.9f32) * g;        // b1 = 0.9, t = 1
            let v_exp = (1.0 - 0.98f32) * g * g;   // b2 = 0.98, t = 1
            let p_exp = p0[i] - lr * (g / (g.abs() + 1e-8) + wd * p0[i]);
            e_m = e_m.max((m1[i] - m_exp).abs() / m_exp.abs().max(1e-9));
            e_v = e_v.max((v1[i] - v_exp).abs() / v_exp.abs().max(1e-9));
            e_w = e_w.max((p1[i] - p_exp).abs() / p_exp.abs().max(1e-9));
        }
        let ok = checked >= 100 && e_m < 1e-4 && e_v < 1e-4 && e_w < 1e-4;
        pass &= ok;
        println!("  elements checked {checked}  rel err: m={e_m:.2e} v={e_v:.2e} w={e_w:.2e}");
        println!("  GATE_C {}", if ok { "PASS" } else { "FAIL" });
    }
    {
        // Clip mechanism: the returned value is the PRE-clip norm, and every grad
        // element must be scaled by exactly max_norm/(norm + 1e-6) when it exceeds.
        let before = eng.stream.clone_dtoh(&eng.g[1].slice(0..1)).map_err(|e| format!("dtoh: {e}"))?[0];
        let norm = eng.grad_clip(1.0);
        let after = eng.stream.clone_dtoh(&eng.g[1].slice(0..1)).map_err(|e| format!("dtoh: {e}"))?[0];
        let expect = if norm > 1.0 { 1.0 / (norm + 1e-6) } else { 1.0 };
        let got = if before.abs() > 1e-12 { after / before } else { 1.0 };
        let ok = (got - expect).abs() / expect.abs().max(1e-9) < 1e-3;
        pass &= ok;
        println!("  grad_norm {norm:.6}  clip scale got {got:.6} expected {expect:.6}");
        println!("  GATE_C2 {}", if ok { "PASS" } else { "FAIL" });
    }

    if pass {
        println!("GRADCHECK_VERDICT: GREEN_LIGHT");
        println!("  GATE_A + GATE_B + GATE_C + GATE_C2 all PASS — the error signal flowing");
        println!("  backward is verified as true as the signal flowing forward.");
        println!("GRADCHECK_OK");
        Ok(())
    } else {
        println!("GRADCHECK_VERDICT: FAIL — at least one gate failed; do NOT train.");
        println!("GRADCHECK_FAILED");
        Err("gradient parity gate failed".into())
    }
}

/// GPU parity + timed training steps, on an already-initialized CUDA context.
fn run_gpu(ctx: &Arc<CudaContext>, vram_total_mb: u64) -> Result<(), String> {
    let (mut tensors, tokens, cpu_loss) = load_and_reference()?;
    let seg = &tokens[..SEQ];

    // ── Upload + GPU engine ───────────────────────────────────────────────────
    let t_alloc = Instant::now();
    let mut eng = Engine::new(&ctx, &tensors, SEQ);
    // Free the host copies now that weights live on the device (saves RAM; the
    // tensors vec is still needed for nothing else).
    for t in tensors.iter_mut() {
        t.host = Vec::new();
    }
    println!("engine_upload_ms {}", t_alloc.elapsed().as_millis());
    let vram_after_upload_mb = {
        let (f, _) = cudarc::driver::result::mem_get_info().map_err(|e| format!("mem: {e}"))?;
        f / (1024 * 1024)
    };
    println!("vram_free_after_upload_mb {vram_after_upload_mb}");

    // ── Parity: GPU loss must mirror CPU loss on the SAME weights + batch ─────
    eng.forward(seg);
    let gpu_loss = eng.read_loss();
    let diff = (gpu_loss - cpu_loss).abs();
    println!("gpu_loss_step0 {gpu_loss:.6} abs_diff_vs_cpu {diff:.6}");
    if !(diff < 1e-3) {
        return Err(format!(
            "LOSS_PARITY_FAIL: cpu={cpu_loss:.6} gpu={gpu_loss:.6} diff={diff:.6}"
        ));
    }
    println!("LOSS_PARITY_OK diff={diff:.6}");

    // ── Endurance: streaming + LR schedule + checkpoint/resume + telemetry ────
    let env_usize = |k: &str, d: usize| {
        std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d)
    };
    let env_f32 = |k: &str, d: f32| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
    let steps: usize = env_usize("ATLAS_STEPS", 5);
    let lr0: f32 = env_f32("ATLAS_LR", 3e-4);
    let wd: f32 = env_f32("ATLAS_WD", 0.1);
    let clip: f32 = env_f32("ATLAS_CLIP", 1.0);
    let warmup: u32 = env_usize("ATLAS_WARMUP", (steps / 20).clamp(1, 200)) as u32;
    let total: u32 = env_usize("ATLAS_TOTAL", steps) as u32;
    let log_every: usize = env_usize("ATLAS_LOG_EVERY", 25).max(1);
    let ckpt_every: usize = env_usize("ATLAS_CKPT_EVERY", 500);
    let val_every: usize = env_usize("ATLAS_VAL_EVERY", 250);
    let max_min: u64 = env_usize("ATLAS_MAX_MINUTES", 0) as u64;
    let batch: usize = env_usize("ATLAS_BATCH", 1).max(1);
    let seed: u64 = env_usize("ATLAS_SEED", 1337) as u64;
    let ckpt_path = std::env::var("ATLAS_CKPT")
        .unwrap_or_else(|_| "/kaggle/working/atlas_ckpt.bin".to_string());

    // Held-out loss over the reserved windows: forward only — never a gradient,
    // never an update. Each window contributes its (len-1) next-token predictions
    // to the average, so a multi-window reserve is weighted by evidence rather
    // than by window count. A non-finite window loss is dropped rather than
    // poisoning the whole estimate.
    let val_loss = |eng: &mut Engine, segs: &[(usize, usize)], toks: &[u32]| -> f32 {
        let mut acc = 0.0f64;
        let mut wsum = 0.0f64;
        for &(a, b) in segs {
            eng.forward(&toks[a..b]);
            let l = eng.read_loss();
            if l.is_finite() {
                let w = (b - a - 1) as f64;
                acc += l as f64 * w;
                wsum += w;
            }
        }
        if wsum > 0.0 { (acc / wsum) as f32 } else { f32::NAN }
    };

    // Data stream: the same contiguous partitioning `segments_of` produces, walked
    // in a per-epoch order that is a pure function of (n, seed, epoch) — so a
    // restarted session replays the IDENTICAL sequence instead of a fresh shuffle.
    let starts = segment_starts(tokens.len(), SEQ);
    if starts.len() < 2 {
        return Err("shard too short for a held-out segment".into());
    }
    // The LAST `ATLAS_VAL_SEGS` segments are held out for validation; every other
    // segment trains. One window is only 255 predictions, so a single held-out
    // window is a noisy yardstick — the generalization runs reserve a handful
    // (e.g. 8) and average them. The default of 1 reproduces the smoke-run
    // behaviour exactly.
    let val_keep: usize = env_usize("ATLAS_VAL_SEGS", 1)
        .clamp(1, starts.len().saturating_sub(2).max(1));
    let nseg = starts.len() - val_keep;
    let val_segs: Vec<(usize, usize)> = (nseg..starts.len())
        .map(|k| (starts[k], if k + 1 < starts.len() { starts[k + 1] } else { tokens.len() }))
        .collect();
    let train_segs: Vec<(usize, usize)> = (0..nseg).map(|k| (starts[k], starts[k + 1])).collect();
    let tok_per_epoch: usize = train_segs.iter().map(|&(a, b)| b - a).sum();
    let val_tokens: usize = val_segs.iter().map(|&(a, b)| b - a).sum();

    // Resume: weights + BOTH moments + step, integrity-checked.
    let mut resume_step: u64 = 0;
    if let Ok(rp) = std::env::var("ATLAS_RESUME") {
        if !rp.is_empty() && std::path::Path::new(&rp).exists() {
            let t = load_checkpoint(&mut eng, &rp, tokens.len())?;
            resume_step = t;
            println!("RESUMED from {rp} at step {t}");
            // Re-run the parity guard against the RESTORED weights (the earlier check
            // used the freshly-initialised model).
            for i in 0..tensors.len() {
                tensors[i].host = eng
                    .stream
                    .clone_dtoh(&eng.w[i])
                    .map_err(|e| format!("dtoh w: {e}"))?;
            }
            eng.forward(seg);
            let gl = eng.read_loss();
            let cl = cpu_forward_loss(&tensors, seg);
            println!("resume_parity gpu {gl:.6} cpu {cl:.6} abs_diff {:.6}", (gl - cl).abs());
            if !((gl - cl).abs() < 1e-3) {
                return Err(format!("RESUME_PARITY_FAIL gpu={gl:.6} cpu={cl:.6}"));
            }
            println!("RESUME_PARITY_OK");
            // CONTROL ARM (opt-in). The parity check above already ran on the
            // truthfully-restored weights, so nothing here is measured against a
            // doctored model: this changes only what happens AFTER the gate, to
            // quantify what the persisted moments are actually worth.
            if std::env::var("ATLAS_ZERO_MOMENTS").is_ok() {
                eng.zero_moments();
                println!("MOMENTS_ZEROED_CONTROL m=0 v=0 at step {t} (control arm)");
            }
        }
    }
    println!("training_steps {steps} from_step {resume_step} lr {lr0} warmup {warmup} total {total} beta2 {B2} wd {wd} clip {clip} batch {batch}");
    println!(
        "data segments_per_epoch {nseg} tokens_per_epoch {tok_per_epoch} shard_tokens {} val_segments {val_keep} val_tokens {val_tokens}",
        tokens.len()
    );
    println!("ckpt_path {ckpt_path} every {ckpt_every} max_minutes {max_min}");
    // The yardstick before a single update: ~ln(VOCAB) = 8.987 is an untrained
    // model, and on a resume it must land on the level the previous session left
    // off — continuity is the cheapest evidence that weights AND both moments were
    // restored rather than re-initialised.
    {
        let vl0 = val_loss(&mut eng, &val_segs, &tokens);
        println!("val step {resume_step} loss {vl0:.6} pre_training");
    }
    let t_train = Instant::now();
    let mut step_ms: Vec<u128> = Vec::new();
    let mut first_loss = f32::NAN;
    let mut last_loss = f32::NAN;
    let mut best_loss = f32::INFINITY;
    let mut max_gn = 0.0f32;
    let mut nonfinite = 0usize;
    let mut stopped_early = false;
    let mut cur_epoch = u64::MAX;
    let mut order: Vec<usize> = Vec::new();
    let mut ckpt_bytes = 0u64;
    let mut last_ckpt_step = 0u64;
    for i in 0..steps {
        let gstep = resume_step as usize + i; // global, resumable optimizer step
        // Graceful stop BEFORE the worker is killed, so the final checkpoint lands
        // on disk instead of dying with the session.
        if max_min > 0 && t_train.elapsed().as_secs() / 60 >= max_min {
            println!("TIME_BUDGET_REACHED after {i} steps ({} min)", t_train.elapsed().as_secs() / 60);
            stopped_early = true;
            break;
        }
        // Re-shuffle once per epoch; deterministic in (n, seed, epoch) so a resumed
        // session replays the identical order. With ATLAS_BATCH=B the cursor is the
        // WINDOW index gstep*B: one optimizer step consumes B consecutive windows of
        // the epoch order (exact coverage when nseg % B == 0; the seam otherwise
        // re-walks nseg % B windows — negligible at nseg ~233k).
        let epoch = (gstep * batch / nseg) as u64;
        if epoch != cur_epoch {
            order = epoch_order(nseg, seed, epoch);
            cur_epoch = epoch;
            println!("epoch {epoch} begins at step {gstep}");
        }
        let lr = lr_at(gstep as u32, lr0, warmup, total);
        let t0 = Instant::now();
        // Batched step = gradient accumulation: one zero_grads, B forward+backward
        // pairs whose gradients SUM in place, then ONE clip + AdamW. AdamW is
        // invariant to the constant Bx scale on the summed gradient (m and v scale
        // together), so no 1/B normalization is applied — the logged loss is the
        // batch MEAN. No CUDA kernel changes; B=1 reproduces the single-window path.
        eng.zero_grads();
        let mut loss_sum = 0.0f64;
        let mut loss_n = 0usize;
        for j in 0..batch {
            let (start, end) = train_segs[order[(gstep * batch + j) % nseg]];
            let seg = &tokens[start..end];
            eng.forward(seg);
            let wl = eng.read_loss();
            if wl.is_finite() {
                loss_sum += wl as f64;
                loss_n += 1;
            }
            eng.backward(seg);
        }
        let gn = eng.grad_clip(clip);
        eng.adamw(lr, wd, (gstep + 1) as u32);
        eng.stream.synchronize().map_err(|e| format!("sync: {e}"))?;
        if let Some(p) = eng.prof.as_ref() {
            let w = p.windows.max(1) as f64;
            println!(
                "PROFILE per-window_ms fwd_pre {:.1} fwd_attn {:.1} fwd_post {:.1} head {:.1} bwd_mlp {:.1} bwd_attn {:.1} bwd_gemms {:.1} bwd_head {:.1} | per-step_ms clip {:.1} adamw {:.1} | windows {}",
                p.fwd_pre / w, p.fwd_attn / w, p.fwd_post / w, p.head / w,
                p.bwd_mlp / w, p.bwd_attn / w, p.bwd_gemms / w, p.bwd_head / w,
                p.clip, p.adamw, p.windows
            );
        }
        let loss = if loss_n > 0 { (loss_sum / loss_n as f64) as f32 } else { f32::NAN };
        let ms = t0.elapsed().as_millis();
        step_ms.push(ms);
        nonfinite += batch - loss_n;
        if loss.is_finite() && loss < best_loss {
            best_loss = loss;
        }
        if first_loss.is_nan() {
            first_loss = loss;
        }
        last_loss = loss;
        if gn.is_finite() && gn > max_gn {
            max_gn = gn;
        }
        let last_step = i + 1 == steps;
        if i % log_every == 0 || last_step {
            let vram_mb = {
                let (f, _) = cudarc::driver::result::mem_get_info().map_err(|e| format!("mem: {e}"))?;
                (vram_total_mb as i64 - (f / (1024 * 1024)) as i64).max(0)
            };
            let tokps = (batch * (SEQ - 1)) as f64 / (ms as f64 / 1000.0);
            println!(
                "step {gstep} epoch {epoch} loss {loss:.6} lr {lr:.3e} grad_norm {gn:.4} ms {ms} tokps {tokps:.0} batch {batch} vram_mb {vram_mb} elapsed_min {}",
                t_train.elapsed().as_secs() / 60
            );
        }
        // Held-out loss: a forward only — never a gradient, never an update.
        if val_every > 0 && (i + 1) % val_every == 0 && !last_step {
            let vl = val_loss(&mut eng, &val_segs, &tokens);
            println!("val step {gstep} loss {vl:.6}");
        }
        if ckpt_every > 0 && ((i + 1) % ckpt_every == 0 || last_step) {
            ckpt_bytes = save_checkpoint(&eng, &ckpt_path, (gstep + 1) as u64, tokens.len())?;
            last_ckpt_step = (gstep + 1) as u64;
            println!("CKPT_WRITTEN step {} path {ckpt_path} bytes {ckpt_bytes}", gstep + 1);
        }
    }
    // Never leave a run without a usable checkpoint, and never let a graceful
    // TIME_BUDGET_REACHED stop pass silently: if the loop's true final step is
    // ahead of the last periodic save, write the missing tail checkpoint
    // (v4 lost steps 16001-16376 this way — the fallback saw ckpt_bytes != 0
    // from the step-16000 save and skipped the real final state).
    let final_g = resume_step + step_ms.len() as u64;
    if ckpt_bytes == 0 || ckpt_every == 0 || last_ckpt_step != final_g {
        ckpt_bytes = save_checkpoint(&eng, &ckpt_path, final_g, tokens.len())?;
        println!("CKPT_WRITTEN step {final_g} path {ckpt_path} bytes {ckpt_bytes}");
    }
    println!(
        "train_wall_ms {}",
        t_train.elapsed().as_millis()
    );
    let vram_peak_mb = {
        let (f, _) = cudarc::driver::result::mem_get_info().map_err(|e| format!("mem: {e}"))?;
        (vram_total_mb as i64 - (f / (1024 * 1024)) as i64).max(0) as u64
    };
    println!("vram_used_after_training_mb {vram_peak_mb}");

    // ── Report ────────────────────────────────────────────────────────────────
    if step_ms.is_empty() {
        return Err("no steps ran".into());
    }
    let ms_total: u128 = step_ms.iter().sum();
    let mean = ms_total / step_ms.len() as u128;
    let last = *step_ms.last().unwrap();
    println!("time_per_step_mean_ms {mean}");
    println!("time_per_step_last_ms {last}");
    println!(
        "speedup_vs_haswell ~{}x (Haswell ~436000 ms/step, batch 4)",
        436_000.0 / mean as f64
    );
    // ── Endurance summary ─────────────────────────────────────────────────────
    println!("steps_ran {}", step_ms.len());
    println!("loss_first {first_loss:.6} loss_last {last_loss:.6} loss_best {best_loss:.6}");
    if first_loss.is_finite() && last_loss.is_finite() {
        println!("loss_delta {:+.6}", last_loss - first_loss);
    }
    println!("grad_norm_max {max_gn:.4}");
    println!("nonfinite_losses {nonfinite}");
    println!("stopped_early {stopped_early}");
    println!("ckpt_path {ckpt_path} ckpt_bytes {ckpt_bytes}");
    println!("final_step {}", resume_step + step_ms.len() as u64);
    println!("T4_TRAIN_OK");
    Ok(())
}

// ══════════════════════════════════════════════════════════════════════════════
// X-RAY: per-layer differential (Phase 5.1 debug). Runs the SAME segment through
// a scalar CPU mirror of `forward` AND the live GPU engine, then reports the max
// abs diff at every layer boundary. Additive only — no kernel source is touched;
// the known `ce_allpos_bwd` target bug stays LIVE so we observe its pristine
// propagation. Host-side reporting code, compiled out unless ATLAS_XRAY=1.
// ══════════════════════════════════════════════════════════════════════════════

/// Max abs diff between two host slices + the index where it occurred.
fn max_abs_diff(a: &[f32], b: &[f32]) -> (f32, usize) {
    let mut best = 0.0f32;
    let mut idx = 0usize;
    for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
        let d = (x - y).abs();
        if d > best || d.is_nan() {
            best = d;
            idx = i;
        }
    }
    (best, idx)
}

/// Scalar mirror of `forward`, capturing every layer-boundary tensor on the host.
/// Same math as `cpu_forward_loss`, but it retains activations for diffing.
struct Mirror {
    x_in: Vec<f32>,  // s×D  (embedding, input to layer 0)
    n1: Vec<Vec<f32>>,    // per-layer s×D
    q: Vec<Vec<f32>>,     // per-layer s×D (post-RoPE)
    k: Vec<Vec<f32>>,     // per-layer s×D (post-RoPE)
    vv: Vec<Vec<f32>>,    // per-layer s×D
    attn: Vec<Vec<f32>>,  // per-layer s×D
    xm: Vec<Vec<f32>>,    // per-layer s×D
    n2: Vec<Vec<f32>>,    // per-layer s×D
    g: Vec<Vec<f32>>,     // per-layer s×H
    u: Vec<Vec<f32>>,     // per-layer s×H
    gate: Vec<Vec<f32>>,  // per-layer s×H
    x_out: Vec<Vec<f32>>, // per-layer s×D (index = layer l)
    final_norm: Vec<f32>, // (s-1)×D
    logits: Vec<f32>,     // (s-1)×VOCAB
}

fn mirror_forward(t: &[Tensor], tokens: &[u32]) -> Mirror {
    let s = tokens.len().min(SEQ);
    let p = s - 1;
    let mut x: Vec<f32> = vec![0.0; s * D];
    for i in 0..s {
        let tok = (tokens[i] as usize).min(VOCAB - 1);
        x[i * D..(i + 1) * D].copy_from_slice(&t[0].host[tok * D..(tok + 1) * D]);
    }
    let mut m = Mirror {
        x_in: x.clone(),
        n1: Vec::new(), q: Vec::new(), k: Vec::new(), vv: Vec::new(),
        attn: Vec::new(), xm: Vec::new(), n2: Vec::new(),
        g: Vec::new(), u: Vec::new(), gate: Vec::new(), x_out: Vec::new(),
        final_norm: Vec::new(), logits: Vec::new(),
    };
    let mut l_n1 = Vec::new();
    let mut l_q = Vec::new();
    let mut l_k = Vec::new();
    let mut l_vv = Vec::new();
    let mut l_attn = Vec::new();
    let mut l_xm = Vec::new();
    let mut l_n2 = Vec::new();
    let mut l_g = Vec::new();
    let mut l_u = Vec::new();
    let mut l_gate = Vec::new();
    for l in 0..LAYERS {
        let b = 1 + l * 9;
        let n1 = cpu_rms(&x, &t[b].host, s, D);
        let mut q = cpu_matmul(&n1, &t[b + 2].host, s, D, D);
        let mut k = cpu_matmul(&n1, &t[b + 3].host, s, D, D);
        let vv = cpu_matmul(&n1, &t[b + 4].host, s, D, D);
        cpu_rope(&mut q, s);
        cpu_rope(&mut k, s);
        let attn = cpu_attention(&q, &k, &vv, s);
        let mut xm = cpu_matmul(&attn, &t[b + 5].host, s, D, D);
        for i in 0..s * D { xm[i] += x[i]; }
        let n2 = cpu_rms(&xm, &t[b + 1].host, s, D);
        let g = cpu_matmul(&n2, &t[b + 6].host, s, D, H);
        let u = cpu_matmul(&n2, &t[b + 7].host, s, D, H);
        let mut gate = vec![0.0f32; s * H];
        for i in 0..s * H {
            let gi = g[i];
            gate[i] = gi * (1.0 / (1.0 + fast_exp(-gi))) * u[i];
        }
        let mut x_out = cpu_matmul(&gate, &t[b + 8].host, s, H, D);
        for i in 0..s * D { x_out[i] += xm[i]; }
        l_n1.push(n1); l_q.push(q); l_k.push(k); l_vv.push(vv);
        l_attn.push(attn); l_xm.push(xm); l_n2.push(n2);
        l_g.push(g); l_u.push(u); l_gate.push(gate);
        m.x_out.push(x_out.clone());
        x = x_out;
    }
    m.n1 = l_n1; m.q = l_q; m.k = l_k; m.vv = l_vv;
    m.attn = l_attn; m.xm = l_xm; m.n2 = l_n2;
    m.g = l_g; m.u = l_u; m.gate = l_gate;
    // Head: final_norm over positions 0..s-2, then logits.
    let rf = 1 + LAYERS * 9;
    let op = 2 + LAYERS * 9;
    let mut fnm = vec![0.0f32; p * D];
    for r in 0..p {
        let row = cpu_rms(&x[r * D..(r + 1) * D], &t[rf].host, 1, D);
        fnm[r * D..(r + 1) * D].copy_from_slice(&row);
    }
    // output_proj is stored (VOCAB × D) [meta at init_model: (VOCAB, D)], but
    // `cpu_matmul` needs b as (k×n) = (D×VOCAB) — so transpose it once. Passing it
    // untransposed (the old code) scrambled the head: SIZE_MISMATCH then hid the
    // divergence and the two "cpu_loss" hypotheses below were meaningless.
    let mut wout_t = vec![0.0f32; D * VOCAB];
    for i in 0..VOCAB {
        for j in 0..D {
            wout_t[j * VOCAB + i] = t[op].host[i * D + j];
        }
    }
    let logits = cpu_matmul(&fnm, &wout_t, p, D, VOCAB);
    m.final_norm = fnm;
    m.logits = logits;
    m
}

/// X-Ray driver: run the SAME segment through the scalar mirror and the live GPU
/// engine, then diff every layer boundary. Bug stays live — this observes it.
fn run_xray(ctx: &Arc<CudaContext>, tokens: &[u32]) -> Result<(), String> {
    let s = tokens.len().min(SEQ);
    let seg = &tokens[..s];
    println!("XRAY segment_len {s} (SEQ={SEQ})");

    // CPU mirror (host, bit-faithful scalar).
    let (tensors, _meta) = init_model(1337);
    let m = mirror_forward(&tensors, seg);

    // GPU: same weights, same segment. Bug in ce_allpos_bwd stays LIVE.
    let mut eng = Engine::new(ctx, &tensors, SEQ);
    eng.forward(seg);
    eng.stream.synchronize().map_err(|e| format!("sync: {e}"))?;

    // ── BUFFER AUDIT: the target stream the CE kernel actually received ────────
    {
        let s = eng.s;
        let p = s - 1;
        let d_ids = eng.stream.clone_dtoh(&eng.ids).map_err(|e| format!("dtoh ids: {e}"))?;
        println!("── BUFFER AUDIT: target stream ───────────────────────────────────");
        let idlen = d_ids.len();
        println!("  engine.s = {s}  p = s-1 = {p}  d_ids.len() = {idlen}");
        let n_show = 12.min(p);
        let gpu_tg: Vec<usize> = (0..p).map(|r| d_ids[r].max(0) as usize).collect();
        let cpu_tg: Vec<usize> = (0..p).map(|r| (tokens[r + 1] as usize).min(VOCAB - 1)).collect();
        println!("  first {n_show} GPU targets (d_ids[0..]):   {:?}", &gpu_tg[..n_show]);
        println!("  first {n_show} kernel targets (tokens[r+1]): {:?}", &cpu_tg[..n_show]);
        let mut matches_r = 0usize;
        let mut matches_r1 = 0usize;
        for r in 0..p {
            if gpu_tg[r] == (tokens[r] as usize).min(VOCAB - 1) { matches_r += 1; }
            if gpu_tg[r] == (tokens[r + 1] as usize).min(VOCAB - 1) { matches_r1 += 1; }
        }
        println!("  d_ids[r] == tokens[r]   (expected: raw segment):   {matches_r}/{p}");
        println!("  d_ids[r] == tokens[r+1] (host pre-shifted?):      {matches_r1}/{p}");
        if matches_r == p {
            println!("  TARGET_STREAM_OK: `ids` holds the raw segment; ce_allpos_bwd reads targets[row+1]");
        } else if matches_r1 == p {
            println!("  TARGET_STREAM_NOTE: host pre-shifted AND the kernel shifts again -> off by one");
        } else {
            println!("  TARGET_STREAM_FAIL: `ids` does not match the segment — upload/stride corruption");
        }
        println!("────────────────────────────────────────────────────────────────────");
    }
    // Verdict helper (free fn to avoid borrow tangle with `report`).
    eng.stream.synchronize().map_err(|e| format!("sync: {e}"))?;

    // Verdict helper (free fn to avoid borrow tangle with `report`).
    fn cmp(label: &str, cpu: &[f32], gpu: &[f32], tol: f32) -> bool {
        // Engine buffers are SEQ-sized while the mirror is (s-1)-sized, so a length
        // mismatch is EXPECTED at the head. Compare the common prefix instead of
        // short-circuiting: silently skipping is exactly where the head divergence
        // (transposed mirror output_proj vs the correct cuBLAS transpose) hid.
        if cpu.len() != gpu.len() {
            let n = cpu.len().min(gpu.len());
            let (d, idx) = max_abs_diff(&cpu[..n], &gpu[..n]);
            let ok = d < tol;
            let tag = if ok { "PASS" } else { "FAIL" };
            println!(
                "  {label:28} {tag}  max_abs_diff={d:.3e} at[{idx}]  (prefix {n} of cpu={} gpu={})",
                cpu.len(),
                gpu.len()
            );
            return ok;
        }
        let (d, idx) = max_abs_diff(cpu, gpu);
        let ok = d < tol;
        let tag = if ok { "PASS" } else { "FAIL" };
        println!("  {label:28} {tag}  max_abs_diff={d:.3e} at[{idx}]");
        ok
    }

    let mut all_pass = true;
    println!("── Layer boundaries (tol 1e-3) ─────────────────────────────────────");
    {
        let gi = eng.stream.clone_dtoh(&eng.acts[0].x_in).map_err(|e| format!("dtoh: {e}"))?;
        all_pass &= cmp("Embed -> layer0 input", &m.x_in, &gi, 1e-3);
    }
    for l in 0..LAYERS {
        println!("── Layer {l} ──");
        let gi_n1 = eng.stream.clone_dtoh(&eng.acts[l].n1).map_err(|e| format!("dtoh: {e}"))?;
        let gi_q = eng.stream.clone_dtoh(&eng.acts[l].q).map_err(|e| format!("dtoh: {e}"))?;
        let gi_k = eng.stream.clone_dtoh(&eng.acts[l].k).map_err(|e| format!("dtoh: {e}"))?;
        let gi_v = eng.stream.clone_dtoh(&eng.acts[l].vv).map_err(|e| format!("dtoh: {e}"))?;
        let gi_attn = eng.stream.clone_dtoh(&eng.acts[l].attn).map_err(|e| format!("dtoh: {e}"))?;
        let gi_xm = eng.stream.clone_dtoh(&eng.acts[l].xm).map_err(|e| format!("dtoh: {e}"))?;
        let gi_n2 = eng.stream.clone_dtoh(&eng.acts[l].n2).map_err(|e| format!("dtoh: {e}"))?;
        let gi_g = eng.stream.clone_dtoh(&eng.acts[l].g).map_err(|e| format!("dtoh: {e}"))?;
        let gi_u = eng.stream.clone_dtoh(&eng.acts[l].u).map_err(|e| format!("dtoh: {e}"))?;
        let gi_gate = eng.stream.clone_dtoh(&eng.acts[l].gate).map_err(|e| format!("dtoh: {e}"))?;
        all_pass &= cmp(&format!("L{l} n1 (rms1)"), &m.n1[l], &gi_n1, 1e-3);
        all_pass &= cmp(&format!("L{l} q (post-rope)"), &m.q[l], &gi_q, 1e-3);
        all_pass &= cmp(&format!("L{l} k (post-rope)"), &m.k[l], &gi_k, 1e-3);
        all_pass &= cmp(&format!("L{l} v"), &m.vv[l], &gi_v, 1e-3);
        all_pass &= cmp(&format!("L{l} attn"), &m.attn[l], &gi_attn, 1e-3);
        all_pass &= cmp(&format!("L{l} xm (attn+skip)"), &m.xm[l], &gi_xm, 1e-3);
        all_pass &= cmp(&format!("L{l} n2 (rms2)"), &m.n2[l], &gi_n2, 1e-3);
        all_pass &= cmp(&format!("L{l} g (w1)"), &m.g[l], &gi_g, 1e-3);
        all_pass &= cmp(&format!("L{l} u (w3)"), &m.u[l], &gi_u, 1e-3);
        all_pass &= cmp(&format!("L{l} gate (swiglu)"), &m.gate[l], &gi_gate, 1e-3);
    }
    println!("── Head ────────────────────────────────────────────────────────────");
    {
        let gi_fn = eng.stream.clone_dtoh(&eng.final_norm).map_err(|e| format!("dtoh: {e}"))?;
        let gi_lg = eng.stream.clone_dtoh(&eng.logits).map_err(|e| format!("dtoh: {e}"))?;
        all_pass &= cmp("final_norm (rms_final)", &m.final_norm, &gi_fn, 1e-3);
        all_pass &= cmp("logits (output_proj)", &m.logits, &gi_lg, 1e-3);
    }

    // Loss decomposition — three hypotheses scored against the live engine so the
    // verdict can NAME the fault (post-fix as well as pre-fix):
    //   H_ok    : next-token target + ln(sum)        (what backprop.rs:1249-1255 does)
    //   H_ident : identity target  + ln(sum)         (the old `targets[row]` bug)
    //   H_lse   : next-token target + ln(2)*ln(sum)  (the old `logf(s)/log2(e)` bug)
    let gpu_loss = eng.read_loss();
    let n = (s - 1) as f32;
    let p = s - 1;
    let mut loss_ok = 0.0f32;
    let mut loss_ident = 0.0f32;
    let mut loss_lse = 0.0f32;
    for r in 0..p {
        let lg = &m.logits[r * VOCAB..(r + 1) * VOCAB];
        let mx = lg.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let sum: f32 = lg.iter().map(|&v| fast_exp(v - mx)).sum();
        let lse = mx + sum.ln();
        let tgt_ok = (tokens[r + 1] as usize).min(VOCAB - 1);
        let tgt_id = (tokens[r] as usize).min(VOCAB - 1);
        loss_ok += lse - lg[tgt_ok];
        loss_ident += lse - lg[tgt_id];
        loss_lse += (mx + sum.ln() * std::f32::consts::LN_2) - lg[tgt_ok];
    }
    let cpu_ok = loss_ok / n;
    let cpu_ident = loss_ident / n;
    let cpu_lse = loss_lse / n;
    let lnv = (VOCAB as f32).ln();
    println!("  cpu_loss (next-token, ln)      = {cpu_ok:.6}   (expect ~ln(VOCAB)≈{lnv:.4})");
    println!("  cpu_loss (identity, ln)        = {cpu_ident:.6}");
    println!("  cpu_loss (next-token, ln2*ln)  = {cpu_lse:.6}");
    println!("  gpu_loss (live engine)         = {gpu_loss:.6}");
    let d_ok = (gpu_loss - cpu_ok).abs();
    let d_ident = (gpu_loss - cpu_ident).abs();
    let d_lse = (gpu_loss - cpu_lse).abs();
    println!("  |gpu-cpu_ok| = {d_ok:.3e}  |gpu-cpu_ident| = {d_ident:.3e}  |gpu-cpu_lse| = {d_lse:.3e}");
    println!();
    if !all_pass {
        println!("XRAY_VERDICT: REAUDIT_POINTER_ARITHMETIC");
        println!("  A layer boundary FAILED — re-audit NVRTC offsets before trusting the loss.");
    } else if d_ok < 1e-3 {
        println!("XRAY_VERDICT: GREEN_LIGHT");
        println!("  All 12 layers + final_norm + logits PASS and gpu_loss tracks the");
        println!("  next-token ln(sum) reference to {d_ok:.3e}. The lse+target fix holds.");
    } else if d_lse < 1e-3 {
        println!("XRAY_VERDICT: STILL_LSE_BUG");
        println!("  gpu_loss matches ln(2)*ln(sum) to {d_lse:.3e} — the lse fix is not live.");
    } else if d_ident < 1e-3 {
        println!("XRAY_VERDICT: STILL_TARGET_ALIGNMENT_BUG");
        println!("  gpu_loss matches the identity target to {d_ident:.3e} — kernel not reading targets[row+1].");
    } else {
        println!("XRAY_VERDICT: INCONCLUSIVE");
        println!("  Layers clean but no hypothesis matches gpu_loss within 1e-3.");
    }
    Ok(())
}



'''







with open(os.path.join(WORK, "src", "main.rs"), "w") as f:
    f.write(MAIN_RS)

# ── 3. Build ─────────────────────────────────────────────────────────────────
t0 = time.time()
rc, _ = sh(f"cd {WORK} && {CARGO} build --release 2>&1")
build_secs = int(time.time() - t0)
print(f"BUILD_SECS {build_secs}")
log_lines.append(f"BUILD_SECS {build_secs} rc={rc}")
if rc != 0:
    print("ASCENT_BUILD_FAILED")
    with open(LOG, "w") as f:
        f.write("\n".join(log_lines))
    raise SystemExit(1)

# ── 3.5 X-RAY: per-layer differential (bug LIVE, no training) ─────────────────
# Order of operations: run the X-Ray FIRST so we capture the pristine error
# trace before any kernel fix. The ce_allpos_bwd target bug is still in place.
# Locate the shard BEFORE X-Ray so every invocation uses the same fuel. The
# session file / ATLAS_SHARD wins; otherwise prefer the 100k smoke shard by name,
# then fall back to the largest shard visible. The engine refuses a mismatched
# shard on resume, so a wrong pick fails loudly rather than silently.
# The mount point moved (/kaggle/input/<slug>/ -> /kaggle/input/datasets/<owner>/<slug>/),
# so the session's path is used when it exists, and otherwise its BASENAME is
# searched for — an explicit shard pick must never silently become a different shard.
want_name = os.path.basename(os.environ.get("ATLAS_SHARD", ""))
shard = os.environ.get("ATLAS_SHARD", "")
if not shard or not os.path.exists(shard):
    cands = []
    for _root, _dirs, files in os.walk("/kaggle/input"):
        for f in files:
            if f.endswith(".shard.bin"):
                cands.append(os.path.join(_root, f))
    shard = ""
    if want_name:
        for c in sorted(cands):
            if os.path.basename(c) == want_name:
                shard = c
                break
    if not shard:
        for c in sorted(cands):
            if c.endswith("mixed_train.shard.bin"):
                shard = c
                break
    if not shard and cands:
        shard = max(cands, key=os.path.getsize)
print(
    f"SHARD_PATH {shard} exists={os.path.exists(shard)} "
    f"bytes={os.path.getsize(shard) if os.path.exists(shard) else 0}"
)
log_lines.append(f"SHARD_PATH {shard}")

print("XRAY: launching per-layer differential (ATLAS_XRAY=1)")
sh("free -b")
xrc, xout = sh(
    f"cd {WORK} && ATLAS_XRAY=1 ATLAS_SHARD={shard} "
    "LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH "
    "./target/release/t4_ascent 2>&1"
)
print(xout)
log_lines.append(f"$ XRAY rc={xrc}\n{xout}")
sh("free -b")
sh("nvidia-smi")
if "XRAY_VERDICT" in xout:
    print("XRAY_VERDICT_CAPTURED")
else:
    print("XRAY_NO_VERDICT (check log)")

# ── 3.6 GRADIENT PARITY GATE: grade the DERIVATIVE before spending compute ────
# A proven forward pass says nothing about the backward pass: a swapped backward
# GEMM transpose still descends — just toward the wrong place. This gate
# (finite-difference probe through an f64 oracle + the dlogits identity + an AdamW
# unit test) must be GREEN before a single training step is authorized.
print("GRADCHECK: launching derivative gate (ATLAS_GRADCHECK=1)")
sh("free -b")
grc, gout = sh(
    f"cd {WORK} && ATLAS_GRADCHECK=1 ATLAS_GC_SEG=16 ATLAS_SHARD={shard} "
    "LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH "
    "./target/release/t4_ascent 2>&1"
)
print(gout)
log_lines.append(f"$ GRADCHECK rc={grc}\n{gout}")
sh("free -b")
if "GRADCHECK_VERDICT" in gout:
    print("GRADCHECK_VERDICT_CAPTURED")
else:
    print("GRADCHECK_NO_VERDICT (check log)")
if "GRADCHECK_OK" not in gout:
    with open(LOG, "w") as f:
        f.write("\n".join(log_lines))
    print("GRADCHECK_RED_TRAINING_NOT_AUTHORIZED")
    raise SystemExit(1)
print("GRADCHECK_GREEN")


# ── 4. ENDURANCE RUN: stream the shard, schedule the LR, checkpoint, resume ──
# Every hour of T4 time is now a budget line, so this step is built to survive
# interruption: it checkpoints weights + BOTH AdamW moments + the global step, and
# a later session resumes from exactly that point (the per-epoch shuffle is a pure
# function of (n, seed, epoch), so the data order replays identically rather than
# merely being similar). ATLAS_MAX_MINUTES stops it gracefully — the final
# checkpoint lands on disk instead of dying with the worker.
STEPS = int(os.environ.get("ATLAS_STEPS", "20000"))
MAX_MIN = int(os.environ.get("ATLAS_MAX_MINUTES", "570"))
BATCH = os.environ.get("ATLAS_BATCH", "32")
PROFILE = os.environ.get("ATLAS_PROFILE", "0")
LR = os.environ.get("ATLAS_LR", "3e-4")
WARMUP = os.environ.get("ATLAS_WARMUP", "200")
TOTAL = os.environ.get("ATLAS_TOTAL", "250000")
VAL_EVERY = os.environ.get("ATLAS_VAL_EVERY", "250")
VAL_SEGS = os.environ.get("ATLAS_VAL_SEGS", "16")
CKPT_EVERY = os.environ.get("ATLAS_CKPT_EVERY", "1000")
LOG_EVERY = os.environ.get("ATLAS_LOG_EVERY", "50")
CKPT = "/kaggle/working/atlas_ckpt.bin"
resume = os.environ.get("ATLAS_RESUME", "")
if not resume:
    for _root, _dirs, files in os.walk("/kaggle/input"):
        if "atlas_ckpt.bin" in files:
            resume = os.path.join(_root, "atlas_ckpt.bin")
            break
print(f"ENDURANCE steps={STEPS} max_minutes={MAX_MIN} resume={resume or 'none'} profile={PROFILE}")
print("RESUME_FOUND" if resume else "RESUME_NONE")
print(f"HB_CHUNK_SOURCE {HB_CHUNK} resume={'yes' if resume else 'cold'}")
sh("free -b")
# GPU utilization sampler: 5 s cadence, independent of the training process, so
# the profile verdict has a host-independent busy% to compare the phase timings
# against (kernel-bound runs pin the GPU near 100%; gap-bound runs do not).
UTIL_CSV = "/kaggle/working/util.csv"
os.system(
    "nohup bash -c 'for i in $(seq 1 600); do "
    "nvidia-smi --query-gpu=utilization.gpu,power.draw,memory.used --format=csv,noheader >> "
    f"{UTIL_CSV} 2>/dev/null; sleep 5; done' >/dev/null 2>&1 &"
)
# Start publishing before the first step, so the curve is visible while it is being
# produced rather than eight hours later.
start_heartbeat(LOG)
# Long job: STREAMED, and with no host-side timeout (see sh_run). The engine's own
# ATLAS_MAX_MINUTES is the stop condition and every stop path writes a checkpoint,
# so the worst case is a session boundary, never a lost run.
rc, out = sh_run(
    f"cd {WORK} && ATLAS_SHARD={shard} ATLAS_STEPS={STEPS} ATLAS_MAX_MINUTES={MAX_MIN} "
    f"ATLAS_CKPT={CKPT} ATLAS_RESUME={resume} ATLAS_LOG_EVERY={LOG_EVERY} "
    f"ATLAS_CKPT_EVERY={CKPT_EVERY} ATLAS_VAL_EVERY={VAL_EVERY} ATLAS_VAL_SEGS={VAL_SEGS} "
    f"ATLAS_LR={LR} ATLAS_WARMUP={WARMUP} ATLAS_TOTAL={TOTAL} ATLAS_BATCH={BATCH} "
    f"ATLAS_PROFILE={PROFILE} ATLAS_ALLOW_SHARD_CHANGE={os.environ.get('ATLAS_ALLOW_SHARD_CHANGE', '1')} "
    "LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH "
    "./target/release/t4_ascent 2>&1"
)
print(out)
# Utilization summary for the profile verdict.
try:
    _rows = [r.strip() for r in open(UTIL_CSV, encoding="utf-8") if r.strip()]
    _us = []
    for r in _rows:
        _u = r.split(",")[0].strip().rstrip("%")
        if _u.isdigit():
            _us.append(int(_u))
    if _us:
        print(f"UTIL samples={len(_us)} mean={sum(_us) / len(_us):.0f}% min={min(_us)}% max={max(_us)}%")
    else:
        print("UTIL no-parseable-samples")
except Exception as _e:
    print(f"UTIL summary failed: {_e}")
# sh_run already appended this block to the log; a second append would duplicate it.

# ── 4b. MOMENT-INTEGRITY CONTROL ARM (opt-in, used by the resume gate) ────────
# Replay the SAME checkpoint through the SAME steps, data order and LR schedule —
# with BOTH AdamW moments deliberately thrown away (ATLAS_ZERO_MOMENTS=1).
# Same weights, same batches, same schedule: the ONLY difference is m and v.
# If the two loss trajectories diverge, the persisted moments are demonstrably
# load-bearing rather than merely present. If they are bit-identical, the moments
# do no work at all and the format's claim is false. Either outcome is evidence
# for the record instead of trust in the operator's optimism.
if os.environ.get("ATLAS_MOMENT_CONTROL") and resume:
    print("CONTROL_ARM launching zero-moment replay of the same checkpoint")
    ck2 = "/kaggle/working/atlas_ckpt_zeromom.bin"
    rc2, out2 = sh_run(
        f"cd {WORK} && ATLAS_SHARD={shard} ATLAS_STEPS={STEPS} ATLAS_MAX_MINUTES={MAX_MIN} "
        f"ATLAS_CKPT={ck2} ATLAS_RESUME={resume} ATLAS_ZERO_MOMENTS=1 "
        f"ATLAS_LOG_EVERY={LOG_EVERY} ATLAS_CKPT_EVERY={CKPT_EVERY} "
        f"ATLAS_VAL_EVERY={VAL_EVERY} ATLAS_VAL_SEGS={VAL_SEGS} "
        f"ATLAS_LR={LR} ATLAS_WARMUP={WARMUP} ATLAS_TOTAL={TOTAL} "
        "LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH "
        "./target/release/t4_ascent 2>&1"
    )
    print(f"CONTROL_ARM rc={rc2} ckpt={ck2} exists={os.path.exists(ck2)}")
    if os.path.exists(ck2):
        print(f"CKPT_FILE_CONTROL {ck2} bytes={os.path.getsize(ck2)}")
sh("free -b")
sh("nvidia-smi")
if os.path.exists(CKPT):
    print(f"CKPT_FILE {CKPT} bytes={os.path.getsize(CKPT)}")
else:
    print("CKPT_FILE_MISSING")

# Stop the pulse and take ONE final reading, so the published curve ends where the
# run ended instead of at the last multiple of ATLAS_HB_EVERY.
HB_STOP.set()
hb_final(LOG)

# ── 5. Persist + exit code ───────────────────────────────────────────────────
with open(LOG, "w") as f:
    f.write("\n".join(log_lines))
print("ASCENT_LOG_WRITTEN", LOG)
if rc != 0 or "T4_ASCENT_OK" not in out:
    print("ASCENT_FAILED")
    raise SystemExit(1)
print("ASCENT_OK")
