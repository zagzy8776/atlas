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
const VOCAB: usize = 8000;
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
extern "C" __global__ void attn_fwd(const float* q, const float* k, const float* v,
                                    float* attn, int rows, int d, int nh, int hd, float inv_sqrt_hd) {
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    long total = (long)rows * nh;
    if (idx >= total) return;
    int i = (int)(idx % rows); int hh = (int)(idx / rows);
    long qi = (long)i * d + (long)hh * hd;
    float mx = -1e30f;
    float sc[256];
    for (int j = 0; j <= i; j++) {
        long kj = (long)j * d + (long)hh * hd;
        float s = 0.0f;
        for (int t = 0; t < hd; t++) s += q[qi + t] * k[kj + t];
        sc[j] = s * inv_sqrt_hd;
        if (sc[j] > mx) mx = sc[j];
    }
    float sum = 0.0f;
    for (int j = 0; j <= i; j++) { sc[j] = exp2f((sc[j] - mx) * 1.4426950f); sum += sc[j]; }
    for (int t = 0; t < hd; t++) {
        float acc = 0.0f;
        for (int j = 0; j <= i; j++) acc += sc[j] * v[(long)j * d + (long)hh * hd + t];
        attn[qi + t] = acc / sum;
    }
}

extern "C" __global__ void attn_bwd(const float* q, const float* k, const float* v,
                                    const float* d_attn, float* dq, float* dk, float* dv,
                                    int rows, int d, int nh, int hd, float inv_sqrt_hd) {
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    long total = (long)rows * nh;
    if (idx >= total) return;
    int i = (int)(idx % rows); int hh = (int)(idx / rows);
    long qi = (long)i * d + (long)hh * hd;
    float sc[256], da[256];
    float mx = -1e30f;
    for (int j = 0; j <= i; j++) {
        long kj = (long)j * d + (long)hh * hd;
        float s = 0.0f;
        for (int t = 0; t < hd; t++) s += q[qi + t] * k[kj + t];
        sc[j] = s * inv_sqrt_hd;
        if (sc[j] > mx) mx = sc[j];
    }
    float sum = 0.0f;
    for (int j = 0; j <= i; j++) { sc[j] = exp2f((sc[j] - mx) * 1.4426950f); sum += sc[j]; }
    for (int j = 0; j <= i; j++) sc[j] /= sum;
    for (int j = 0; j <= i; j++) {
        long kj = (long)j * d + (long)hh * hd;
        float s = 0.0f;
        for (int t = 0; t < hd; t++) s += d_attn[qi + t] * v[kj + t];
        da[j] = s;
        for (int t = 0; t < hd; t++) atomicAdd(&dv[kj + t], sc[j] * d_attn[qi + t]);
    }
    float dot_sum = 0.0f;
    for (int j = 0; j <= i; j++) dot_sum += sc[j] * da[j];
    for (int j = 0; j <= i; j++) {
        float dsc = sc[j] * (da[j] - dot_sum) * inv_sqrt_hd;
        long kj = (long)j * d + (long)hh * hd;
        for (int t = 0; t < hd; t++) {
            atomicAdd(&dk[kj + t], dsc * q[qi + t]);
            atomicAdd(&dq[qi + t], dsc * k[kj + t]);
        }
    }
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
    attn_fwd: CudaFunction,
    attn_bwd: CudaFunction,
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
        attn_fwd: f("attn_fwd")?,
        attn_bwd: f("attn_bwd")?,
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
    // saved forward activations per layer
    acts: Vec<LayerActs>,
    // forward scratch
    x: CudaSlice<f32>,        // s×D running residual
    final_norm: CudaSlice<f32>, // (s-1)×D
    logits: CudaSlice<f32>,     // (s-1)×VOCAB
    dlogits: CudaSlice<f32>,    // (s-1)×VOCAB
    ids: CudaSlice<i32>,        // s
    loss: CudaSlice<f32>,       // 1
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
            // attention: attn = softmax(q k^T /sqrt) v  (causal)
            {
                let mut b = st.launch_builder(&self.k.attn_fwd);
                b.arg(&*q);
                b.arg(&*k);
                b.arg(&*vv);
                b.arg(&mut *attn);
                b.arg(&s_i);
                b.arg(&d_i);
                b.arg(&nh_i);
                b.arg(&hd_i);
                b.arg(&inv_sqrt_hd);
                let nthreads = (s * HEADS) as u32;
                unsafe { b.launch(LaunchConfig::for_num_elems(nthreads)) }.expect("attn");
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
        }
        self.head_forward(s);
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
            // d_attn = d_xm @ wo^T  (s×D)
            unsafe {
                gemm_rm(&self.blas, false, true, s, D, D, 1.0, 0.0, &self.d_xm, &self.w[base + 5], &mut self.d_attn).expect("d_attn");
            }
            // dWo += attn^T @ d_xm  (D×D)
            unsafe {
                gemm_rm(&self.blas, true, false, D, D, s, 1.0, 1.0, &self.acts[l].attn, &self.d_xm, &mut self.g[base + 5]).expect("dWo");
            }
            // attention backward: zero d_q/d_k/d_v (atomicAdd accumulates), then launch.
            for buf in [&mut self.d_q, &mut self.d_k, &mut self.d_v] {
                let mut b = st.launch_builder(&self.k.vec_zero);
                b.arg(buf);
                let n = s * D;
                b.arg(&n);
                unsafe { b.launch(LaunchConfig::for_num_elems(n as u32)) }.expect("zero qkv");
            }
            {
                let mut b = st.launch_builder(&self.k.attn_bwd);
                b.arg(&self.acts[l].q);
                b.arg(&self.acts[l].k);
                b.arg(&self.acts[l].vv);
                b.arg(&self.d_attn);
                b.arg(&mut self.d_q);
                b.arg(&mut self.d_k);
                b.arg(&mut self.d_v);
                b.arg(&s_i);
                b.arg(&d_i);
                b.arg(&nh_i);
                b.arg(&hd_i);
                b.arg(&inv_sqrt_hd);
                let nthreads = (s * HEADS) as u32;
                unsafe { b.launch(LaunchConfig::for_num_elems(nthreads)) }.expect("attn bwd");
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
        norm
    }

    /// AdamW over every tensor, bias-corrected at step `t`, decoupled wd.
    fn adamw(&mut self, lr: f32, wd: f32, t: u32) {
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
    }

    /// One optimizer step on a segment: zero grads, forward, backward, clip, update.
    /// Returns (loss, grad_norm). Mirrors the CPU `train_on_batch_segmented_ref`.
    fn train_step(&mut self, tokens: &[u32], lr: f32, wd: f32, clip: f32, t: u32) -> (f32, f32) {
        self.zero_grads();
        self.forward(tokens);
        let loss = self.read_loss();
        self.backward(tokens);
        let gn = self.grad_clip(clip);
        self.adamw(lr, wd, t);
        (loss, gn)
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
        .unwrap_or_else(|_| "/kaggle/input/atlas-wikitext-chunk/wikitext100k.shard.bin".to_string());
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
            .unwrap_or_else(|_| "/kaggle/input/atlas-wikitext-chunk/wikitext100k.shard.bin".to_string());
        let tokens = load_shard_tokens(&shard).map_err(|e| format!("shard {shard}: {e}"))?;
        return run_xray(&ctx, &tokens);
    }

    // GRADIENT PARITY GATE: grade the DERIVATIVE before spending compute on it.
    if std::env::var("ATLAS_GRADCHECK").is_ok() {
        let shard = std::env::var("ATLAS_SHARD")
            .unwrap_or_else(|_| "/kaggle/input/atlas-wikitext-chunk/wikitext100k.shard.bin".to_string());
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
        return Err(format!(
            "ckpt: shard mismatch (ckpt {ntok_ck} tokens vs shard {ntok}) — refusing to resume"
        ));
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
        // tokens appear in the segment — no more (aliasing) and no fewer (dropped).
        if name == "embed" {
            let distinct: std::collections::HashSet<u32> = seg.iter().cloned().collect();
            let mut nonzero_rows = 0usize;
            for r in 0..VOCAB {
                if g[r * D..(r + 1) * D].iter().any(|&v| v != 0.0) { nonzero_rows += 1; }
            }
            let ok_embed = nonzero_rows == distinct.len();
            pass &= ok_embed;
            println!(
                "  embed grad rows {nonzero_rows} == distinct segment tokens {} : {}",
                distinct.len(),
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
    println!("training_steps {steps} from_step {resume_step} lr {lr0} warmup {warmup} total {total} beta2 {B2} wd {wd} clip {clip}");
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
        // session replays the identical order.
        let epoch = (gstep / nseg) as u64;
        if epoch != cur_epoch {
            order = epoch_order(nseg, seed, epoch);
            cur_epoch = epoch;
            println!("epoch {epoch} begins at step {gstep}");
        }
        let (start, end) = train_segs[order[gstep % nseg]];
        let seg = &tokens[start..end];
        let lr = lr_at(gstep as u32, lr0, warmup, total);
        let t0 = Instant::now();
        let (loss, gn) = eng.train_step(seg, lr, wd, clip, (gstep + 1) as u32);
        eng.stream.synchronize().map_err(|e| format!("sync: {e}"))?;
        let ms = t0.elapsed().as_millis();
        step_ms.push(ms);
        if !loss.is_finite() {
            nonfinite += 1;
        } else if loss < best_loss {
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
            println!(
                "step {gstep} epoch {epoch} loss {loss:.6} lr {lr:.3e} grad_norm {gn:.4} ms {ms} vram_mb {vram_mb} elapsed_min {}",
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
            println!("CKPT_WRITTEN step {} path {ckpt_path} bytes {ckpt_bytes}", gstep + 1);
        }
    }
    // Never leave a run without a usable checkpoint (covers the graceful-stop path).
    if ckpt_bytes == 0 || ckpt_every == 0 {
        let last_g = resume_step + step_ms.len() as u64;
        ckpt_bytes = save_checkpoint(&eng, &ckpt_path, last_g, tokens.len())?;
        println!("CKPT_WRITTEN step {last_g} path {ckpt_path} bytes {ckpt_bytes}");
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

# The decode table: `id hexbytes` per line, exported from the BPE artifact whose
# fingerprint equals the shard header's. Embedded so the kernel needs no extra
# dataset and cannot silently pair a table with the wrong shard.
VOCAB_TXT = r'''0 00
1 01
2 02
3 03
4 04
5 05
6 06
7 07
8 08
9 09
10 0a
11 0b
12 0c
13 0d
14 0e
15 0f
16 10
17 11
18 12
19 13
20 14
21 15
22 16
23 17
24 18
25 19
26 1a
27 1b
28 1c
29 1d
30 1e
31 1f
32 20
33 21
34 22
35 23
36 24
37 25
38 26
39 27
40 28
41 29
42 2a
43 2b
44 2c
45 2d
46 2e
47 2f
48 30
49 31
50 32
51 33
52 34
53 35
54 36
55 37
56 38
57 39
58 3a
59 3b
60 3c
61 3d
62 3e
63 3f
64 40
65 41
66 42
67 43
68 44
69 45
70 46
71 47
72 48
73 49
74 4a
75 4b
76 4c
77 4d
78 4e
79 4f
80 50
81 51
82 52
83 53
84 54
85 55
86 56
87 57
88 58
89 59
90 5a
91 5b
92 5c
93 5d
94 5e
95 5f
96 60
97 61
98 62
99 63
100 64
101 65
102 66
103 67
104 68
105 69
106 6a
107 6b
108 6c
109 6d
110 6e
111 6f
112 70
113 71
114 72
115 73
116 74
117 75
118 76
119 77
120 78
121 79
122 7a
123 7b
124 7c
125 7d
126 7e
127 7f
128 80
129 81
130 82
131 83
132 84
133 85
134 86
135 87
136 88
137 89
138 8a
139 8b
140 8c
141 8d
142 8e
143 8f
144 90
145 91
146 92
147 93
148 94
149 95
150 96
151 97
152 98
153 99
154 9a
155 9b
156 9c
157 9d
158 9e
159 9f
160 a0
161 a1
162 a2
163 a3
164 a4
165 a5
166 a6
167 a7
168 a8
169 a9
170 aa
171 ab
172 ac
173 ad
174 ae
175 af
176 b0
177 b1
178 b2
179 b3
180 b4
181 b5
182 b6
183 b7
184 b8
185 b9
186 ba
187 bb
188 bc
189 bd
190 be
191 bf
192 c0
193 c1
194 c2
195 c3
196 c4
197 c5
198 c6
199 c7
200 c8
201 c9
202 ca
203 cb
204 cc
205 cd
206 ce
207 cf
208 d0
209 d1
210 d2
211 d3
212 d4
213 d5
214 d6
215 d7
216 d8
217 d9
218 da
219 db
220 dc
221 dd
222 de
223 df
224 e0
225 e1
226 e2
227 e3
228 e4
229 e5
230 e6
231 e7
232 e8
233 e9
234 ea
235 eb
236 ec
237 ed
238 ee
239 ef
240 f0
241 f1
242 f2
243 f3
244 f4
245 f5
246 f6
247 f7
248 f8
249 f9
250 fa
251 fb
252 fc
253 fd
254 fe
255 ff
256 6520
257 7320
258 7468
259 6420
260 6e20
261 6572
262 7420
263 74686520
264 696e
265 2c20
266 616e
267 656420
268 7920
269 6f72
270 6172
271 616c
272 2e20
273 7469
274 6f20
275 7265
276 6620
277 6f6e
278 657220
279 6f6620
280 6120
281 6720
282 656e
283 616e6420
284 6f6e20
285 696e20
286 696e6720
287 617320
288 6f75
289 7374
290 746f20
291 657320
292 6174
293 6869
294 726f
295 202c20
296 6368
297 656c
298 6d20
299 6963
300 616e20
301 6f6c
302 617420
303 686520
304 6974
305 616c20
306 666f72
307 4020
308 6973
309 746820
310 2220
311 696c
312 6173
313 7572
314 6563
315 6163
316 77617320
317 6f6d
318 6573
319 6972
320 616d
321 617469
322 656e20
323 402d
324 402d4020
325 6f77
326 7269
327 6f662074686520
328 6c7920
329 7769
330 697320
331 656d
332 7369
333 54686520
334 6469
335 7468617420
336 706c
337 666f7220
338 6164
339 6768
340 6c20
341 6b20
342 756e
343 7769746820
344 277320
345 636820
346 6861
347 73202c20
348 6c69
349 6167
350 7573
351 6574
352 65726520
353 627920
354 6576
355 6f73
356 656e7420
357 7261
358 65202c20
359 756c
360 636f6e
361 3139
362 656e74
363 202e20
364 766520
365 70726f
366 6c65
367 696e2074686520
368 6c6520
369 2820
370 68697320
371 6f70
372 6265
373 7375
374 6174696f6e20
375 6465
376 6275
377 74656420
378 6f76
379 6162
380 3020
381 656172
382 6f7220
383 746865
384 6f756e
385 6170
386 6578
387 636f6d
388 7765726520
389 74696f6e20
390 73202e20
391 726f6d20
392 617920
393 697420
394 6f63
395 66726f6d20
396 3230
397 7370
398 7768
399 636520
400 7368
401 7275
402 776869
403 636c
404 0a20
405 6577
406 726563
407 65727320
408 656420746f20
409 696d
410 756d
411 2e2054686520
412 7669
413 726573
414 6561
415 6f7264
416 696320
417 74657220
418 74696d
419 2920
420 6f64
421 617220
422 7365
423 6174656420
424 7468657220
425 2c20616e6420
426 6f74
427 7020
428 496e20
429 706572
430 746572
431 6666
432 6475
433 69747920
434 6179
435 61746520
436 697368
437 7175
438 6f6e7320
439 6f756768
440 696e67
441 68616420
442 6f67
443 746963
444 72616e
445 697220
446 6f7572
447 65642074686520
448 776869636820
449 737420
450 61726520
451 6d61
452 6f7420
453 656420627920
454 e280
455 696e672074686520
456 747320
457 3b20
458 616d6520
459 706172
460 6c6420
461 62657220
462 746f2074686520
463 736f20
464 616c6c20
465 65206f6620
466 706f72
467 6964
468 3120
469 5374
470 626520
471 6d616e
472 6176
473 6f6e2074686520
474 7564
475 616c6c7920
476 6669
477 2e2041
478 3220
479 656420696e20
480 6f757420
481 666972
482 61727920
483 65737420
484 6976
485 69657320
486 616c6c
487 626c
488 6865
489 6f6e6520
490 776f72
491 747572
492 7472
493 20402d4020
494 6f6f
495 646572
496 68657220
497 616c736f20
498 6f6e6720
499 6f6c6c
500 3520
501 746865697220
502 7461
503 323030
504 657420
505 6570
506 3320
507 9320
508 e2809320
509 7363
510 657720
511 706f
512 69747320
513 7477
514 7320616e6420
515 6674657220
516 736869
517 656e64
518 6f756e6420
519 4368
520 616e64
521 3420
522 6f776e20
523 657374
524 666f722074686520
525 6967
526 4120
527 696e6520
528 617474
529 61202c20
530 6f75676820
531 6e6f7420
532 67687420
533 73206f6620
534 6573202c20
535 2e200a20
536 6f756c6420
537 6f7468657220
538 6f726520
539 2e0a
540 6920
541 666c
542 68617320
543 696c6c
544 646573
545 496e
546 2e2048
547 6f6e616c20
548 202c20616e6420
549 323031
550 62757420
551 6f737420
552 656e6420
553 666972737420
554 667420
555 2e2054
556 697469
557 64657220
558 647563
559 6b6520
560 3620
561 7574
562 6177
563 6f6d6520
564 6265656e20
565 7468697320
566 656c7920
567 70726573
568 737472
569 666f726d
570 617373
571 6861766520
572 726974
573 6d656e7420
574 6572202c20
575 74776f20
576 6564
577 3138
578 402e
579 61737420
580 77686f20
581 402e4020
582 73706563
583 616972
584 736563
585 61726420
586 657920
587 6775
588 707265
589 656c20
590 626f
591 6f766572
592 646973
593 736f6e20
594 61742074686520
595 637265
596 66696c
597 736572
598 6f7720
599 6772
600 616c6275
601 7068
602 617264
603 79656172
604 776974682074686520
605 303020
606 69736820
607 636f6e74
608 636f6d6d
609 6f6c6f67
610 616420
611 556e
612 3720
613 69616c20
614 6f757320
615 616e642074686520
616 2c4020
617 6665
618 6d696e
619 402c4020
620 7765
621 6f727920
622 636c7564
623 3a20
624 74696e6720
625 61726b
626 2e20496e20
627 4172
628 6f62
629 6173206120
630 6174657220
631 6f7264616e20
632 4a6f7264616e20
633 6564206120
634 636861
635 7070
636 6d65
637 616e7420
638 416e
639 626563
640 696f6e20
641 616674657220
642 757320
643 706c6179
644 506f6c
645 7970
646 202c2074686520
647 73656c
648 656d62657220
649 746861742074686520
650 73747275
651 6175
652 676520
653 7072
654 656e636520
655 66726f6d2074686520
656 73686520
657 726567
658 637269
659 61636b
660 7075
661 73207765726520
662 696420
663 6f6666
664 72656520
665 6572616c20
666 617269
667 706f73
668 416c
669 6d696c
670 3820
671 4920
672 696e636c7564
673 6d616e20
674 7468657920
675 6f776e
676 6f6c6420
677 6d6f726520
678 616e6e
679 6963616c20
680 697374
681 766572
682 63686172
683 61676520
684 676f
685 756520
686 66696e
687 2e2053
688 61646520
689 61696e
690 61636b20
691 3920
692 6f76657220
693 79202c20
694 6174696f6e7320
695 696e746572
696 6c656173
697 497420
698 746520
699 636172
700 61736f6e20
701 646520
702 576865
703 313939
704 427269
705 626173
706 576865656c
707 6d6f6e
708 616e636520
709 6f757220
710 72656c656173
711 61626c6520
712 74696d6520
713 676f64
714 697a
715 6d6f737420
716 6564202c20
717 616c62756d20
718 656c6c
719 6b696e6720
720 6d7573
721 7065
722 65736520
723 576865656c657220
724 636f
725 656f6c6f67
726 736b
727 74206f6620
728 65726e20
729 6b6e
730 202e2054686520
731 657373
732 747261
733 647572
734 6f6e67
735 656e747320
736 74686f75676820
737 656e63
738 75726520
739 636861656f6c6f67
740 736576
741 616e63
742 74202c20
743 2e202220
744 6f6e6c7920
745 73202c20616e6420
746 64696e6720
747 6974656420
748 736820
749 737562
750 2e20486520
751 7075626c
752 737469
753 757020
754 776f756c6420
755 646563
756 696e206120
757 736520
758 7374727563
759 7570
760 656c6c20
761 656e7469
762 736561736f6e20
763 416d
764 696120
765 7379
766 726f77
767 65737320
768 6e756d
769 706f6c
770 6573206f6620
771 706c6163
772 22202c20
773 676e
774 61732074686520
775 6a6563
776 746872
777 69746520
778 70726f647563
779 6967687420
780 657320616e6420
781 6f736520
782 706f696e
783 6f6e6420
784 68696768
785 746f
786 6f77657220
787 4272697469
788 616c7320
789 696e6720746f20
790 2c2074686520
791 72656e
792 69636520
793 73696f6e20
794 66696c6d20
795 476572
796 746872656520
797 7368697020
798 6f66
799 68652077617320
800 6265696e6720
801 29202c20
802 7475
803 706c6520
804 74696d6f6e
805 6363
806 696c20
807 7369676e
808 6d616e7920
809 7361
810 737572
811 4272697469736820
812 67656e
813 74656e20
814 756d20
815 77726974
816 68696d20
817 6d61696e
818 6567
819 6820
820 74696320
821 6c616e6420
822 7465
823 707269
824 697469657320
825 73657276
826 4175
827 596f72
828 636869
829 746f72
830 6564207468617420
831 726561
832 73697374
833 626567
834 61626f757420
835 6c6172
836 6e657720
837 2720
838 6d6973
839 6174657320
840 77697468206120
841 7375636820
842 6f756e64
843 61696e20
844 666163
845 6564206f6e20
846 61726d
847 656c6420
848 616363
849 6f6c6c6f77
850 496e6469
851 6d6f
852 6f79
853 746f20626520
854 6174696f6e616c20
855 7261667420
856 617a
857 6d6574
858 7468616e20
859 69737420
860 6f6f6b20
861 626574
862 666f726520
863 7768656e20
864 402c402030
865 426c
866 73656e6420
867 7820
868 7768696c6520
869 63656e74
870 6e616d
871 6220
872 6f776e73656e6420
873 626c6520
874 73746172
875 6c657320
876 726520
877 696e74
878 74696f6e7320
879 5468
880 6d61646520
881 596f726b20
882 746561
883 616c69
884 6174696f6e
885 6f7020
886 73202e2054686520
887 776865726520
888 73686970
889 4567
890 747920
891 456e
892 62656c
893 7468656e20
894 6f6369
895 65642062792074686520
896 74696d6f6e7920
897 45677970
898 636176
899 646576
900 6c6174657220
901 756c617220
902 6c6f63
903 726963
904 736d
905 617070
906 506f6c69736820
907 6675
908 67616d6520
909 696e746f20
910 696e203139
911 436f6c
912 77697468
913 756e64657220
914 75737420
915 6275696c
916 7468656d20
917 617374
918 29202e20
919 726f6e
920 616e7320
921 6172636861656f6c6f67
922 62792074686520
923 7765656e20
924 617573
925 666572
926 677265
927 736f6d6520
928 6f75746820
929 696c7920
930 6265666f726520
931 6e756d62657220
932 6562
933 686f6c
934 2e2046
935 626f746820
936 696e76
937 756c6c
938 402c402030303020
939 616e7920
940 666f6c6c6f77
941 6f706572
942 6f68
943 63686f
944 636f6d70
945 7365636f6e6420
946 6b6e6f776e20
947 436f6d
948 666963
949 77656c6c20
950 79696e6720
951 656420696e2074686520
952 68697374
953 65617220
954 6f6f6420
955 73656c6620
956 626572
957 636572
958 64696666
959 6174696f6e206f6620
960 74696f6e206f6620
961 77617920
962 746865736520
963 7469766520
964 6469726563
965 4f6e20
966 6c696e
967 6d6174
968 6e696e6720
969 656e67
970 6973206120
971 43687269
972 546f776e73656e6420
973 6c6f73
974 746c7920
975 6f726420
976 72657320
977 65202c20616e6420
978 6265747765656e20
979 766973
980 65616420
981 4e657720
982 6661
983 6d6f76
984 746c6520
985 696e67206120
986 636f6d706c
987 7465616d20
988 63756c
989 646f
990 737570
991 636f6e74696e
992 637261667420
993 6d6172
994 73696e67
995 616e67
996 6564207769746820
997 74696f6e
998 6b7320
999 2e20497420
1000 656d656e7420
1001 706f727420
1002 626567616e20
1003 7472616e
1004 72656d61696e
1005 436c
1006 4c65
1007 4e6f72
1008 616b
1009 6d656d
1010 7a20
1011 65726963
1012 6f6e64
1013 776f726b20
1014 5320
1015 6566
1016 746f6e20
1017 6561726c7920
1018 69742077617320
1019 626563616d6520
1020 6f66666963
1021 636f756c6420
1022 66756e
1023 736f6c
1024 656420617320
1025 2e2042
1026 2e204d
1027 73636f72
1028 7365766572616c20
1029 706f7369
1030 636861726163
1031 72656c
1032 6c696b6520
1033 6f7665726e
1034 676f647320
1035 6f7573
1036 6174696e6720
1037 6d69
1038 616c6520
1039 6f6c20
1040 656374656420
1041 616d70
1042 66656174
1043 436872697374
1044 4d6172
1045 636170
1046 68756d
1047 746f7220
1048 313934
1049 70657269
1050 63616e20
1051 666f757220
1052 6879
1053 746865726520
1054 7369646520
1055 646570
1056 656420746f2074686520
1057 646573637269
1058 436172
1059 67616d
1060 6e6f20
1061 7720
1062 9420
1063 7320696e20
1064 726f73
1065 756e646572
1066 73756363
1067 e2809420
1068 7475726520
1069 416d65726963
1070 617070656172
1071 656420666f7220
1072 696c6c20
1073 6f776576
1074 6c696f6e20
1075 7265636f7264
1076 7265636f726420
1077 656976
1078 6d7920
1079 696e63
1080 6f726967
1081 64697363
1082 46657920
1083 647265
1084 6c6f6e6720
1085 313938
1086 7475726e
1087 7468726f75676820
1088 6767
1089 656420616e6420
1090 2e2044
1091 2e2057
1092 746976
1093 726f70
1094 6f7567687420
1095 7461696e
1096 2e205468
1097 456779707469
1098 436f6e
1099 61766520
1100 63616c6c
1101 677261
1102 6b202c20
1103 77696e
1104 4765726d616e20
1105 736f6e6720
1106 746c
1107 706c617920
1108 556e6974656420
1109 647572696e672074686520
1110 486520
1111 4e42
1112 676f6c6420
1113 69616e20
1114 6e6f72
1115 61637420
1116 69766572
1117 616972637261667420
1118 646576656c
1119 4c20
1120 4e6f76
1121 68616c
1122 747269
1123 74686572
1124 6f6d696e
1125 61626c
1126 686164206265656e20
1127 6465736967
1128 6f726967696e
1129 31202c20
1130 4a6f68
1131 616d20
1132 62616c6c20
1133 6e6f
1134 727920
1135 616e74696d6f6e7920
1136 736964
1137 696e677320
1138 4368726973746d
1139 412e20
1140 4d7573
1141 646f6c6c
1142 76617269
1143 616c202c20
1144 726570726573
1145 726563656976
1146 66696c6d
1147 61696e737420
1148 4368726973746d617320
1149 6272
1150 73656e
1151 76696e6720
1152 7468656d
1153 7761732074686520
1154 706f7274
1155 6f7765766572202c20
1156 6f66206120
1157 74656420746f20
1158 67726f756e6420
1159 62726f
1160 64616d
1161 6f666620
1162 4d617920
1163 646974696f6e20
1164 616761696e737420
1165 7370656369657320
1166 64657363726962
1167 646576656c6f70
1168 696768
1169 6c6c20
1170 e0b8
1171 616c74686f75676820
1172 6573207765726520
1173 6974746c6520
1174 697479206f6620
1175 73657269657320
1176 6a65637420
1177 7375636820617320
1178 4163
1179 6261636b20
1180 666f756e6420
1181 73616d6520
1182 732074686520
1183 737461746520
1184 666f726d20
1185 65202c2074686520
1186 6f6363
1187 6f636b20
1188 7361696420
1189 30202c20
1190 726f6e20
1191 66616d
1192 6c6179
1193 747265
1194 74206f662074686520
1195 696e636520
1196 616c6b
1197 656d70
1198 65747920
1199 333020
1200 4164
1201 576f72
1202 636f756e
1203 69202c20
1204 6e65
1205 6f20402d4020
1206 666f7263
1207 746963616c20
1208 67726f75
1209 2420
1210 34202c20
1211 4d61
1212 4f63
1213 6375
1214 64617920
1215 6f6420
1216 7320746f20
1217 742074686520
1218 6f7267
1219 74696f6e616c20
1220 726573756c
1221 697368656420
1222 6d61696e20
1223 6265727320
1224 666520
1225 6f706c6520
1226 61726c7920
1227 69737375
1228 646966666572
1229 4e6f76656d62657220
1230 64656d
1231 6b656420
1232 6c6c
1233 686976
1234 656c6563
1235 666f72206120
1236 636f6c6c
1237 6f6f74
1238 73206f662074686520
1239 6f727420
1240 2e2050
1241 6973696f6e20
1242 7369766520
1243 6174696f6e202c20
1244 76696577
1245 6561636820
1246 6669766520
1247 66756c20
1248 35202c20
1249 696465
1250 6c6967687420
1251 706172746963
1252 676f6420
1253 5420
1254 6d6520
1255 726576
1256 737465
1257 2220616e6420
1258 6c6967
1259 6576657220
1260 72756a
1261 656176
1262 696c6c6f20
1263 68617665206265656e20
1264 62656c69
1265 33202c20
1266 53686976
1267 676976
1268 706f70
1269 65206f662074686520
1270 74686f72
1271 616e7469
1272 65642068697320
1273 7469657320
1274 6f7574
1275 73747269
1276 69636b20
1277 6578636176
1278 7461696e20
1279 647572696e6720
1280 72756a696c6c6f20
1281 2f20
1282 4949
1283 4a75
1284 62617474
1285 646963
1286 6a6f
1287 6b656e20
1288 776172
1289 656e73
1290 696e67202c20
1291 6f75746520
1292 7374616e64
1293 776173206120
1294 617469766520
1295 6465697469657320
1296 617070726f
1297 636c75
1298 6d696c6c696f6e20
1299 746f62657220
1300 4f63746f62657220
1301 474120
1302 616368
1303 617572
1304 6269
1305 70657220
1306 707572
1307 746f6f6b20
1308 6120616e6420
1309 75727920
1310 64696420
1311 61797320
1312 75746520
1313 617720
1314 4e6f72746820
1315 506172
1316 676c
1317 686572
1318 6c616e64
1319 6f78
1320 736f6d
1321 7973
1322 617265
1323 6669656c6420
1324 4e424120
1325 446563
1326 68656c
1327 736974
1328 616e74
1329 61736520
1330 616374696f6e20
1331 6c6567
1332 666c75
1333 616c62756d
1334 6172647320
1335 696e636c7564696e6720
1336 636f6e74696e75
1337 4973
1338 5265
1339 5472756a696c6c6f20
1340 74686972
1341 65726e
1342 6167756520
1343 313933
1344 656e746c7920
1345 6f636b
1346 6f677261
1347 6177617920
1348 6f7665726e6d656e7420
1349 667572
1350 616e64206120
1351 73746f72
1352 72617070
1353 636f6e7374727563
1354 6c656164
1355 6c65667420
1356 706f7274656420
1357 636f6e74726f
1358 6c617267
1359 2520
1360 466c
1361 47656e
1362 617669
1363 66756c
1364 6e69
1365 706563
1366 75636820
1367 657263
1368 696e746f2074686520
1369 696e637265
1370 72657175
1371 646572736f6e20
1372 2e0a54686520
1373 313020
1374 436869
1375 546861
1376 6c6f
1377 706f77657220
1378 75616c20
1379 77617220
1380 65747320
1381 636f6e7369
1382 636c6f73
1383 686173206265656e20
1384 6d7573696320
1385 686973746f727920
1386 456779707469616e20
1387 477265
1388 4d696e
1389 647261
1390 6d6f64
1391 6d61726b
1392 6f6d20
1393 746f7020
1394 c3ad
1395 73747564
1396 656d706c
1397 6c696d
1398 73696e676c6520
1399 323020
1400 4a756e
1401 617468
1402 61696c
1403 636f72
1404 6d6f72
1405 6e6577
1406 72656420
1407 616e73
1408 61727469
1409 6f7264657220
1410 69646520
1411 67656e6572
1412 646f776e20
1413 6e6174696f6e616c20
1414 7363686f
1415 7761726420
1416 6f6d616e20
1417 61677265
1418 313931
1419 202e200a20
1420 70726f74
1421 73706f6e
1422 636c6173
1423 72616e6720
1424 2e205468697320
1425 7965617220
1426 73796e
1427 416d65726963616e20
1428 4320
1429 6166
1430 61697220
1431 656b20
1432 6c696e6520
1433 6d656e74
1434 6d617920
1435 736f6369
1436 76656420
1437 65732061726520
1438 646976
1439 617072616e6720
1440 73202e200a20
1441 65727320616e6420
1442 70657273
1443 6f6e65206f662074686520
1444 657074
1445 706c61636520
1446 68616c6620
1447 417072
1448 4575
1449 7069
1450 77696e20
1451 73202220
1452 657273202c20
1453 616e6f7468657220
1454 2e2045
1455 6f6e206120
1456 6174656c7920
1457 697461727920
1458 696c69747920
1459 64697669
1460 68657920
1461 776f726c6420
1462 43686172
1463 4175737472
1464 556e69746564205374
1465 446563656d62657220
1466 656620
1467 686f6d6520
1468 696f757320
1469 72616c20
1470 726973
1471 61726f756e6420
1472 72657475726e
1473 61732077656c6c20
1474 6973656420
1475 617368
1476 69732074686520
1477 61646f20
1478 2920616e6420
1479 71756164
1480 77686963682077617320
1481 6d616a
1482 6175736520
1483 353020
1484 37202c20
1485 4a616e
1486 636f6c
1487 736c
1488 76657220
1489 6520746f20
1490 6572656420
1491 6f6e657320
1492 656e6e
1493 696e2068697320
1494 6f7520
1495 6174746572
1496 6576656e74
1497 636f6e7472
1498 202e20496e20
1499 6f756e6720
1500 74696d657320
1501 65737461626c
1502 2e200a2054686520
1503 7072657669
1504 636f6e7369646572
1505 4d69
1506 666f7572
1507 67756e
1508 68696e
1509 6e616d6520
1510 696e7374
1511 2c206120
1512 6173202220
1513 6d202820
1514 6f6d62
1515 70656f706c6520
1516 736d616c6c20
1517 6976657273
1518 4a6f686e20
1519 536869766120
1520 4672616e
1521 6168
1522 65657220
1523 6e6f74
1524 77726f
1525 696e666c75
1526 726f79
1527 6c65657420
1528 7768617420
1529 6f7567686f757420
1530 74727920
1531 6f6674656e20
1532 496e64696120
1533 706f736974696f6e20
1534 726570726573656e74
1535 616c6b79
1536 6f7267616e
1537 4173
1538 4c6f6e64
1539 526f75746520
1540 647275
1541 656666
1542 732061726520
1543 746865726e20
1544 617267
1545 65732074686520
1546 666f726420
1547 7572696e6720
1548 6164656d
1549 6576656e20
1550 706572666f726d
1551 2e20416e
1552 4c6f6e646f6e20
1553 36202c20
1554 4e6f
1555 64656c
1556 6d75636820
1557 706869
1558 616c6f6e6720
1559 2e204c
1560 6f662068697320
1561 73746174656420
1562 69636b
1563 7573656420
1564 313937
1565 6c65616420
1566 73756767
1567 3b2074686520
1568 617474656d70
1569 2e2053686520
1570 6d6f6e756d
1571 313220
1572 53657074
1573 646574
1574 6a75737420
1575 6e6563
1576 73756c
1577 73696e636520
1578 7461646f20
1579 756469
1580 7468202c20
1581 2e204f6e20
1582 73746174
1583 75727461646f20
1584 61637469
1585 73202c2074686520
1586 6f70656e
1587 2e204120
1588 616c6c6f77
1589 796561727320
1590 61726b677261
1591 416e646572736f6e20
1592 7075626c696320
1593 696e766f6c
1594 676f6c6420646f6c6c
1595 746869726420
1596 77726f746520
1597 53657074656d62657220
1598 61726b6772616620
1599 20616e6420
1600 626f72
1601 6966
1602 736f6e67
1603 74656e
1604 747970
1605 75616c6c7920
1606 74686f736520
1607 65727920
1608 696e697469
1609 666f726d616e
1610 69736520
1611 70726f6a65637420
1612 6174696f6e206f662074686520
1613 657870
1614 73657420
1615 2c20616e642074686520
1616 686f6c617920
1617 666f6c6c6f77696e6720
1618 636f6d706c6574
1619 576f726c6420
1620 62656c696576
1621 736f6d65
1622 71756164726f6e20
1623 32202c20
1624 4265737420
1625 42756c6c
1626 466f72
1627 4f6e
1628 536f75746820
1629 53686f6c617920
1630 61636820
1631 68656c6420
1632 696f6e
1633 6d70
1634 7369746520
1635 65642066726f6d20
1636 61202220
1637 726f63
1638 6f6d656e20
1639 7468617420686520
1640 6c696768
1641 70726f66
1642 64657374
1643 7365656e20
1644 7072657373
1645 313836
1646 617574686f72
1647 417567
1648 756e6465722074686520
1649 68756d616e20
1650 73756363657373
1651 6f726967696e616c20
1652 47656e6572616c20
1653 4a756e6520
1654 4341
1655 4b696e67
1656 526f636b20
1657 53617072616e6720
1658 554b
1659 626172
1660 636c65
1661 63616d6520
1662 657175
1663 6672
1664 6970
1665 697468
1666 70696c
1667 7069746520
1668 7473202c20
1669 7561727920
1670 726f6c6520
1671 757220
1672 64697374
1673 636c61
1674 73657175
1675 7473206f6620
1676 6d656469
1677 61667465722074686520
1678 66657272
1679 6e756d626572206f6620
1680 63616c6c656420
1681 6e6f74656420
1682 39202c20
1683 416674657220
1684 4a61636b
1685 4c6974746c6520
1686 5368
1687 56616c6b79
1688 647320
1689 6579
1690 6561737420
1691 69666963
1692 6e6174
1693 70617373
1694 7465727320
1695 756e20
1696 76616c
1697 657220616e6420
1698 696e67206f6620
1699 746f207265
1700 68696d
1701 65737369
1702 313935
1703 73706972
1704 2e20416674657220
1705 637269746963
1706 64657369676e
1707 646966666572656e7420
1708 50726f
1709 616572
1710 627572
1711 636972
1712 616e6520
1713 696e20776869636820
1714 61746f7220
1715 656c6576
1716 756e7469
1717 313932
1718 70726f63
1719 65787420
1720 696d706f7274
1721 416c6c20
1722 42726974
1723 4469
1724 4775
1725 54696d
1726 636570
1727 6565
1728 66656d
1729 69746820
1730 6c61746520
1731 6d756e
1732 6f7468
1733 72656c6967
1734 7374656420
1735 61746f727920
1736 61636520
1737 73686f77
1738 706572666f726d616e
1739 6d616b6520
1740 747572616c20
1741 4172636861656f6c6f67
1742 6d75736963
1743 7374697475
1744 706f6c69
1745 7468726f7567686f757420
1746 496e6469616e20
1747 6c6179657220
1748 6a6f696e
1749 417072696c20
1750 56616c6b797269
1751 756e74696c20
1752 202920
1753 426f
1754 626f6f
1755 6320
1756 636f7572
1757 6865616420
1758 6e6f7720
1759 707320
1760 2c2062757420
1761 616e6b
1762 726573706f6e
1763 61746f6e20
1764 616761696e20
1765 6f7669
1766 686164206120
1767 636f6d6d657263
1768 66696e616c20
1769 7265616368
1770 6c6172676520
1771 67726f757020
1772 4c6f
1773 64656420
1774 6c61
1775 79206f6620
1776 616c69747920
1777 6f202c20
1778 746f206120
1779 726967687420
1780 74686174202220
1781 636f6e73697374
1782 3120402e4020
1783 636f6d6d756e
1784 6869676820
1785 6275696c7420
1786 66617468657220
1787 6f75736c7920
1788 726563656976656420
1789 676976656e20
1790 556e697465642053746174657320
1791 4a616e7561727920
1792 43616e
1793 4772
1794 4e65
1795 57617220
1796 6467
1797 66726f6e
1798 67726f
1799 6c79
1800 6d79
1801 736368
1802 c582
1803 657320696e20
1804 7761732072656c656173
1805 6c6920
1806 6c657920
1807 646566
1808 6170706f696e
1809 6f7264696e6720746f20
1810 636f696e
1811 4e657720596f726b20
1812 66616d696c7920
1813 6675727468657220
1814 4272697461696e20
1815 56616c6b7972696120
1816 313520
1817 4369747920
1818 466562
1819 526563
1820 5b20
1821 62726561
1822 6c61737420
1823 6f727320
1824 6d202920
1825 616e202c20
1826 6574657220
1827 727561727920
1828 76696465
1829 69676e20
1830 2e0a496e20
1831 6d696c697461727920
1832 6d697373
1833 7472616e73
1834 766172696f757320
1835 466562727561727920
1836 426172
1837 5d20
1838 627269
1839 636174
1840 646f20
1841 667269
1842 676f7665726e6d656e7420
1843 6e65617220
1844 736f75
1845 c3a9
1846 73202820
1847 7468696e6720
1848 656420746861742074686520
1849 696e6720616e6420
1850 6573202820
1851 69736d20
1852 77617320616c736f20
1853 6578706c
1854 3120e2809320
1855 74616b6520
1856 747261696e
1857 6e616d656420
1858 686973746f72
1859 706572696f6420
1860 4d7573696320
1861 696e6372656173
1862 68696d73656c6620
1863 526f6d616e20
1864 536f7669
1865 555320
1866 5765737420
1867 65756d20
1868 696520
1869 696620
1870 6c6576
1871 6c6162
1872 6e75
1873 6f6f6e20
1874 766f63
1875 776174657220
1876 73207468617420
1877 7420696e20
1878 737479
1879 697420697320
1880 73706f72
1881 72756973
1882 70617274
1883 7075626c6963
1884 73746974
1885 63686172616374657220
1886 6465706963
1887 626174746c
1888 6f6772617068
1889 616374697669
1890 4153
1891 4578
1892 4561746f6e20
1893 46696e
1894 4675727461646f20
1895 4d61726b6772616620
1896 4f72
1897 506869
1898 536563
1899 5468697320
1900 657468657220
1901 67726f77
1902 68656176
1903 6d756c
1904 6e65787420
1905 74726f
1906 76657320
1907 652074686520
1908 65726f20
1909 696e6120
1910 72656164
1911 696e20323030
1912 657320746f20
1913 6167656420
1914 73202e20496e20
1915 6d656e74206f6620
1916 6f7665722074686520
1917 736b69202c20
1918 706f696e747320
1919 426c756520
1920 6d656d6265727320
1921 756e64657267726f756e6420
1922 73756767657374
1923 41756775737420
1924 436f72
1925 43756c6c
1926 4465
1927 4d6164
1928 63656e7420
1929 68656e20
1930 696d20
1931 6d6173
1932 7562
1933 776f6d656e20
1934 696e6475
1935 6564202220
1936 6564206f6e2074686520
1937 7374756469
1938 6c69666520
1939 656420746f20626520
1940 7475726e20
1941 626f61726420
1942 41726d7920
1943 706c6179657220
1944 6c6f63616c20
1945 646964206e6f7420
1946 646976696e6520
1947 38202c20
1948 4d6f72
1949 506572
1950 57616c
1951 57696c
1952 6265737420
1953 636f75
1954 656173
1955 667265
1956 6c6174
1957 6c647265
1958 736861
1959 73656e7420
1960 766963
1961 696e657320
1962 6f6e20402d4020
1963 70726f7669
1964 73756d
1965 6669726520
1966 747261636b20
1967 656e64656420
1968 656e64696e6720
1969 666c6f
1970 666f726d657220
1971 61726b736f6e20
1972 617269616e20
1973 63617265657220
1974 436f6c756d
1975 776974686f757420
1976 6275696c64696e6720
1977 436c61726b736f6e20
1978 7363686f6f6c
1979 68696e6420
1980 6c6472656e20
1981 4a616d
1982 4a6577
1983 4d63
1984 4e6174696f6e616c20
1985 53686520
1986 5371756164726f6e20
1987 576172
1988 637572
1989 667275
1990 6c65737320
1991 6d656e20
1992 6e657220
1993 736f75746820
1994 75626c
1995 78696d
1996 6520402d4020
1997 7320666f7220
1998 2c20776869636820
1999 7920616e6420
2000 61727420
2001 726574
2002 726576696577
2003 6f6e65206f6620
2004 7369626c6520
2005 313936
2006 202e2041
2007 656172636820
2008 6578616d
2009 7669657720
2010 696e67746f6e20
2011 6d616e64657220
2012 2e20417320
2013 556e6976657273
2014 6f6273657276
2015 6265636f6d6520
2016 6265636175736520
2017 506f6c616e6420
2018 7075626c697368
2019 736964656e7420
2020 61732077656c6c20617320
2021 4e6f2e20
2022 277420
2023 6472
2024 6569
2025 6d6974
2026 6e6f76
2027 73616c
2028 736578
2029 74656d
2030 657267
2031 2c20686520
2032 7265706f7274656420
2033 746820402d4020
2034 616d6f6e6720
2035 73697820
2036 706c616e6e
2037 6c69766520
2038 6f756e63
2039 6669656420
2040 2e20416c
2041 68656164
2042 3320e2809320
2043 7374726963
2044 7374696c6c20
2045 6f79616c20
2046 736869707320
2047 70726576696f757320
2048 43756c6c656e20
2049 31303020
2050 4765
2051 484c20
2052 507265
2053 5269
2054 61746820
2055 626f6f6b20
2056 636f70
2057 666c65657420
2058 6b6574
2059 70616e
2060 736574
2061 616e69
2062 6f6e6f6d
2063 6120402d4020
2064 73747320
2065 776173206e6f7420
2066 72696275
2067 73696d696c
2068 70726f6d6f
2069 626568696e6420
2070 6f647920
2071 776f726b
2072 776f756c6420626520
2073 4d6172636820
2074 6172656120
2075 42756c6c7320
2076 696d706f7274616e7420
2077 313120
2078 416c6920
2079 4275
2080 4649
2081 4672656e
2082 4974
2083 536220
2084 576869
2085 62616e6420
2086 686f
2087 69616c6c7920
2088 73617720
2089 696e64697669
2090 616e6465
2091 617269657320
2092 696e20323031
2093 6368202c20
2094 6368616e67
2095 6963616c6c7920
2096 646974696f6e616c20
2097 616476
2098 6561726c69
2099 73686f7720
2100 6f75726e
2101 65737465726e20
2102 2e200a20496e20
2103 65647920
2104 61726b657220
2105 7368652077617320
2106 72656c6561736520
2107 697a656420
2108 6465636964
2109 73747275636b20
2110 70726f64756374696f6e20
2111 7369676e69666963
2112 7772697474656e20
2113 6d61746572
2114 687967726f
2115 67616d657320
2116 6f63637570
2117 6d616a6f7220
2118 656c65766973696f6e20
2119 696e646976696475
2120 4177
2121 416972
2122 4665726e
2123 4c69
2124 616920
2125 6e6576657220
2126 746f77
2127 7420746f20
2128 656e74696f6e20
2129 6f75736520
2130 6573202c20616e6420
2131 61746976
2132 726976
2133 656d656e74
2134 73696f6e
2135 73686f72
2136 65617374
2137 61766572
2138 7363656e
2139 3a202220
2140 70726973
2141 726567696d
2142 7665727920
2143 726f6e6963
2144 737570706f727420
2145 64657369676e20
2146 41636164656d
2147 706f70756c617220
2148 49494920
2149 696e666c75656e63
2150 6472756d20
2151 636c61696d
2152 4c6974746c6520526f636b20
2153 426c7565204a61636b
2154 200a20
2155 2e2e
2156 436861
2157 446576
2158 48756e
2159 526f
2160 5375
2161 636173
2162 65616c
2163 68616e64
2164 69656e7420
2165 6c616e
2166 6e656420
2167 72756c
2168 726f756e6420
2169 72657469
2170 6120277320
2171 617320616e20
2172 6368616e
2173 6163726f73
2174 6164646974696f6e20
2175 73202c2062757420
2176 636f6e76
2177 73756666
2178 74696d65202c20
2179 706f7374
2180 4368726f6e6963
2181 202c20616e642074686520
2182 4a6f7264616e20277320
2183 706c6179656420
2184 74686579207765726520
2185 426c61636b
2186 6172636861656f6c6f676963616c20
2187 6c6f73617572
2188 646973636f766572
2189 6f6f7462616c6c20
2190 4a756c7920
2191 6566666563
2192 636f6d6d65726369616c20
2193 6170706f696e74656420
2194 4672656e636820
2195 2053
2196 3137
2197 323520
2198 4d6f6e
2199 6369747920
2200 64656e
2201 666176
2202 6b696e
2203 706174
2204 706f77
2205 7572657320
2206 77616e
2207 77696c6c20
2208 796f7520
2209 2c202220
2210 2c2077686f20
2211 7265706c6163
2212 696e6720696e20
2213 686962
2214 6368616d
2215 6174206120
2216 65766572
2217 726179
2218 7261696e
2219 636f6e636572
2220 6c6561737420
2221 6f7070
2222 6174696f6e20616e6420
2223 61626f
2224 61626c7920
2225 73686f7420
2226 76696f6c
2227 70617274206f6620
2228 3220e2809320
2229 747261636b
2230 76657273696f6e20
2231 706f6c69636520
2232 4765726d616e
2233 546865726520
2234 6f7065726174696f6e7320
2235 636f756e74727920
2236 65737461626c697368
2237 4d69636861
2238 66656d616c6520
2239 313420
2240 313720
2241 526570
2242 526f79616c20
2243 63617573
2244 63616d70
2245 65647563
2246 77656e7420
2247 776f6f6420
2248 616e696d
2249 6564202c20616e6420
2250 2e2022
2251 6572206f6620
2252 7374617220
2253 6f6c75
2254 69746572
2255 697320616c736f20
2256 756c61726c7920
2257 202e20486520
2258 70726f62
2259 736872
2260 73686f776e20
2261 7265737320
2262 6f64726f
2263 72616e67
2264 70617274206f662074686520
2265 3230303620
2266 496e73746974
2267 2e2048697320
2268 2e205468657920
2269 313820
2270 67756e20
2271 626f6469
2272 79656172202c20
2273 6665646572
2274 6665657420
2275 676f616c20
2276 61626c6520746f20
2277 7072696d
2278 6d6574616c20
2279 726520402d4020
2280 6772656174
2281 6265747765656e2074686520
2282 70696563
2283 726f636b20
2284 5265636f7264
2285 766964656f20
2286 6b657462616c6c20
2287 616e64657a20
2288 313320
2289 323120
2290 616666
2291 626f6e
2292 6568
2293 656572
2294 66657720
2295 6c65202c20
2296 7520
2297 796d
2298 6564206f6620
2299 696e67202220
2300 746820616e6420
2301 657373202c20
2302 69726f6e
2303 7269656420
2304 776974682068697320
2305 313920
2306 70726f706f73
2307 7465642074686520
2308 74696f6e206f662074686520
2309 73686f756c6420
2310 617465642074686520
2311 6964656e7469
2312 666967
2313 656420696e2052
2314 70726573656e7420
2315 70686f74
2316 6973747320
2317 636861727420
2318 70657469
2319 6368696c6472656e20
2320 436f6c6472756d20
2321 636861726163746572
2322 72656c6174696f6e
2323 72617070656420696e2052
2324 64726177
2325 636f6e747261637420
2326 70726f6665737369
2327 64657374726f79
2328 536f7669657420
2329 436f6c756d6275
2330 4a657769736820
2331 4368726f6e69636c657320
2332 29202e2054686520
2333 313620
2334 343020
2335 46696c
2336 527573
2337 5362
2338 5363
2339 536f6369
2340 5572616e
2341 5772617070656420696e2052
2342 656967687420
2343 6769
2344 6761766520
2345 686f7765766572202c20
2346 6b6d20
2347 6c696e6720
2348 7377
2349 74656e64
2350 74656c65766973696f6e20
2351 776f20
2352 6520616e6420
2353 6f72202c20
2354 61727320
2355 6f662048
2356 696e202920
2357 202c20776869636820
2358 6963616e20
2359 69726c
2360 616765206f6620
2361 6c656167756520
2362 6170706c
2363 636f6d62
2364 636c617373
2365 6d616b
2366 6d616b696e6720
2367 7061727420
2368 666c79696e6720
2369 656e64206f662074686520
2370 636f6d6d6f6e20
2371 556e696f6e20
2372 776565
2373 6d657468
2374 696e636c7564656420
2375 666572656e636520
2376 65786361766174696f6e20
2377 616e746120
2378 5472756a696c6c6f20277320
2379 66756c6c20
2380 4575726f70
2381 696e737465616420
2382 4173736f6369
2383 6d6f6e756d656e7420
2384 73756c66
2385 4d616465726f20
2386 3135
2387 42617474
2388 43656e74
2389 4e6176
2390 4e484c20
2391 596f756e6720
2392 646f6e20
2393 64726f
2394 6461746520
2395 686172
2396 68616e6420
2397 69656420
2398 6b696c6c
2399 6e6f6d696e
2400 746f74
2401 7320696e2074686520
2402 696e73706972
2403 617273656e
2404 616d62
2405 6174696320
2406 7573696e6720
2407 65766964
2408 74696f6e202c20
2409 6564206279206120
2410 747320616e6420
2411 74616b656e20
2412 402e40203520
2413 2e20496e2074686520
2414 41726b
2415 416c6c6f73617572
2416 61626f75742074686520
2417 73636f72696e6720
2418 63616e20626520
2419 4361726f6c
2420 746976656c7920
2421 64616d61676520
2422 636f6e74726f6c20
2423 576f726c642057617220
2424 6165726f64726f
2425 706f6c69746963616c20
2426 4a616d657320
2427 323420
2428 363020
2429 4146
2430 41697220
2431 4d6167
2432 534e
2433 617574
2434 62656e
2435 626f647920
2436 6372
2437 666f
2438 66656c
2439 666f63
2440 6d656e747320
2441 747275
2442 746f7572
2443 796e
2444 74686f7567687420
2445 656420616e20
2446 616c73202c20
2447 2e2052
2448 616e642068697320
2449 696e20313939
2450 696e67207468617420
2451 6573206f662074686520
2452 6f6c697468
2453 61636869
2454 65736869
2455 657374696d
2456 736978
2457 706c616e20
2458 6162696c69747920
2459 6f67657468657220
2460 6173736f6369
2461 726567756c617220
2462 73756273657175
2463 726f7720
2464 70726976
2465 616c69616e20
2466 6172636861656f6c6f6769737420
2467 6d6978
2468 666561747572
2469 696e766f6c76
2470 676f6c6420646f6c6c617220
2471 626f726e20
2472 4469726563
2473 56616c6b79726961204368726f6e69636c657320
2474 73696d696c617220
2475 726567696d6520
2476 2620
2477 4261726b657220
2478 46616972
2479 476f
2480 476162
2481 5020
2482 56696465
2483 656469
2484 686f70
2485 686f7720
2486 6c6f7720
2487 6c6974746c6520
2488 6d6f756e
2489 6d6964
2490 6e79
2491 706f74
2492 736f72
2493 73696c
2494 7573202c20
2495 776f6e20
2496 74687265
2497 657273202e20
2498 7420616e6420
2499 656420617420
2500 72656173
2501 696e203138
2502 61746120
2503 6974696e6720
2504 697374696320
2505 74682063656e74
2506 22202820
2507 6973202c20
2508 656d656e747320
2509 686176696e6720
2510 61676f67
2511 7573656420746f20
2512 72616469
2513 636f6e647563
2514 6f722074686520
2515 6578697374
2516 6964617920
2517 666966
2518 686173206120
2519 6372656174656420
2520 757020746f20
2521 746f6f20
2522 7465616d
2523 626567696e
2524 63656e7472616c20
2525 696e74726f
2526 77697468696e2074686520
2527 6661696c
2528 6d6f76656420
2529 646f6d20
2530 4c656167756520
2531 636f756c6420626520
2532 2e20546865736520
2533 707572706f73
2534 554b20
2535 66726167
2536 2e20416c74686f75676820
2537 6d6174657269616c20
2538 4665726e616e64657a20
2539 7072696d61727920
2540 5572616e696120
2541 42726f
2542 42696c6c
2543 4572
2544 486172
2545 494920
2546 536572
2547 537572
2548 5620
2549 6965202c20
2550 6b6120
2551 6c6164
2552 6d6972
2553 6e6176
2554 6e6967687420
2555 726120
2556 7468696e
2557 6e20277420
2558 657265
2559 696e646963
2560 2e204f
2561 726566
2562 7265616c20
2563 73746f6e6520
2564 666f72636520
2565 61736820
2566 7572696e672074686520
2567 656e202c20
2568 736962
2569 706c616e
2570 75736520
2571 646561746820
2572 61626f72
2573 6170657220
2574 7265636f67
2575 72657373
2576 71756172
2577 696e676c7920
2578 706f72747320
2579 6d616e6167
2580 6674202920
2581 7765656b20
2582 6265636f6d
2583 616e6e6f756e63
2584 616e6365206f6620
2585 576865656c65722077617320
2586 636f696e20
2587 7375626d6172
2588 456e67
2589 6469726563746f7220
2590 63756c747572616c20
2591 726f7373
2592 616761696e73742074686520
2593 636f6c6c6563
2594 706f70756c
2595 616c62756d202c20
2596 706572736f6e
2597 736f6e677320
2598 7375636365737366756c20
2599 75626c696320
2600 687967726f6d6574
2601 42696c6c626f61726420
2602 29202c20616e6420
2603 323220
2604 4d6564
2605 506f72
2606 5175
2607 62617220
2608 62616e64
2609 6772616e
2610 6c6f737420
2611 6d6572
2612 6d6167
2613 707261
2614 73656d
2615 746f67657468657220
2616 756b
2617 766f
2618 776174
2619 7761797320
2620 696e6a
2621 696e636820
2622 72656163
2623 726573706563
2624 657220696e20
2625 6173204c
2626 617465202c20
2627 6368696e6720
2628 6963756c
2629 222053
2630 7369616e20
2631 6c696b
2632 616775
2633 757365206f6620
2634 656e747920
2635 74656420627920
2636 636f6d65647920
2637 6f6369616c20
2638 696d70726f
2639 73636f70
2640 61202c2074686520
2641 3620402e4020
2642 7374727920
2643 617373696e
2644 7365636f6e64
2645 6d696e7574
2646 726567696f6e20
2647 676f64646573
2648 656e6365202c20
2649 706f6c6963
2650 746872656520402d4020
2651 63636f7264696e6720746f20
2652 6564206f6e206120
2653 6c6f636174656420
2654 7468726f7567682074686520
2655 62726f7567687420
2656 706172746963756c61726c7920
2657 72617070696e6720
2658 61666620
2659 416c6c20402d4020
2660 6163746976697469657320
2661 65697468657220
2662 6e6f76656c20
2663 52696368
2664 61626f766520
2665 4d69636861656c20
2666 536f636965747920
2667 6e796920
2668 687967726f6d6574726963
2669 446172
2670 486f7765766572202c20
2671 4b7572
2672 56617267
2673 6261636b
2674 636f766572
2675 6372756973
2676 6761
2677 676172
2678 686f72
2679 696f6e7320
2680 6a6f75726e
2681 6e6172
2682 70656e
2683 7061696e
2684 72696e6720
2685 72756e
2686 746f6e
2687 746f6d62
2688 76617469
2689 796f756e6720
2690 7a6520
2691 73203b20
2692 65642068696d20
2693 7265657420
2694 7265616374696f6e20
2695 6f662053
2696 656e7369766520
2697 616e642077617320
2698 6573207468617420
2699 657320696e2074686520
2700 6573202e2054686520
2701 656c706869
2702 6974616c20
2703 7572616c20
2704 756e69
2705 70726f70
2706 646569747920
2707 74656420696e20
2708 73202e2041
2709 73706f727420
2710 73686172
2711 636c6f736520
2712 657273207765726520
2713 73656173
2714 7465726d
2715 64756520746f20
2716 6669656c
2717 3230303720
2718 6465737069746520
2719 73706563696d
2720 6d696e75746520
2721 416e74696d6f6e7920
2722 61756469
2723 61756768
2724 656e7469616c20
2725 736561736f6e202c20
2726 706f696e7420
2727 6163636570
2728 646966666963756c
2729 7374616e64696e6720
2730 636c756220
2731 68656c70
2732 49736c616e6420
2733 66756c6c7920
2734 616e736669656c6420
2735 72656c6967696f757320
2736 7468726f7567686f75742074686520
2737 747261696e696e6720
2738 626174746c65736869
2739 6d756c7469
2740 74726f6f70
2741 48756e67
2742 66656c7420
2743 202820
2744 446f6d696e
2745 44617669
2746 486f72
2747 5468657920
2748 62616c
2749 636f20
2750 646f63
2751 65656e20
2752 686f6e
2753 686f6d
2754 6c6574
2755 726f756e64
2756 74696e672074686520
2757 c3b3
2758 73207769746820
2759 74686520666972737420
2760 2e204a6f7264616e20
2761 6f6e636520
2762 61202820
2763 696e2053
2764 7374657220
2765 73746f727920
2766 6f6c6620
2767 6174206e756d62657220
2768 68652068616420
2769 22204d
2770 7769666520
2771 666f722068697320
2772 6b206f6620
2773 277320666972737420
2774 757368
2775 636f6e7461696e
2776 656e746572
2777 657870657269
2778 73202e20486520
2779 66726f6d206120
2780 72756e20
2781 537472617070696e6720
2782 7370656369616c20
2783 7070657220
2784 706f737369626c6520
2785 6d6f7265207468616e20
2786 6261736b657462616c6c20
2787 7075626c697368656420
2788 74656368
2789 616c697468
2790 736d616c6c
2791 696e746f206120
2792 726573202820
2793 6d656d626572
2794 646570656e64
2795 2e20546865726520
2796 5468616b
2797 656d706c6f79
2798 73796e61676f67
2799 72657475726e656420746f20
2800 636c65617220
2801 66657272656420746f20
2802 7363686f6c
2803 446576696e20
2804 6c616e6775
2805 426c61636b6965202c20
2806 41726b616e73
2807 7072697661746520
2808 31202e20
2809 323320
2810 33202e20
2811 34202e20
2812 4166
2813 4769726c
2814 4c616420
2815 4e20402d4020
2816 547269
2817 616a
2818 616820
2819 63616d
2820 636f20402d4020
2821 646f75
2822 69616c
2823 6b657220
2824 6d656d62657220
2825 6d6967687420
2826 70726563
2827 726174
2828 766f6c
2829 7765737420
2830 c584
2831 7420402d4020
2832 696e6368
2833 656420697420
2834 6f7269657320
2835 726570
2836 72656167
2837 6f6620776869636820
2838 696e20616e20
2839 73747261
2840 726f616420
2841 656c202c20
2842 6174206c6561737420
2843 69736f64
2844 6973206e6f7420
2845 6c6966
2846 7573696e
2847 7468656174
2848 636f6d706172
2849 636f6d70657469
2850 77686f6d20
2851 66696775
2852 6976696c20
2853 747261646520
2854 657069736f64
2855 2e20486f7765766572202c20
2856 617373617373696e
2857 707265706172
2858 67726164
2859 726567756c
2860 736576656e20
2861 67656e6572616c20
2862 6174696f6e73202c20
2863 6265666f72652074686520
2864 6f7065726174696f6e20
2865 6f726967696e616c6c7920
2866 62726f6b656e20
2867 6f63637572
2868 7374656d20
2869 73746f726d20
2870 726571756972
2871 c3ad617a
2872 636c61737320
2873 526f757465203420
2874 616c6f6e67207769746820
2875 696e697469616c6c7920
2876 65617374206f662074686520
2877 706572666f726d616e636520
2878 46696e616c7320
2879 446570617274
2880 426c7565204a61636b65747320
2881 436f6c756d62757320
2882 5772617070656420696e2052656420
2883 4e61767920
2884 596f756e67204c616420
2885 6f6c697468696320
2886 47616262617220
2887 6173204c6c6f73
2888 566172676173204c6c6f73
2889 537472617070696e6720596f756e67204c616420
2890 41746c
2891 4272
2892 43726f
2893 436170
2894 4561726c7920
2895 4b68
2896 4f6666
2897 4f5420
2898 5065
2899 5020402d4020
2900 5241
2901 526976
2902 526f62
2903 5365
2904 5369
2905 5363686f
2906 536c6179657220
2907 63616e
2908 6361766520
2909 6361736520
2910 64656e20
2911 676c69
2912 69756d20
2913 6e6561726c7920
2914 736f6f6e20
2915 757469766520
2916 796c69
2917 65206120
2918 74686573
2919 65726120
2920 696e6768
2921 696e666f726d
2922 696e73747275
2923 6564206173206120
2924 746973
2925 61746f72
2926 69736c616e6420
2927 7468206f6620
2928 22202e2054686520
2929 696c69
2930 696c6520
2931 65737069746520
2932 7769646520
2933 656d626c
2934 6f73617572
2935 70726f6a6563
2936 6f706520
2937 73202e20497420
2938 697420277320
2939 696d6167
2940 6f747320
2941 3b20426c61636b6965202c20
2942 7061727469
2943 617661696c
2944 70757420
2945 616e6365202c20
2946 726f776e20
2947 6368696c6420
2948 776865726520686520
2949 456e6420
2950 696e20313938
2951 77697468696e20
2952 6d6174636820
2953 616d70696f6e
2954 4a6f686e
2955 64616d6167656420
2956 616e746920402d4020
2957 636f6e74726f6c6c
2958 6c617267656c7920
2959 4b696e67646f6d20
2960 686561767920
2961 73686170
2962 6561726c69657220
2963 6561737465726e20
2964 6368616e676520
2965 6661766f72
2966 636f6d62696e
2967 746f74616c20
2968 65766964656e636520
2969 6165726f64726f6d
2970 566964656f20
2971 696e74726f647563
2972 7265636f676e
2973 456e676c616e6420
2974 446f6d696e6963616e20
2975 41726b616e73617320
2976 35303020
2977 383020
2978 4162
2979 417761726420
2980 4e69
2981 506f
2982 507269
2983 506574
2984 5570
2985 5a61677265
2986 646c6520
2987 6461797320
2988 656564
2989 687572
2990 6d6f7468657220
2991 736163
2992 73617469
2993 736f6369616c20
2994 746563
2995 76656e
2996 76696c6c
2997 76657920
2998 9920
2999 73206120
3000 6572727920
3001 6172636869
3002 616c696120
3003 2e2043
3004 6572206f662074686520
3005 656e7320
3006 696e67206f662074686520
3007 73746f6e20
3008 737461666620
3009 202c206120
3010 202c2062757420
3011 6174202c20
3012 617373697374
3013 6173706563
3014 657373696f6e20
3015 73696f6e7320
3016 6469616e20
3017 656e74616c20
3018 646562757420
3019 636f6d706f73
3020 73686f727420
3021 6174652074686520
3022 e2809920
3023 6f7574206f6620
3024 776f726b696e6720
3025 6974696573202c20
3026 637269746963616c20
3027 73797374656d20
3028 22202c202220
3029 7768656e2074686520
3030 456e676c
3031 6772656174657220
3032 6472657720
3033 706172746963756c617220
3034 50617276617469
3035 73697475
3036 5468616920
3037 67656e6572616c6c7920
3038 706572736f6e616c20
3039 436861726c657320
3040 61726f756e642074686520
3041 706572666f726d616e63
3042 73747564696f20
3043 63757272656e
3044 41636164656d7920
3045 677265617465737420
3046 70726f66657373696f6e616c20
3047 20277320
3048 373020
3049 426173
3050 44c3ad617a
3051 4561737420
3052 476f7665726e6d656e7420
3053 48696768
3054 4b6172
3055 4d56
3056 4f20
3057 52616d
3058 536368
3059 546f77657220
3060 56656572
3061 6361737420
3062 656570
3063 6672656520
3064 68656172
3065 6c64
3066 6f6720
3067 74656d706c
3068 7669726f6e
3069 796c
3070 65727420
3071 616e616c
3072 656420776974682074686520
3073 616c6c69
3074 696e672068697320
3075 73746572
3076 73746c7920
3077 68697420
3078 726f7065
3079 69736d
3080 222074686520
3081 61637175
3082 656d6f6e
3083 6167616e64
3084 70726f6d696e
3085 646566696e
3086 6561727468
3087 0a2054686520
3088 6f747420
3089 72616e676520
3090 3120402c4020
3091 5374616e736669656c6420
3092 7477656e747920
3093 617761726420
3094 636f6d6d656e74
3095 6d65616e
3096 70726520402d4020
3097 726567617264
3098 6172696120
3099 416c6c69
3100 696e636c75646520
3101 676f616c
3102 75706f6e20
3103 6869676865737420
3104 7375727669
3105 7374617274656420
3106 6172636861656f6c6f677920
3107 677265617420
3108 686f6c6964617920
3109 636f6d706f756e64
3110 73656c6620402d4020
3111 6365727461696e20
3112 656e676167
3113 2e2049742077617320
3114 626567616e20746f20
3115 666561747572657320
3116 416d657269636120
3117 46657920277320
3118 6e6f72746820
3119 4d757365756d20
3120 636f6c6c61626f72
3121 43686963
3122 6d6f6465726e20
3123 6f7264657220746f20
3124 4575726f7065
3125 636f6e7369646572656420
3126 6966696320
3127 736f75746865726e20
3128 7374796c6520
3129 41535020402d4020
3130 5068696c6164
3131 464954
3132 66696775726520
3133 70686f746f6772617068
3134 72656c6174696f6e7368697020
3135 534e4c20
3136 73756273657175656e746c7920
3137 446176696420
3138 446576696e20546f776e73656e6420
3139 5068696c6164656c706869
3140 3130
3141 427572
3142 4420
3143 496d
3144 4c6f6e6720
3145 526567
3146 536d69
3147 56616c
3148 5965617220
3149 656520
3150 65616e20
3151 666620
3152 686f73
3153 6c6120
3154 6e696e6520
3155 706963
3156 706561
3157 737175
3158 736f6c6420
3159 746578
3160 7665
3161 766172
3162 6520746f2074686520
3163 696e7374697475
3164 616e6720
3165 616e746c7920
3166 792074686520
3167 2e2047
3168 2e20496e
3169 7265647563
3170 6f6e65202c20
3171 616e64202c20
3172 696e6720696e2074686520
3173 696e6720746f2074686520
3174 617475726520
3175 6963726f
3176 616d6120
3177 616d6f756e
3178 656d6f
3179 7769746820616e20
3180 756c70
3181 6f70656e20
3182 6f70706f73
3183 73686f6f74
3184 657273206f6620
3185 696d70
3186 6f72646572
3187 626c6f636b
3188 74616b696e6720
3189 73637269
3190 617474656e64
3191 7374726f6e6720
3192 736f6e202c20
3193 636f6d6d6973
3194 556e646572
3195 6f626a6563
3196 6d656173
3197 706c617965727320
3198 7072696e
3199 61696e656420
3200 6d6f6e746820
3201 737570706f7274656420
3202 6566666f72
3203 736f6c6469
3204 7265636f7264656420
3205 74697669747920
3206 456779707469616e7320
3207 646576656c6f706d656e7420
3208 7472656174
3209 67726f7570
3210 6f75747369646520
3211 4a756c69
3212 6f786964
3213 636f6e737472756374696f6e20
3214 6c696d6974656420
3215 6d656e74616c20
3216 4175737472616c696120
3217 666f757220402d4020
3218 4672616e63
3219 6f7267616e697a
3220 6e6563657373
3221 736f6d6574696d657320
3222 6e617475726520
3223 63697263
3224 4173736f63696174696f6e20
3225 416c6c6f73617572757320
3226 4469726563746f7220
3227 73696c76657220
3228 52414146
3229 424320
3230 4b696e6720
3231 4d6578
3232 4e617a
3233 5765737465726e20
3234 5a72
3235 61696420
3236 626f6c
3237 6379
3238 636f76657220
3239 647261667420
3240 666c6967687420
3241 686f7572
3242 696f6e616c20
3243 6f6b
3244 7061737420
3245 736f756e6420
3246 746120
3247 616e65
3248 65642068657220
3249 2e204e
3250 7265616c
3251 6f6620746865697220
3252 656e746820
3253 696e6720697420
3254 7374656d
3255 7374726561
3256 202c2077686f20
3257 22206120
3258 757265202c20
3259 776964
3260 746861742077617320
3261 6164646974696f6e616c20
3262 68617070
3263 6c697374
3264 6279206120
3265 636f6e63
3266 6465616c20
3267 3020e2809320
3268 3020402e4020
3269 7365706172
3270 696e6773202c20
3271 5374617220
3272 537461746520
3273 656420696e206120
3274 3320402e4020
3275 736369
3276 7363756c70
3277 61747461636b
3278 32303133202c20
3279 2e20546f776e73656e6420
3280 6177617264
3281 666f726d656420
3282 7365637572
3283 6d696e6f7220
3284 61756c20
3285 696e636c7564696e672074686520
3286 6d6f6e7468
3287 72656c656173656420
3288 676f6473207765726520
3289 576865656c657220277320
3290 736b7920
3291 6869676877617920
3292 4765726d616e7920
3293 77726974657220
3294 7768696c652074686520
3295 436f6d6d616e64657220
3296 636572656d6f6e
3297 626563616d652074686520
3298 6f6666696365727320
3299 436f6e666572656e636520
3300 77696e6e696e6720
3301 746c656420
3302 412e20687967726f6d6574726963
3303 63757420
3304 72657665616c
3305 7265766f6c75
3306 6c617267657220
3307 4d696e7420
3308 7363686f6f6c20
3309 6576656e7475616c6c7920
3310 737461746564207468617420
3311 70696c6f7420
3312 64697374696e63
3313 6f746865727320
3314 4172636861656f6c6f676963616c20
3315 4c6f6f736520
3316 43616e6164
3317 6578616d706c
3318 4974616c69616e20
3319 7369676e69666963616e7420
3320 4177617264
3321 2e2e2e20
3322 6368616d62657220
3323 63616d7061
3324 496e737469747574
3325 616368696576
3326 48756e67617269616e20
3327 4166726963
3328 5363686f6f6c20
3329 436869636167
3330 4575726f7065616e20
3331 2e53
3332 436f
3333 446566
3334 456c
3335 47616d6520
3336 4865
3337 5069
3338 50616c
3339 50656e
3340 53656e
3341 5472
3342 546f776e20
3343 545620
3344 5769746820
3345 596f7520
3346 62616c6c
3347 627573696e
3348 63656c
3349 646f6d
3350 64616e636520
3351 65756d
3352 676f6f6420
3353 686f6c6420
3354 686f757220
3355 686f75736520
3356 6d7572
3357 6d6f74
3358 706564
3359 726420
3360 746f77657220
3361 776520
3362 776f6c6620
3363 a320
3364 e381
3365 732066726f6d20
3366 7320746f2074686520
3367 696e656d
3368 616e79
3369 7265706f727420
3370 72657669657720
3371 746f2068697320
3372 6573207769746820
3373 656c6c6967
3374 697473656c6620
3375 61737320
3376 61737369676e
3377 616374696e6720
3378 6973206f6620
3379 736976
3380 646974696f6e
3381 666f72204265737420
3382 6576656e747320
3383 756c6c20
3384 636f6e6e6563
3385 68697320666972737420
3386 6f756e64696e6720
3387 65787072657373
3388 6578636570
3389 66696768
3390 656e64206f6620
3391 66697273742074696d6520
3392 313834
3393 313835
3394 67756974
3395 70726576
3396 76657273
3397 66696e616c6c7920
3398 696e74657265737420
3399 2e20222054686520
3400 73796d
3401 73797374656d
3402 746f72706564
3403 6d6f766520
3404 6d6f73746c7920
3405 6d6574726573202820
3406 456779707420
3407 63756c7475726520
3408 626563616d65206120
3409 66756e6775
3410 73636f72656420
3411 6368617261637465727320
3412 676f6473202720
3413 2e205768656e20
3414 7061727469636970
3415 2f206820
3416 636f6e74696e75656420746f20
3417 6c696d6974
3418 70726f746563
3419 41757374726f20402d4020
3420 666f7572746820
3421 6465746572
3422 43414120
3423 72656c6967696f6e20
3424 7265616368656420
3425 6c61756e
3426 636f6d6d756e69747920
3427 c582617720
3428 6c6576656c20
3429 5365636f6e6420
3430 726561647920
3431 73756d6d
3432 507265736964656e7420
3433 636f7069657320
3434 736872696e6520
3435 6b6d202f206820
3436 426174746c6520
3437 626567696e6e696e6720
3438 6e6176616c20
3439 4d656477617920
3440 6c616e677561676520
3441 6172636869746563
3442 41535020402d402034
3443 5a72c3ad
3444 22202c20616e6420
3445 447572696e672074686520
3446 4c617469
3447 4d616c
3448 4d6574
3449 4e6577
3450 50616b
3451 576565
3452 616b6520
3453 626174746572
3454 64696e
3455 64676520
3456 6672616e
3457 6961202c20
3458 69737472
3459 6b6c
3460 6b7261
3461 6c6963
3462 6c6f6f
3463 6c6f6e67
3464 6d6920
3465 6d6963726f
3466 72616e20
3467 73756e
3468 736f756e64
3469 746f727920
3470 746f6c6420
3471 757420
3472 75737472
3473 76616e
3474 2c207769746820
3475 617274
3476 616c6d6f737420
3477 616c7761797320
3478 7469746c6520
3479 72657475726e20
3480 6f6e73202c20
3481 696e207468697320
3482 6173202c20
3483 73746f6e657320
3484 6174656420746f20
3485 65636f6e6f6d
3486 666f72202220
3487 61646170
3488 6c697374656420
3489 636f6e66
3490 636f6e736563
3491 64656665
3492 65786563
3493 6578697420
3494 636f6d6d616e64657220
3495 73202e2053
3496 73202e202220
3497 6577617920
3498 696320616e6420
3499 746572726974
3500 6475636520
3501 69736820402d4020
3502 747320746f20
3503 616c6c2074686520
3504 74726163
3505 7320616e642074686520
3506 61747461636b20
3507 617474656e74696f6e20
3508 74776f20402d4020
3509 313839
3510 70686173
3511 70687973
3512 636f6e7472696275
3513 416e7469
3514 6f66666572
3515 6d6f6e657920
3516 6d757365756d20
3517 74726176
3518 6f6e676163
3519 656e74696f6e
3520 686967686c7920
3521 6d697373696f6e20
3522 636176657320
3523 64697265637420
3524 7669736974
3525 72656d61696e656420
3526 736f6c6f20
3527 6665617475726520
3528 436172657920
3529 726570726573656e7420
3530 7468656d73656c
3531 41646d6972
3532 4e6f727468204361726f6c
3533 466c6f77657220
3534 737475647920
3535 6e65776c7920
3536 6e65777370
3537 6469766964656420
3538 7269736f6e20
3539 6c79726963
3540 57696c6c69
3541 72657461727920
3542 6465636964656420746f20
3543 726164696f20
3544 43726f617469
3545 617661696c61626c6520
3546 636f6d6d697373696f6e
3547 41757374726f20402d402048756e67617269616e20
3548 5a72c3ad6e796920
3549 50616b697374
3550 2d20
3551 323920
3552 3420402d4020
3553 426f62
3554 43616c
3555 456d
3556 456c65
3557 467265
3558 466c65657420
3559 486f6c
3560 4a6572
3561 4a6170
3562 4b7261
3563 4d6f
3564 4d696c
3565 4d6567
3566 4d5320
3567 526576
3568 536f75
3569 54776f20
3570 5a6170
3571 666f756e64
3572 666f6f7462616c6c20
3573 67696e
3574 696f20
3575 69616c7320
3576 6b657320
3577 6c69746572
3578 6d616c6520
3579 6e656172
3580 6e6f6e20402d4020
3581 6f7920
3582 706f737420
3583 726173
3584 7265202c20
3585 736179
3586 74616c
3587 776f6e2074686520
3588 77616c6c
3589 6520696e2074686520
3590 73202720
3591 7468757320
3592 696e64
3593 616e74696d6f6e
3594 65642066726f6d2074686520
3595 6f72676520
3596 616c746572
3597 72657420
3598 7265666c
3599 6f662069747320
3600 656e7669726f6e
3601 6368657320
3602 6368616e20
3603 6368616d70696f6e
3604 6973746963
3605 6573636170
3606 656d626c6520
3607 74686174207468657920
3608 616464
3609 68616d20
3610 75737a20
3611 756c74696d
3612 636f6e636c7564
3613 202e20497420
3614 7375706572
3615 6465706c
3616 6f7220746f20
3617 6578706572
3618 77686f736520
3619 727570
3620 71756520
3621 696e6775
3622 2e204163636f7264696e6720746f20
3623 3220402e4020
3624 6865722073697374
3625 32303037202c20
3626 69676e
3627 6573202c2074686520
3628 496e746572
3629 2e2048657220
3630 3230313320
3631 70726573656e74
3632 6f6c6f677920
3633 3a200a20
3634 2e20496e206164646974696f6e20
3635 417273656e
3636 4a6f7264616e2077617320
3637 6d6567
3638 706c6179696e6720
3639 73656c6563
3640 70726163
3641 6361727269656420
3642 6465636c6172
3643 416d756e20
3644 7475616c6c7920
3645 6163636f7264696e6720746f20
3646 74696f6e73206f6620
3647 61737465726e20
3648 636f6d70616e7920
3649 6b6e6f776e20617320
3650 66756e63
3651 646973637573
3652 646f6c6c617220
3653 736572696573206f6620
3654 2220616e64202220
3655 7075726368
3656 68656c7020
3657 696e63726561736520
3658 6c6f616e20
3659 477265617420
3660 70726576696f75736c7920
3661 6f7267616e6973
3662 64657461696c
3663 41667465722074686520
3664 63697263756c
3665 4172636861656f6c6f677920
3666 4e656f6c697468696320
3667 6d797468
3668 7761732072656c656173656420696e20
3669 627265616b
3670 c3a920
3671 556e697665727369747920
3672 636f6e6365726e
3673 52657075626c696320
3674 70726f6261626c7920
3675 6665646572616c20
3676 46696c6d20
3677 6f662048656176
3678 74682063656e7475727920
3679 66726167696c
3680 416c6c20402d40205374617220
3681 73796e61676f67756520
3682 636f6e74726f6c6c656420
3683 5a616772656220
3684 4368696361676f20
3685 4c6174696e20
3686 6672616e636869
3687 636f6e736563757469766520
3688 466c6f7765722046616972
3689 2b20
3690 323820
3691 343520
3692 4265
3693 466f6f7462616c6c20
3694 4f706572
3695 5061756c20
3696 5261
3697 6169
3698 6178
3699 63616c
3700 6461756768
3701 657468
3702 66617220
3703 676f20
3704 67657220
3705 69616e
3706 6a75
3707 6c6f74
3708 6c6177
3709 6c61636b20
3710 6d657420
3711 6e657920
3712 6e65737320
3713 726172
3714 736f
3715 746f6d
3716 7a686572
3717 7a6f6720
3718 6520696e20
3719 696e65202c20
3720 2c20696e20
3721 2c20616c74686f75676820
3722 616e6368
3723 2e20596f726b20
3724 7265706f72
3725 656e69
3726 616e642069747320
3727 65732066726f6d20
3728 68696c6520
3729 656c7320
3730 656c65737320
3731 666f7265
3732 61637469766520
3733 77617320746f20
3734 657368
3735 656d616e20
3736 706c61696e20
3737 666f7220746865697220
3738 73202c20776869636820
3739 616767
3740 6167696e6720
3741 65766572616c20
3742 656e7472616e
3743 70726f706572
3744 73757070
3745 74656420746f2074686520
3746 696d61676520
3747 756d62
3748 726573656172636820
3749 65616d20
3750 736565
3751 61746564207769746820
3752 6174656420627920
3753 617465642062792074686520
3754 64756520746f2074686520
3755 776869636820697320
3756 7473206f662074686520
3757 3120402c402030303020
3758 776f726420
3759 3520402e4020
3760 3230303820
3761 72697475
3762 737065636966696320
3763 707265736964656e7420
3764 41726d
3765 73656c656374656420
3766 73656c6c696e6720
3767 656e6365206f6620
3768 2e20536f6d6520
3769 636172626f6e
3770 656c6c6f7720
3771 6f6e677369646520
3772 70726f647563656420
3773 77726974696e6720
3774 736572766963
3775 6661636520
3776 77686572652074686520
3777 747920402d4020
3778 726963616e6520
3779 696e20313935
3780 626f74682074686520
3781 6469726563746c7920
3782 646f657320
3783 636f6e74696e756520
3784 2e20497420697320
3785 7472616e73706f727420
3786 6d656d6f72
3787 6f6666696369616c20
3788 67616d65202c20
3789 2e205769746820
3790 2e205768696c6520
3791 7661726965747920
3792 646576656c6f70656420
3793 656c65637472
3794 65786361766174696f6e7320
3795 6c656164696e6720
3796 6d616a6f72
3797 2e204f6e2074686520
3798 6f70656e696e6720
3799 536f757468206f662048656176
3800 43415420
3801 66726f6e7420
3802 667269656e64
3803 5765737420456e6420
3804 667275697420
3805 78696d6174656c7920
3806 74656d706c6520
3807 4275696c
3808 526f616420
3809 6163726f73732074686520
3810 656475636174696f6e20
3811 646f75626c6520
3812 4f66666963
3813 526976657220
3814 456e676c69736820
3815 616e616c7973
3816 6167616e646120
3817 5068696c6164656c7068696120
3818 7363726970
3819 746f727065646f20
3820 41646d6972616c20
3821 6672616e636869736520
3822 7a6865727a6f6720
3823 5765737420456e64204769726c
3824 204c
3825 32202e20
3826 3320402d4020
3827 36202e20
3828 383820
3829 393020
3830 436f7572
3831 446f72
3832 446976
3833 476172
3834 472e20
3835 476561
3836 47616d62
3837 4a616920
3838 566572
3839 5741535020402d402034
3840 626120
3841 626f74
3842 6272616e
3843 626f6d62
3844 636f73
3845 646f6d696e
3846 676f7665726e
3847 68616e7420
3848 69616e7320
3849 6c6973
3850 6d656c
3851 6d6564
3852 706f7020
3853 706170657220
3854 746f6e7320
3855 746f757220
3856 7765737465726e20
3857 79776f6f6420
3858 7a202c20
3859 c3bc
3860 73206f6e20
3861 656420746865697220
3862 6172202c20
3863 616c6f67
3864 74696e20
3865 72656d6f76
3866 72656d61726b
3867 6f6620746865736520
3868 696e202c20
3869 696e6720666f7220
3870 6f756c
3871 73746f7070
3872 6573203b20
3873 6f6c6520
3874 696c697469657320
3875 6f6d617320
3876 657373206f6620
3877 7769646573
3878 646964
3879 7573656420696e20
3880 65746368
3881 657665727920
3882 70726f6d6973
3883 282043
3884 6f7220746f2074686520
3885 76696120
3886 6561746820
3887 6d6178696d
3888 53746174696f6e20
3889 53747265657420
3890 6d616e656e7420
3891 626c61636b20
3892 6f6c6c79776f6f6420
3893 3230303920
3894 4368726973
3895 3420e2809320
3896 61747472696275
3897 3230313120
3898 32303134202c20
3899 6275742074686520
3900 646572206f662074686520
3901 6572202c2074686520
3902 77686f207765726520
3903 77686f2068616420
3904 63726564
3905 63726561746f7220
3906 79706520
3907 63726974696320
3908 697374657220
3909 6368617267
3910 696e7465726e
3911 696e746572707265
3912 696e7465726e6174696f6e616c20
3913 6261736564206f6e20
3914 616c62756d20277320
3915 656c6c7320
3916 2e2048652077617320
3917 656e7469726520
3918 73796c
3919 70726f647563657220
3920 68696768657220
3921 617a696e6520
3922 63656e7472
3923 696e74656e64
3924 73686970202c20
3925 2e2046657920
3926 737570706f72
3927 636170747572
3928 617070656172616e636520
3929 7265636f7264696e6720
3930 736f6e67202220
3931 706c617920402d4020
3932 6261636b20746f20
3933 666f7263657320
3934 64656d6f6e
3935 6964656120
3936 626174746c6520
3937 617070726f61636820
3938 636c7562
3939 636c6f73656420
3940 70726f74657374
3941 6166746572
3942 6d617920626520
3943 656e6e73796c
3944 696e666c75656e636520
3945 7479706520
3946 54696d62616c
3947 706f6c69746963
3948 636f696e7320
3949 6578706c61696e
3950 45786574657220
3951 556e6976657273697479206f6620
3952 61746976656c7920
3953 6576657279
3954 436f6c6472756d205374
3955 666f6f7420
3956 45727a6865727a6f6720
3957 53757276657920
3958 736962696c69747920
3959 646f63756d
3960 746563686e
3961 796c69646520
3962 4d565020
3963 70726f6d696e656e7420
3964 5241414620
3965 4d65786963
3966 63616d706169676e20
3967 496e73746974757465206f6620
3968 6f6e676163726520
3969 456c657068
3970 47656173747275
3971 43687269737469
3972 3073202c20
3973 4167
3974 417669
3975 4269
3976 466572
3977 4b6e
3978 4d6f737420
3979 4d616e7920
3980 506c6179
3981 5268
3982 546f72
3983 54726f
3984 5472656173
3985 636d202820
3986 646f776e
3987 6974696f6e20
3988 6a7564
3989 6c6f77657220
3990 6c69737420
3991 6d6d20
3992 6e6174696f6e20
3993 6f7320
3994 6f706c
3995 6f74686572
3996 6f5420
3997 736f7572
3998 757070657220
3999 77616c6c20
4000 776f6d616e20
4001 c2a320
4002 c3a1
4003 6520277320
4004 657276
4005 65642061742074686520
4006 616c747920
4007 2e204f6e
4008 746920
4009 74696573202c20
4010 72657374
4011 726566657272656420746f20
4012 6f662068657220
4013 612042
4014 61206e657720
4015 616e64206f6620
4016 6f6e20446563656d62657220
4017 61732068697320
4018 73746f6d
4019 6573206f6e20
4020 69746368
4021 22202e
4022 6573746976
4023 6573706563
4024 697320616e20
4025 646973747269
4026 74686174207765726520
4027 616465
4028 61646f70
4029 686162
4030 616765202c20
4031 636f6e766572
4032 6465616c
4033 64656275
4034 6465617468
4035 746564206120
4036 74656420696e2074686520
4037 74686561737420
4038 6578686962
4039 73202e205468697320
4040 32303020
4041 737065
4042 7465726d20
4043 77686963682074686520
4044 3b20616e6420
4045 5374616e
4046 53747261
4047 616c6c79202c20
4048 616c6c202c20
4049 6865616c
4050 74726164
4051 3520e2809320
4052 3230313220
4053 7574636820
4054 68617665206120
4055 313838
4056 67757374
4057 707265616420
4058 7072656d69
4059 6372657720
4060 706820
4061 77656170
4062 416c6c
4063 492027
4064 616e6e75616c20
4065 676f616c7320
4066 66696e616e63
4067 2e205368652077617320
4068 79202c2074686520
4069 696e746572657374
4070 6261736520
4071 656e637920
4072 6465636973696f6e20
4073 7072696d6172
4074 746f72202c20
4075 6163636f756e
4076 456e746572
4077 617374657220
4078 6772657720
4079 2e20466f7220
4080 6669636174696f6e20
4081 6d61727269
4082 72656d61696e7320
4083 6f6666696369616c6c7920
4084 636f756c64206e6f7420
4085 2e20427920
4086 666561747572696e6720
4087 706572696f64
4088 7468657265207765726520
4089 63616c6c65642074686520
4090 66696c6d7320
4091 62726f6164
4092 6465736372696265642074686520
4093 66616d696c
4094 6e656564
4095 4d617820
4096 64696374
4097 617070726f616368
4098 617070726f78696d6174656c7920
4099 6c65676973
4100 6176696174696f6e20
4101 6472617720
4102 73796e74686573
4103 736f636965747920
4104 656e6e616e7420
4105 65737461626c697368656420
4106 616c6f6e672074686520
4107 696e697469616c20
4108 466f72636520
4109 6e61747572616c20
4110 76616c75
4111 626f6f6b7320
4112 726573706f6e736520
4113 43616e61
4114 6361746567
4115 5553202420
4116 736574746c
4117 616476616e63
4118 73686f72746c7920
4119 77696c6c20626520
4120 73686f756c6420626520
4121 657374696d6174656420
4122 73656d69
4123 7365636f6e6461727920
4124 6e617272
4125 566172676173204c6c6f736120
4126 526f6265727420
4127 627573696e65737320
4128 7468656d73656c76657320
4129 417273656e616c20
4130 66726167696c697320
4131 536f757468206f662048656176656e20
4132 4176696174696f6e20
4133 657370656369616c6c7920
4134 6469737472696275
4135 3030
4136 3133
4137 447265
4138 4564
4139 4665
4140 464120
4141 476c
4142 48697320
4143 4d6163
4144 506c
4145 5072
4146 50656e6e73796c
4147 5220
4148 5370
4149 53616e
4150 536f6e
4151 536861
4152 5368652077617320
4153 53696e6768
4154 5472616e
4155 546865
4156 544f5420
4157 54656e6e616e7420
4158 5553
4159 566963
4160 62616e
4161 637275
4162 63616e63
4163 63616c69
4164 646172
4165 647269
4166 646f6e6520
4167 6575
4168 667920
4169 66616c
4170 666f6c
4171 66616c6c20
4172 68756e
4173 69706c
4174 6b68
4175 6b6572
4176 6b657920
4177 6c6563
4178 6d6164
4179 6d696e6520
4180 6d696420
4181 6e6574
4182 706174746572
4183 7220
4184 726963616c20
4185 726f75746520
4186 746174696f6e20
4187 746f776e20
4188 7761
4189 7961726420
4190 c2b5
4191 e0b9
4192 e382
4193 732077617320
4194 657272
4195 65642077697468206120
4196 61726775
4197 616c6420
4198 616c726561647920
4199 616c6f6e677369646520
4200 72656c69
4201 726573206f6620
4202 72657374726963
4203 656e6f75676820
4204 616e642044
4205 6f6e202c20
4206 6f6e204d617920
4207 696e672068696d20
4208 696e67207468656d20
4209 73746174696f6e
4210 746f20616e20
4211 746f206d616b6520
4212 6174656e20
4213 6174696e672074686520
4214 726f6f6d20
4215 6368656d
4216 63686170
4217 656c656d656e74
4218 697363
4219 696c6c6520
4220 6173696f6e20
4221 77617320616e20
4222 776173206170706f696e74656420
4223 6f6620746865205965617220
4224 656d657267
4225 656d70686173
4226 666f7220616e20
4227 757375616c6c7920
4228 656e74202c20
4229 726170
4230 756c7420
4231 202e202220
4232 70726f686962
4233 6c656176
4234 2820313939
4235 686973206f776e20
4236 73756e20
4237 6465706172
4238 6578706f73
4239 6578747265
4240 7370656e7420
4241 7368656c6c20
4242 696d6d656469
4243 756d202c20
4244 6f7264696e
4245 717569636b
4246 776869636820686520
4247 61726520616c736f20
4248 706f7261727920
4249 776f72737420
4250 776f726b7320
4251 746178
4252 73637265
4253 32303130202c20
4254 3138202c20
4255 6f766572616c6c20
4256 7965617273202c20
4257 636f6d6d6974
4258 6f6c6f676963616c20
4259 556e64657220
4260 3720e2809320
4261 2e20496e20323030
4262 706c61796f666620
4263 416c74686f75676820
4264 3820402e4020
4265 66696e697368
4266 63617265
4267 6d757365756d
4268 2e20486520616c736f20
4269 706f6c79
4270 737572726f756e64
4271 7365727669636520
4272 426c6f6f6420
4273 696e74656c6c6967
4274 62656c6f7720
4275 636f6d70616e
4276 6365727469
4277 766973696f6e20
4278 636f6d706c6578
4279 646f696e6720
4280 74696f6e61727920
4281 72656d61696e696e6720
4282 66756e64696e6720
4283 72656c6174656420
4284 617070656172616e63
4285 436f6e6665646572
4286 6e6f727468
4287 7265636569766564206120
4288 64657363726962656420
4289 697373756520
4290 6f636b657920
4291 546861696c
4292 202e200a20496e20
4293 68616c6620402d4020
4294 4b696e67646f6d
4295 636c61696d20
4296 47726f75
4297 53656372657461727920
4298 68656176696c7920
4299 696e64757374727920
4300 6672656577617920
4301 6c617474657220
4302 666c6f6f64
4303 5768696c6520
4304 41776172647320
4305 6163726f737320
4306 737566666572
4307 6769766520
4308 6170706c6963
4309 4575726f706520
4310 617273656e616c20
4311 476f617420
4312 666966746820
4313 726573706563746976656c7920
4314 6c696b656c7920
4315 44617277696e20
4316 736561736f6e7320
4317 726570616972
4318 6772616475
4319 687572726963616e6520
4320 7361746973
4321 416c6c69656420
4322 6e656365737361727920
4323 6379636c
4324 412e20687967726f6d6574726963757320
4325 6c61756e6368
4326 57696c6c69616d20
4327 6d6567616c697468
4328 70726163746963
4329 466c6f776572204661697269657320
4330 4275696c64696e6720
4331 47616d62696120
4332 7769646573707265616420
4333 64656d6f6e737472
4334 54696d62616c616e6420
4335 717569636b6c7920
4336 323720
4337 37202e20
4338 3f20
4339 41676520
4340 426f77
4341 43616d
4342 436162
4343 4576
4344 4561737465726e20
4345 48656e
4346 48616c6c20
4347 48697374
4348 4d756d62
4349 4e6967687420
4350 5249
4351 547572
4352 617564
4353 65616e
4354 66616e
4355 6672657175
4356 686f737420
4357 6861726420
4358 6861726d
4359 6a756e
4360 6b6570
4361 6c656420
4362 6c6f77
4363 6c656e67
4364 6e6567
4365 6f6f64
4366 6f696420
4367 73657320
4368 73656e20
4369 7365206f6620
4370 73656172636820
4371 74617267
4372 7563
4373 7669636520
4374 776561
4375 776179
4376 79657420
4377 e383
4378 732066726f6d2074686520
4379 6e202c20
4380 7468652054
4381 746865206d6f737420
4382 696e646570656e64
4383 2c20617320
4384 2c206f7220
4385 6564206f76657220
4386 792077617320
4387 6f72656420
4388 616c6973
4389 616c6c6567
4390 2e2049
4391 2e20576865656c657220
4392 7265616420
4393 7265766572
4394 6f66202220
4395 612062
4396 656e736520
4397 616e64204c
4398 616e642053
4399 696e20746865697220
4400 696e206f7264657220746f20
4401 746f2068657220
4402 746f206265636f6d6520
4403 6573202e
4404 617465
4405 6174656e
4406 68696c6c20
4407 6368657374
4408 656c696d
4409 616e202220
4410 757267
4411 616374
4412 61637920
4413 6163636f6d706c
4414 616374697669747920
4415 776173202220
4416 65737320616e6420
4417 6f776c65
4418 72696768
4419 6469616d
4420 706c6174
4421 706c656173
4422 2773202220
4423 686176
4424 7573657320
4425 657472
4426 72617468657220
4427 636f6e6e
4428 636f6e636570
4429 636f6e63656e7472
4430 70726f6475636520
4431 6c656172
4432 6465656d
4433 6465616420
4434 6465646963
4435 657874
4436 6f636b202c20
4437 66726f6d2068697320
4438 737061636520
4439 776869746520
4440 726563616c6c
4441 756d6d
4442 72657374206f662074686520
4443 6f646520
4444 6f64617920
4445 7175616c69
4446 53746576
4447 666978
4448 2e2041742074686520
4449 6f7574206f662074686520
4450 6976696c
4451 20402d4020696e636820
4452 3230303320
4453 43687572
4454 696767
4455 696c6c75737472
4456 496e6475
4457 32303130
4458 2e2054776f20
4459 746869732074696d6520
4460 666f726d7320
4461 67756964
4462 6772616d
4463 3a2074686520
4464 41727468
4465 416e67
4466 6166746572206120
4467 706c61796f6666
4468 73656c6c20
4469 746865792061726520
4470 66696e6420
4471 6174696f6e73206f6620
4472 626173656420
4473 6d6f6e6974
4474 697a6174696f6e20
4475 747261646974696f6e20
4476 747261646974696f6e616c20
4477 776f756c64206e6f7420
4478 6e756d626572
4479 706c6163656420
4480 746f6d20
4481 66696c6d20277320
4482 736166
4483 61726d7920
4484 61636365737320
4485 7468616e2074686520
4486 62657474657220
4487 696e20313936
4488 6275696c6420
4489 6e756d626572206f6e6520
4490 696e766173696f6e20
4491 636f6d706574
4492 6b6e6f776e2061732074686520
4493 546f776e73656e6420277320
4494 646f6f7220
4495 737570706c
4496 74696f6e73202c20
4497 4e6f72746865726e20
4498 706f73697469766520
4499 6e6f726d
4500 7468657265
4501 412e2066726167696c697320
4502 7468656d6520
4503 69676874
4504 4164616d20
4505 646179202c20
4506 647572696e672068697320
4507 7374616e6461726420
4508 7065722063656e7420
4509 6177617920746f20
4510 636f6e737472756374656420
4511 6c6f766520
4512 73747564656e747320
4513 61727469737420
4514 72657475726e656420746f2074686520
4515 636f6c6c65
4516 726570726573656e74617469766520
4517 2e20416e6f7468657220
4518 7479706963616c6c7920
4519 636f6d706c65746520
4520 2e2041667465722074686520
4521 64657369676e6174656420
4522 73686f777320
4523 756e74696c2074686520
4524 636f6e736973746564206f6620
4525 6d697373696e6720
4526 696e6372656173696e676c7920
4527 6c6576656c
4528 6c61626f72
4529 6e75636c65617220
4530 70726f7669646520
4531 47656f72676520
4532 4974616c
4533 696e646976696475616c7320
4534 7765656b7320
4535 6d6574686f64
4536 6d6964646c6520
4537 6661696c656420746f20
4538 696e6a75727920
4539 6d696e7574657320
4540 73706563696d656e20
4541 61756469656e636520
4542 657870657269656e63
4543 736d616c6c657220
4544 c584736b69202c20
4545 636f6d7065746974696f6e20
4546 6669677572657320
4547 4465706172746d656e74206f6620
4548 50656f706c6520
4549 4a6f686e736f6e20
4550 736974756174696f6e20
4551 4c6f6e6720426172
4552 736f6c646965727320
4553 4e617a6920
4554 64697374696e637420
4555 736976656c7920
4556 73796d626f6c
4557 5765656b
4558 7265666c6563
4559 656e7472616e636520
4560 46657264696e
4561 456e7465727461696e
4562 546861696c616e6420
4563 31737420
4564 3430
4565 416f5420
4566 436f756e
4567 436f6c6c
4568 43726f79
4569 44656d
4570 466972
4571 466f6c6c6f77
4572 476f6c
4573 486f6d6520
4574 48696e6475
4575 49726f6e20
4576 4c6f6e676163726520
4577 4d6973
4578 4f73
4579 507261
4580 526f6d
4581 526176
4582 552e53
4583 57697a
4584 5768656e20
4585 5965
4586 61696c7920
4587 6262
4588 626972
4589 63657320
4590 636976696c20
4591 63696e656d
4592 646f6e
4593 646179
4594 657020
4595 65757320
4596 66656c6c20
4597 666c696768
4598 686f7573
4599 696572
4600 696469
4601 696577
4602 6b656570
4603 6c657220
4604 6c6f76
4605 6d6f75746820
4606 6d6d202920
4607 6e6520
4608 6e617469766520
4609 70756e
4610 7069636b20
4611 70757368
4612 72616d
4613 7261202c20
4614 7371756164726f6e20
4615 74756e
4616 7473202e20
4617 75657320
4618 766573
4619 796c20
4620 74687920
4621 64206f6620
4622 65727368697020
4623 2c2077686963682077617320
4624 616e6120
4625 616e747320
4626 656420666f722074686520
4627 61727269
4628 617272616e67
4629 746974
4630 72657369676e
4631 61207265
4632 656e656d
4633 656e676520
4634 696e20402d4020
4635 696e2069747320
4636 696e672068657220
4637 696e6720746861742074686520
4638 746f2066
4639 726f7a
4640 63687572
4641 6368616c6c
4642 617420686f6d6520
4643 616c206f6620
4644 222077617320
4645 2220627920
4646 757265206f6620
4647 75726920
4648 61746963
4649 6f77736b69202c20
4650 6f66207468652053
4651 656d62
4652 706c616e7320
4653 666f722068657220
4654 776974682068657220
4655 27732047
4656 6c696272
4657 636f6e7374697475
4658 70726f67
4659 6f70696e
4660 64657374727563
4661 616273
4662 657874656e
4663 74696f6e20746f20
4664 6f6372
4665 77686f6c6520
4666 727574
4667 636c6f7468
4668 7265637265
4669 696d706c
4670 73656120
4671 6f746520
4672 70657263
4673 706572666f726d20
4674 7065726d6974
4675 61746520616e6420
4676 6861642074686520
4677 7473206120
4678 706f72747261
4679 776f727368697020
4680 3520616e6420
4681 656e64657220
4682 666f72207468652066697273742074696d6520
4683 32303133
4684 3620e2809320
4685 7072657373696f6e20
4686 6d656e74202c20
4687 6d656e74206f662074686520
4688 402c402036
4689 74696e6720746f20
4690 6d65616e7420
4691 737472756767
4692 7072696e63
4693 726567696f6e616c20
4694 696e74657276696577
4695 6d6f7374206f662074686520
4696 6564202c202220
4697 736b61202c20
4698 747261696e20
4699 74202c2074686520
4700 75702074686520
4701 6e756d6265727320
4702 7361696c
4703 777269746520
4704 6d61696e7461696e
4705 74656520
4706 636869656620
4707 6d6574616c6c
4708 7465616368
4709 6174696f6e73202c20616e6420
4710 67616d6520277320
4711 6275696c64
4712 402c402030303020636f7069657320
4713 656e67696e
4714 68756d616e
4715 6469736320
4716 2e20447572696e6720
4717 61626c65202c20
4718 706f7274756e
4719 676976696e6720
4720 70657220686f757220
4721 5061726b20
4722 68657273656c6620
4723 6c61726765737420
4724 477265656b20
4725 646f776e2074686520
4726 202e200a2054686520
4727 6f6e65206f6620746865206d6f737420
4728 556e697465642053746174
4729 617474656d7074656420746f20
4730 657870656374656420
4731 617574686f72697469657320
4732 70696c6f747320
4733 6e6f746564207468617420
4734 4a61636b736f6e20
4735 627265616b20
4736 667269656e6420
4737 4675727461646f20277320
4738 70726f766964656420
4739 6672756974
4740 6472616d6120
4741 616d6f6e672074686520
4742 416c6920277320
4743 7772697474656e20627920
4744 706f776572
4745 496e7374697475746520
4746 6964656e74696669
4747 6368617261637465726973746963
4748 4d61676e
4749 7472756520
4750 42726f6164
4751 7375626d6172696e6520
4752 4b7572737469
4753 6a6f75726e616c
4754 5468616b73
4755 766f6c756d
4756 696e63686573202820
4757 6f6363757272656420
4758 4761626261722053696e6768
4759 41746c616e746120
4760 696e666f726d6174696f6e20
4761 e28099207320
4762 486967682053
4763 546f776572204275696c64696e6720
4764 566565727520
4765 736369656e7469
4766 43616e61646120
4767 63656c6562
4768 706879736963616c20
4769 416e74697175
4770 6e656172627920
4771 646175676874657220
4772 646f6573206e6f7420
4773 5765737420456e64204769726c73202220
4774 4469766973696f6e20
4775 436f6c6472756d2053746f6e657320
4776 4d657869636f20
4777 456c657068616e746120
4778 547265617375727920
4779 73656d6920402d4020
4780 6d696420402d4020
4781 656c696d696e
4782 46657264696e616e6420
4783 43726f79646f6e20
4784 307320
4785 326e
4786 333920
4787 34202c2074686520
4788 393520
4789 417368
4790 4173747261
4791 42656c
4792 4375
4793 436865
4794 43617468
4795 436976696c20
4796 44617920
4797 447572696e6720
4798 4465737069746520
4799 456d70
4800 476f7665726e
4801 486572
4802 48696c6c20
4803 4a6f
4804 4b6f72
4805 4d79
4806 4d6964
4807 4d617269
4808 4e616d
4809 4f6c6420
4810 4f726f7a
4811 506974
4812 50686f
4813 526573
4814 526f73
4815 53696d
4816 537570
4817 546572
4818 54616465
4819 5779
4820 57617920
4821 626f6e20
4822 62756c
4823 626f756e64
4824 63616c20
4825 636974656420
4826 63697479206f6620
4827 656d20
4828 65616c20
4829 666c65
4830 666f6f74
4831 67657420
4832 687573
4833 6a6577
4834 6b73202c20
4835 6c65642074686520
4836 6d6174657320
4837 6d656e74696f6e
4838 6e6f73
4839 6e616e636520
4840 7279
4841 736f70
4842 73746963
4843 736f7567687420
4844 7479202c20
4845 74726f70
4846 756220
4847 776f7264
4848 77696c6c
4849 b920
4850 73202e
4851 73206f6e2074686520
4852 65726f757320
4853 7468652073616d6520
4854 696e61202c20
4855 6564202e2054686520
4856 616c656e7420
4857 2e204a
4858 2e205374
4859 74696c6c
4860 726561736f6e20
4861 72656a6563
4862 6f6e69756d20
4863 67202c20
4864 696e207468617420
4865 696e204e6f76656d62657220
4866 73746570
4867 737465616420
4868 746f20666f726d20
4869 61746f727320
4870 68697020
4871 656c656d656e747320
4872 69636120
4873 6963202c20
4874 616e20616e6420
4875 697365642074686520
4876 696c6c69
4877 757262
4878 757279202c20
4879 77617320756e
4880 616d706c
4881 736967
4882 73697a
4883 646920
4884 7468617420697320
4885 7468617420697420
4886 756e697420
4887 7769746820746865697220
4888 68617669
4889 73202c20696e636c7564696e6720
4890 6c6976696e6720
4891 6574696e6720
4892 6f737068
4893 65202c206120
4894 65202c20686520
4895 65202c202220
4896 656e74656420
4897 626568617669
4898 6174696f6e20666f7220
4899 6174696f6e207769746820
4900 6162696c
4901 636f6d6520
4902 73202e2053686520
4903 73706f726520
4904 7768657468657220
4905 7768657265
4906 73686f
4907 65727320696e2074686520
4908 7365656d
4909 6174656420696e20
4910 6174656420696e2074686520
4911 7065726d616e656e7420
4912 71756573
4913 6f7420746f20
4914 706f72746963
4915 5374756469
4916 6f6e207468652042696c6c626f61726420
4917 6f6e6520402d4020
4918 776f726b656420
4919 6f6f6b
4920 6465726976
4921 3420402e4020
4922 6f74686572207468616e20
4923 32303135202c20
4924 707265737320
4925 6564756c
4926 77686f2077617320
4927 677561726420
4928 677261646520
4929 6f6220
4930 626563617573
4931 676f696e6720
4932 497420277320
4933 626173696320
4934 6564202c2074686520
4935 6d75737420
4936 636f61737420
4937 736b6920
4938 616e6369656e7420
4939 2e202220496e20
4940 7375626a65637420
4941 66696c6d2077617320
4942 29202c206120
4943 747572657320
4944 73757272656e
4945 7465656e20
4946 6d697373696f6e
4947 496e646961202c20
4948 7768656e2068652077617320
4949 6e616d657320
4950 54686f6d617320
4951 62656c6f6e67
4952 696e766974
4953 666f6c6c6f77656420627920
4954 666f6c6c6f77696e672074686520
4955 436f6d6d
4956 66696374696f6e616c20
4957 77656c6c20402d4020
4958 436872697320
4959 6c6f73696e6720
4960 636f6d706c61696e
4961 63756c7420
4962 6d61727269656420
4963 656d656e74202c20
4964 6361706974616c20
4965 73696465206f662074686520
4966 67616d6573202c20
4967 6472656164
4968 6c6f6e6720402d4020
4969 2e204465737069746520
4970 77696e64
4971 77696e647320
4972 62726f7468657220
4973 64657363726962656420617320
4974 616c74686f7567682074686520
4975 666f756e6420696e20
4976 6f63636173
4977 666f7263656420746f20
4978 726573756c7420
4979 62656c69656620
4980 7065722067616d6520
4981 7075727375
4982 6f7869646520
4983 6f677261706869
4984 73746f7279
4985 6d6f726e696e6720
4986 6172746973747320
4987 61677265656420746f20
4988 6174746572736f6e20
4989 736f6d657468696e6720
4990 707265737375726520
4991 7375636365737366756c6c7920
4992 47656e6572616c20476f7665726e6d656e7420
4993 70726f63656564
4994 726561636865642074686520
4995 67726f7570206f6620
4996 4772616d
4997 7363686564756c
4998 7472616e7366
4999 646f206e6f7420
5000 686973746f726963616c20
5001 766f63616c20
5002 4f726c616e64
5003 6d656d62657273206f662074686520
5004 436f726e
5005 73656e7420746f20
5006 766963746f727920
5007 706c616e6e696e6720
5008 73747269637420
5009 737566666572656420
5010 77616e74656420746f20
5011 2e20220a
5012 626f6469657320
5013 70726f706f73656420
5014 5275737369616e20
5015 53636f74
5016 7377616c6c6f77
5017 576f726c642057617220494920
5018 696e766f6c76656420696e20
5019 5269636861726420
5020 61626f76652074686520
5021 6261636b67726f756e6420
5022 676174686572
5023 616363657074656420
5024 6d756c7469706c6520
5025 5468616b757220
5026 707265636564
5027 72656167656e747320
5028 617373617373696e6174696f6e20
5029 4361707461696e20
5030 4561726c79204e656f6c697468696320
5031 5061727661746920
5032 73747564696f20616c62756d20
5033 44c3ad617a20
5034 7477656e747920402d4020
5035 4d757365756d206f6620
5036 536d69746820
5037 746578747320
5038 73686f6f74696e6720
5039 736563757269747920
5040 66756e67757320
5041 6d69202920
5042 756c74696d6174656c7920
5043 6465706c6f79
5044 6c61636b206f6620
5045 636172626f6e6172696120
5046 626f74746f6d20
5047 52686f646520
5048 7072696d6172696c7920
5049 566963746f72
5050 63616c6962657220
5051 696d6d6564696174656c7920
5052 636172656572202c20
5053 4b696e67646f6d202c20
5054 6b65707420
5055 636f6e6e656374656420
5056 46657264696e616e64204d617820
5057 326e6420
5058 417374726165757320
5059 50686f656e69
5060 5461646575737a20
5061 52686f64652049736c616e6420
5062 3131202c20
5063 3130202c20
5064 333120
5065 333520
5066 33303020
5067 33726420
5068 38303020
5069 3d20
5070 417269
5071 4243
5072 426520
5073 42616c
5074 426561
5075 426f6f6b20
5076 42616e67
5077 434e
5078 437265
5079 44616e69
5080 454153
5081 466f7220
5082 4665617374206f662074686520
5083 47726567
5084 47616c6c69
5085 49202c20
5086 4a616e20
5087 4b61
5088 4c69676874
5089 4d20
5090 4d7973
5091 4e6f20
5092 4f62
5093 50696c
5094 506f706520
5095 50696767
5096 526164
5097 5379
5098 54656c
5099 5465616d20
5100 5768
5101 576520
5102 616b20
5103 626f6e6520
5104 63726f77
5105 63726f7373
5106 666173
5107 66656c6c6f7720
5108 6765
5109 67616e
5110 67656e20
5111 676574
5112 696f7220
5113 69626c6520
5114 6b6d202920
5115 6c656420746f20
5116 6d657320
5117 6d202c20
5118 6d7574
5119 6e6f7220
5120 6e6561746820
5121 6f6b20
5122 7061697220
5123 7279696e6720
5124 726f756e64696e6720
5125 7465737420
5126 7461626c6520
5127 74656c6c
5128 74616e65
5129 77726563
5130 78697320
5131 796b
5132 796f756e
5133 7a7920
5134 c3b6
5135 652042
5136 7320416e67
5137 7468726f70
5138 7468696e677320
5139 2c2068652077617320
5140 656420402d4020
5141 79202220
5142 6f7262
5143 61726368
5144 2e204b
5145 746967
5146 72657370
5147 72657461696e
5148 72656d61696e20
5149 6f6e616c6420
5150 65722053
5151 657220402d4020
5152 6572202820
5153 6f662054686520
5154 6f6620616c6c20
5155 612047
5156 61202c20616e6420
5157 656e6a
5158 656e6520
5159 696e20616e6420
5160 6173207468657920
5161 737461626c6520
5162 73746174696e6720
5163 6573202220
5164 6174656420746f2074686520
5165 726f6c657320
5166 656c696e6720
5167 616e20756e
5168 616e20277320
5169 6f6c696320
5170 656372756973
5171 61636164656d
5172 77617320626f726e20
5173 69726520
5174 726966
5175 697320616e6420
5176 697320746f20
5177 73696120
5178 73697a6520
5179 64696167
5180 646974696f6e7320
5181 646974696f6e206f6620
5182 6469616c6f67
5183 6164766572
5184 756e6976657273
5185 686177
5186 73202c206120
5187 6167657320
5188 61676573206f6620
5189 65746572
5190 6576656e7420
5191 65202c2062757420
5192 65202c20616e642074686520
5193 756c6620
5194 756c747572616c20
5195 636f6e7374
5196 636f6e666972
5197 31393230
5198 70726f6d6f74
5199 696e2074686520556e697465642053746174657320
5200 6f70706f7274756e
5201 6174696f6e2077617320
5202 64656974696573202c20
5203 74686574696320
5204 617020
5205 61707065
5206 74696f6e20616e6420
5207 73706561
5208 65727320696e20
5209 73656520
5210 706572736f6e20
5211 697479206f662074686520
5212 6172652074686520
5213 617265206e6f7420
5214 6d616368
5215 6d61617420
5216 65642062792068697320
5217 7473207765726520
5218 3120402d4020
5219 2e20416e20
5220 6976616c656e7420
5221 776f726b202c20
5222 6865722066617468657220
5223 32303039202c20
5224 32303038202c20
5225 747769636520
5226 7368697070
5227 3230313020
5228 2e20546f20
5229 6974697a
5230 7468697320706572696f6420
5231 617373656d626c
5232 6169726669656c
5233 6174207468652074696d6520
5234 70687920
5235 7965617273202e20
5236 617520
5237 6f666669636520
5238 696e636c756465642074686520
5239 616e636520746f20
5240 6d75736963616c20
5241 576865656c65722068616420
5242 2e2022200a20
5243 7375627374
5244 737562737472
5245 7375626a6563
5246 6465636164
5247 22202c20776869636820
5248 736869702077617320
5249 737572666163
5250 67656e757320
5251 417573747269
5252 61726d6f7220
5253 7374617274696e6720
5254 5468617420
5255 546865736520
5256 596f726b20277320
5257 776865726520697420
5258 66757475726520
5259 696e20313937
5260 29202e20496e20
5261 6172636861656f6c6f676973747320
5262 2e204675727461646f20
5263 6d6f76656420746f20
5264 73696e67657220
5265 2e204d6f737420
5266 2e204d61726b6772616620
5267 6d697820
5268 3139343320
5269 74686572652077617320
5270 737563636573
5271 696e636f72
5272 696e636964
5273 6c6f6e6720626172
5274 7475726e656420
5275 4e424320
5276 6e6f72746865726e20
5277 73706563696573206f6620
5278 7361696420746f20
5279 66616d6f757320
5280 4d616a
5281 726573756c74206f6620
5282 696465617320
5283 776172202e20
5284 736f6d65206f6620
5285 617265617320
5286 436869656620
5287 417072696c
5288 2e204561636820
5289 436861726c6f74
5290 636f6e747261737420
5291 4672616e636520
5292 64656c69766572
5293 6d6f6e756d656e74
5294 7374617475746520
5295 676f6c6420646f6c6c6172
5296 657870616e64
5297 746861742068652068616420
5298 6571756970
5299 64697374696e6775
5300 50726f6a65637420
5301 426f61726420
5302 4c6f7320416e67
5303 2e0a496e2074686520
5304 3120e28093203020
5305 686973746f72696320
5306 626174746c656372756973
5307 6f67726170687920
5308 6d61736b7261
5309 636f757020
5310 6c61746572202c20
5311 2e204173206120
5312 73657875616c20
5313 47656f7267
5314 5362202820
5315 5362200a20
5316 576869746520
5317 6f6363757069656420
5318 696e646976696475616c20
5319 426c7565204a61636b6574
5320 64656e6f6d696e
5321 657665727468
5322 64657374726f79656420
5323 6e6f6d696e6174656420
5324 736978746820
5325 746872656174656e
5326 7468696e6b20
5327 506f727475
5328 6d6167617a696e6520
5329 70726f706167616e646120
5330 656e74657265642074686520
5331 6d656d626572206f662074686520
5332 696e737472756d656e74
5333 446f6d696e6963616e2052657075626c696320
5334 63757272656e7420
5335 656e676167656420696e20
5336 616d6f756e74206f6620
5337 556e6465726e6561746820
5338 50616c696e20
5339 50656e6775
5340 4d6564776179204d6567
5341 65636f6e6f6d696320
5342 6578656375
5343 456d6d7920
5344 4d696c697461727920
5345 496e7465726e6174696f6e616c20
5346 70757263686173
5347 666f726569676e20
5348 70726f706572747920
5349 737570706c7920
5350 76617269657479206f6620
5351 646f63756d656e74
5352 476561737472756d20
5353 43687269737469616e20
5354 6465627574656420
5355 43616e616469616e20
5356 63616e63657220
5357 7061747465726e20
5358 636f6d706c657820
5359 746865205472656520
5360 6469616d6574657220
5361 466972737420
5362 76657373656c
5363 4d61676e6f6c
5364 4f726f7a636f20
5365 7369676e20
5366 64726561646e
5367 646961676e6f73
5368 4c6f7320416e67656c
5369 556e6465726e6561746820746865205472656520
5370 4d6564776179204d6567616c697468
5371 3235
5372 323620
5373 373920
5374 39202e20
5375 417261
5376 416c65
5377 417369616e20
5378 427920
5379 42616368
5380 426f6c6c79776f6f6420
5381 436f74
5382 437570
5383 446f75
5384 44656c
5385 447574636820
5386 4553
5387 4669
5388 486f7420
5389 4a6f73
5390 4c6967687420
5391 4d616e
5392 4d6972
5393 4f200a20
5394 506174746572736f6e20
5395 527564
5396 526f636b
5397 5377
5398 53756e
5399 53706563
5400 536576656e74
5401 546869
5402 54657373
5403 5479706520
5404 5669
5405 57696c6c20
5406 57617368
5407 59656172
5408 62616e6e
5409 63656c6c
5410 6461746120
5411 652e
5412 65696768
5413 65656e746820
5414 66616c6c
5415 6761746520
5416 686120
5417 686f6f6420
5418 697070
5419 6a756d
5420 6a617a
5421 6b696e67
5422 6b657420
5423 6b696c6c20
5424 6c6176
5425 6c657373
5426 6d7320
5427 6d6f62
5428 6e7320
5429 6e7920
5430 6e6174696f6e
5431 73656172
5432 7361797320
5433 746f70
5434 7573202e20
5435 757320616e6420
5436 766f6e20
5437 776f6f64
5438 79616e20
5439 7a79
5440 cebc
5441 e282
5442 65202820
5443 7320617420
5444 732061742074686520
5445 746869
5446 746869636b20
5447 65726174656420
5448 74202220
5449 696e666c
5450 696e73706563
5451 696e7374727563
5452 696e7369646520
5453 696e6e657220
5454 616e6b20
5455 6f7269
5456 6f72202e20
5457 6172726976
5458 616c657320
5459 7469746c656420
5460 6572202c20616e6420
5461 6f6620496e64696120
5462 656e6120
5463 696e204c
5464 696e204d617920
5465 696e2053657074656d62657220
5466 617320686520
5467 6f756420
5468 6f757365
5469 7374616e6420
5470 73746174657320
5471 73747265657420
5472 737461696e656420
5473 746f20746865697220
5474 6573206120
5475 61746567
5476 726f6d616e
5477 202c202220
5478 202c207769746820
5479 61742053
5480 69746564202c20
5481 6973636f20
5482 2220696e20
5483 696c6c696f6e20
5484 617369
5485 61736b
5486 6163696420
5487 616374696f6e7320
5488 61637475616c6c7920
5489 65736820
5490 616d617465
5491 402d402074696d6520
5492 402d40206c696b6520
5493 6469766572
5494 74686174206120
5495 666f722069747320
5496 756e69747320
5497 636820616e6420
5498 73202c207769746820
5499 6c6976
5500 757374202c20
5501 757375616c20
5502 65747765656e20
5503 636f6e646974696f6e20
5504 313930
5505 70726f626c
5506 70726f6772616d
5507 6c6561766520
5508 64656164
5509 64656570
5510 62756467
5511 6162616e64
5512 6561726e656420
5513 6f72206f6620
5514 6170706172
5515 657874656e64
5516 73202e205468657920
5517 72756d6f72
5518 726573656d626c
5519 74696d657220
5520 29203b20
5521 73657920
5522 2c20616e64206120
5523 6666696320
5524 64756f20
5525 6f67656e
5526 72616e6b656420
5527 747320696e20
5528 3b20696e20
5529 706172746c7920
5530 736f207468617420
5531 53746570
5532 6d616e75
5533 6d616e6966
5534 6176616e6e
5535 74726120
5536 6f6f746820
5537 32303037
5538 3230303220
5539 3230303520
5540 68617320616c736f20
5541 32303132202c20
5542 746869732077617320
5543 7374726f6e67
5544 666f726d6174696f6e20
5545 65646c7920
5546 7370656369616c
5547 626f617420
5548 63726577
5549 63726561746520
5550 41727420
5551 6f627461696e
5552 6d65657420
5553 706c6179656420627920
5554 506f6c69736820402d4020
5555 617567
5556 656e636520616e6420
5557 6f6666657220
5558 706f7373
5559 6d696c657320
5560 6d696c6573202820
5561 6d616e202c20
5562 66696e69736820
5563 696e746572736563
5564 696e7465727669657720
5565 6261736564206f6e2074686520
5566 72656c65617365206f6620
5567 7472616666696320
5568 656e636f7572
5569 7365766572
5570 416d656e64
5571 72656e67
5572 74757265
5573 7369676e656420
5574 7375727665
5575 737572726f756e64696e6720
5576 68696d2074686520
5577 6d61696e6c7920
5578 7465656e
5579 746f727320
5580 737563682061732074686520
5581 6661637420
5582 61726d656420
5583 63656e7475727920
5584 737461727420
5585 696e20313934
5586 436f6d6d756e
5587 6265727420
5588 74696f6e206f66206120
5589 6c696e657320
5590 7472616e73706f72
5591 6f66666963657220
5592 2e20426563
5593 2e2042757420
5594 706f736974696f6e206f6620
5595 6c696b652074686520
5596 43617274657220
5597 7375636365737320
5598 3139383820
5599 6772616d20
5600 556e69746564204b696e67646f6d20
5601 6e6f69736520
5602 646f6c6c6172
5603 62726f6b6520
5604 416374
5605 7374617465206f6620
5606 333020526f636b20
5607 576f726b7320
5608 4d6168
5609 656c656374696f6e20
5610 636f6c6c656374656420
5611 7374616e64617264
5612 636f6e74696e75656420
5613 466c65746368
5614 477265656e
5615 4d696e697374657220
5616 73747564656e74
5617 6d6179206861766520
5618 2e204576
5619 636f6c756d
5620 6e616d65206f662074686520
5621 696e7374616c6c
5622 61686c
5623 2e20416e646572736f6e20
5624 73746174656420746861742074686520
5625 617474656d707420746f20
5626 6571756976616c656e7420
5627 66657272656420746f2074686520
5628 65796520
5629 70617373656e67
5630 54696d657320
5631 6d7573696369616e20
5632 6a6f696e656420
5633 426f73746f6e20
5634 636f7572736520
5635 726573706f6e7369626c6520
5636 636f6d6d756e6963
5637 646566656e73
5638 62726964676520
5639 6e6561722074686520
5640 5068696c20
5641 737567676573746564207468617420
5642 776f6d656e20277320
5643 4d6f727269736f6e20
5644 70726f766964
5645 6578616d706c6520
5646 6f627365727661746f727920
5647 746820402d40206d696e75746520
5648 6f636375706174696f6e20
5649 416972637261667420
5650 746f7761726420
5651 746f776172647320
5652 6176657261676520
5653 7363656e6520
5654 726574697265
5655 7265746972656420
5656 646973636f7665727920
5657 76657273696f6e206f662074686520
5658 72616e6765206f6620
5659 66656574202820
5660 647261776e20
5661 73756c6669646520
5662 64726f7070
5663 41697220466f72636520
5664 62656e6566
5665 726567756c617220736561736f6e20
5666 6d6978656420
5667 666561747572656420
5668 56616c6b79726961204368726f6e69636c65732049494920
5669 706f74656e7469616c20
5670 636f6e64756374656420
5671 6578697374696e6720
5672 62616e646d616e20
5673 696d70726f76
5674 746f6e6e
5675 626174746c6573686970
5676 53656120
5677 6661766f7269746520
5678 74656d706c657320
5679 526567696d
5680 556e64657267726f756e6420
5681 4a756c69616e20
5682 686f75727320
5683 776964656c7920
5684 65786365707420
5685 70726576656e7420
5686 64657465726d696e
5687 62617474657269657320
5688 6c6963656e73
5689 467265646572
5690 4a65727a7920
5691 5265766f6c75
5692 5a617061746120
5693 656e7669726f6e6d656e74616c20
5694 6578706572696d
5695 63617272696564206f757420
5696 6d616a6f72697479206f6620
5697 626f6d62617264
5698 6c697374206f6620
5699 706c617920402d40206f6666
5700 45727a6865727a6f672046657264696e616e64204d617820
5701 6a756467
5702 6c656769736c
5703 47726f757020
5704 6175646576
5705 6f776c656467
5706 726174686572207468616e20
5707 537465766520
5708 41727468757220
5709 7468657265666f726520
5710 476f6c64656e20
5711 49726f6e2041676520
5712 4b75727374696e20
5713 63656c656272
5714 77696c6c696e6720746f20
5715 44616e69656c20
5716 4665617374206f662074686520476f617420
5717 4c696768746e696e6720
5718 726573706f6e64
5719 61636164656d696320
5720 696e636f72706f72
5721 50656e6775696e
5722 57617368696e67746f6e20
5723 70726f626c656d
5724 29202c2074686520
5725 3134
5726 31202c2074686520
5727 32202e2054686520
5728 333620
5729 3330202c20
5730 363420
5731 416b
5732 417320
5733 41202c20
5734 414120
5735 4261
5736 426f79
5737 426168
5738 4265206120
5739 437572
5740 4475
5741 446570
5742 456172
5743 46726f6e
5744 47756c6620
5745 4875
5746 486f75736520
5747 4b616c
5748 4b6f6e
5749 4d75
5750 4d6573
5751 4e61
5752 4f76657220
5753 506963
5754 506f74
5755 507265737320
5756 526f64
5757 536f
5758 53616c
5759 537269
5760 5465
5761 546f20
5762 546f74
5763 554e
5764 56696c6c
5765 5669636520
5766 5765
5767 57726974
5768 62696c6c696f6e20
5769 636d20
5770 63757020
5771 646e657920
5772 6461696c7920
5773 65617320
5774 657574
5775 6661726520
5776 66c3bc
5777 666573746976
5778 6875
5779 68616c6c20
5780 687970
5781 696b
5782 696669
5783 6a65
5784 6b6f20
5785 6b6579
5786 6c6f67
5787 6c656420627920
5788 6c61636b
5789 7061696420
5790 726163
5791 73706c
5792 737573
5793 7374696d
5794 73616e63
5795 74657374
5796 7473202c20616e6420
5797 766972
5798 77696e6720
5799 78666f726420
5800 796f757220
5801 c5a1
5802 746865727320
5803 74686f756768
5804 657269
5805 696e656420
5806 696e7920
5807 2c20697420
5808 616e6a
5809 616e6920
5810 6f726d
5811 6f726e20
5812 6f7269616c20
5813 617261
5814 617276
5815 6172696c7920
5816 616c7320616e6420
5817 616c202c20616e6420
5818 616c69737420
5819 616c697a656420
5820 6f20616e6420
5821 7265696e
5822 7265616c6c7920
5823 7265636f6d6d
5824 72657065
5825 6f6e746f20
5826 6f6e6573202c20
5827 6f6e796d
5828 657220277320
5829 61202920
5830 616e64204a
5831 616e64206865722073697374
5832 6f6e2068657220
5833 6f6e20746865697220
5834 696e20277320
5835 696e20616c6c20
5836 696e204f63746f62657220
5837 696e204a616e7561727920
5838 696e67206f6e20
5839 696e6720746865697220
5840 6173206265696e6720
5841 73746174696f6e20
5842 73746179
5843 737461676520
5844 737472656e67
5845 746f20706c617920
5846 746f2074616b6520
5847 657320617420
5848 68696572
5849 726f6c
5850 636865
5851 6368656420
5852 656c6c7920
5853 656c6570
5854 656c656d656e7420
5855 6f6c64657220
5856 697461676520
5857 697461626c6520
5858 616c20616e6420
5859 22206f6620
5860 2220666f7220
5861 22202920
5862 617374696320
5863 61736b656420
5864 757269657320
5865 6f6d65
5866 6573746967
5867 6f776520
5868 726964696e6720
5869 6f662074686520616c62756d20
5870 6973207365656e20
5871 64697420
5872 746861742068616420
5873 746861742061726520
5874 746861742068652077617320
5875 746861742069742077617320
5876 706c6f7420
5877 6164696e6720
5878 6164766973
5879 6b20616e6420
5880 756e6e
5881 756e69766572
5882 6861697220
5883 757365642074686520
5884 757373696f6e20
5885 657474
5886 657473202c20
5887 657479202c20
5888 756c6174656420
5889 202e204120
5890 76652074686520
5891 70726f76
5892 696e2074686520554b
5893 282049
5894 28202220
5895 6f706f6c
5896 646562
5897 74656420616e6420
5898 6f72206f662074686520
5899 6f72206d6f726520
5900 617073
5901 6578636c75
5902 776572652074686520
5903 7765726520616c736f20
5904 74696f6e2077617320
5905 73202e204120
5906 73707265616420
5907 73686f74
5908 7768696c65202c20
5909 656420746f206120
5910 74696d65206f6620
5911 2c20616e642077617320
5912 6f7473202820
5913 70657269616c20
5914 69747920746f20
5915 7175616c69747920
5916 6f7567686c7920
5917 72616e7420
5918 3b206120
5919 3b20686520
5920 6964657320
5921 3120616e6420
5922 6d616e64696e6720
5923 2e204164
5924 2e20417420
5925 3220616e6420
5926 32202820
5927 3220402c4020
5928 666972656420
5929 617279202c20
5930 68656967687420
5931 7475727265
5932 74757265206f6620
5933 7475726e696e6720
5934 74726f75
5935 35202920
5936 32303036202c20
5937 7320616e64206120
5938 4368696e6120
5939 73206f66206120
5940 2e200a2053
5941 666c616e6b
5942 3230313420
5943 617761726520
5944 61776172647320
5945 707265736572
5946 677565736520
5947 626f6174
5948 617420746865207369746520
5949 736572766520
5950 7068617261
5951 7965617273206f6620
5952 6f6c6f6769657320
5953 6d696e69737472
5954 776562
5955 74696e67206120
5956 61732061202220
5957 70706720
5958 416e636f6e
5959 416e7570
5960 706c6179656420696e20
5961 492077617320
5962 676f696e6720746f20
5963 66696e697368656420
5964 2e2053617072616e6720
5965 2e205365766572616c20
5966 3139393420
5967 4272696467
5968 626173697320
5969 6d6f6e6420
5970 72656c656173656420696e20
5971 676f6473202c20
5972 656c6c657220
5973 706561636520
5974 636f616c20
5975 736b696c6c
5976 6573736f72
5977 656e63657320
5978 73657665726520
5979 6f6e6c79206120
5980 73746962
5981 776f756c642068617665206265656e20
5982 6465636c696e
5983 72656e616d
5984 7072696f7220746f2074686520
5985 6564207468617420686520
5986 65642074686174202220
5987 746f2062652074686520
5988 7768656e20686520
5989 6e616d656e7420
5990 6d616465206120
5991 7368697073207765726520
5992 736f6d65206f662074686520
5993 696e766573746967
5994 6d6f76656d656e7420
5995 73696e676c657320
5996 436c7562
5997 436c756220
5998 6d656d6f727920
5999 6f6666696365727320616e6420
6000 63617061626c6520
6001 68756d616e7320
6002 687964726f
6003 646570726563
6004 2e20447572696e672074686520
6005 77696e6420
6006 77696e6e657220
6007 616374207769746820
6008 66696c6d202c20
6009 4368726973746d6173202220
6010 7468656d657320
6011 7761732074686520666972737420
6012 64616d6167
6013 636f756e746572
6014 666f7263656420
6015 63756f757320
6016 726573756c74696e6720
6017 2e2050726f
6018 73747269616c20
6019 776172202c20
6020 62696f757320
6021 4e6f72746820416d65726963616e20
6022 6c616e64696e6720
6023 7265717565737420
6024 72657175657374
6025 636c6f73656c7920
6026 746f702074656e20
6027 70726f7465737420
6028 636c61737369
6029 6d61792068617665206265656e20
6030 61732077656c6c2061732074686520
6031 736c6f77
6032 202e20496e2074686520
6033 536869766120277320
6034 526f757465203430
6035 706572666f726d656420
6036 4c6f6e646f6e202c20
6037 75736564206173206120
6038 6d6f6e756d656e747320
6039 696e766f6c76696e6720
6040 4f6e6520
6041 64657374726f
6042 70696c6f74
6043 6d6564696120
6044 76616c756520
6045 696e20776869636820686520
6046 3139323920
6047 70726f6365737320
6048 47756172
6049 6a6f696e65642074686520
6050 626f6f6b
6051 636f75727420
6052 4c6f766520
6053 4e657720596f726b204369747920
6054 7472616e7366657272656420746f20
6055 686973746f7269616e20
6056 696e6372656173656420
6057 6c6162656c20
6058 766f63616c7320
6059 67726f77746820
6060 73756767657374656420746861742074686520
6061 436f72657920
6062 4d6f7274696d657220
6063 70616e656c20
6064 70726f6d6f74696f6e20
6065 7369676e69666963616e746c7920
6066 436861796b
6067 65666665637420
6068 3220e28093203020
6069 54686572652027732047
6070 52657075626c
6071 67726561746c7920
6072 6170706c69
6073 7061727420696e2074686520
6074 43656e7472616c20
6075 636f6e74726f6c206f662074686520
6076 736f727469
6077 5572616e696120277320
6078 696e6469636174656420
6079 7175617274657220
6080 517565656e20
6081 7072616973656420
6082 73636f70696320
6083 676f646465737320
6084 68656c70656420
6085 74726f6f707320
6086 657870657269656e636520
6087 746563686e69
6088 7363686f6c61727320
6089 4e20402d4020383820
6090 63616d65726120
6091 53697070
6092 7061727469616c20
6093 64617973206c6174657220
6094 4b61726c20
6095 5665657275
6096 446576696e20546f776e73656e642050726f6a65637420
6097 496d70657269616c20
6098 686f737469
6099 73717561726520
6100 737175616420
6101 696e737469747574696f6e7320
6102 4672616e636973636f20
6103 6e6174757265206f662074686520
6104 63697263756d
6105 68617070656e
6106 736570617261746520
6107 4172636861656f6c6f676963616c2053757276657920
6108 616e797468696e6720
6109 6c6f6e67657220
6110 736f756e64747261636b20
6111 4e6f727468204361726f6c696e6120
6112 6e657773706170
6113 6e657773706170657220
6114 6469766964656420696e746f20
6115 4b72616b
6116 726172656c7920
6117 204c616e6b
6118 6d6178696d756d20
6119 637265646974656420
6120 50656e6e73796c76616e
6121 c2b56d20
6122 6368656d6963616c20
6123 65787472656d6520
6124 63657274696669656420
6125 436f6e666564657261746520
6126 486973746f727920
6127 48696e647520
6128 4f736972
6129 6f70696e696f6e20
6130 657874656e7369766520
6131 4e616d656c65737320
6132 546572726974
6133 68757362616e646d616e20
6134 6f7420746f204265206120
6135 706f727469636f20
6136 4772616d6d7920
6137 50686f656e697820
6138 506967676f747420
6139 70616972206f6620
6140 6164766572746973
6141 636f6e6669726d
6142 436861726c6f74746520
6143 6d61736b72617920
6144 652e67
6145 e282b920
6146 616d617465757220
6147 62756467657420
6148 6d616e75666163
6149 6d616e6966657374
6150 46726564657269636b20
6151 657574656e
6152 436861796b6f76
6153 546865726520277320476f7420746f204265206120
6154 546865726520277320476f7420746f20426520612057617920
6155 20e0b8
6156 22202c2074686520
6157 30746820
6158 3132
6159 3136
6160 32202c2074686520
6161 3335
6162 34303020
6163 35202c2074686520
6164 37746820
6165 373520
6166 4170
6167 4174
6168 417265
6169 427261
6170 436572
6171 43656c
6172 434f20
6173 4456
6174 4461686c
6175 47616d
6176 476f6420
6177 4861
6178 48657220
6179 4b20
6180 4b6f
6181 4b617920
6182 4b756d
6183 4b697420277320
6184 4b726173
6185 4c6963
6186 4d6174
6187 4d6f6c
6188 4d656469
6189 4e617368
6190 4f7468657220
6191 506163
6192 50756e
6193 506c6179657220
6194 53697220
6195 53637265
6196 53756e20
6197 5475
6198 5543
6199 56656e
6200 56617469
6201 61696e6520
6202 62657320
6203 626f756e6420
6204 626f6e657320
6205 626168
6206 62726f776e20
6207 63202e20
6208 63656e73
6209 636175736520
6210 6369656e7420
6211 636976696c
6212 636974697a
6213 6465727320
6214 64727920
6215 656167
6216 65616c7320
6217 65706c617920
6218 65646974696f6e20
6219 66616972
6220 6661726d
6221 66616e7320
6222 67726f7373
6223 697468657220
6224 6b6565
6225 6b6f6b20
6226 6c6f79
6227 6c6f6f6b20
6228 6d6f756e6420
6229 6e696e
6230 706974
6231 706173
6232 706170
6233 7068657220
6234 726f6e67
6235 736c696768
6236 7479
6237 746163
6238 746170
6239 75616c
6240 757469
6241 757265
6242 77616c
6243 776173
6244 77656172
6245 797374
6246 657261746520
6247 7420277320
6248 746865207465616d20
6249 696e7420
6250 2c20696e636c7564696e6720
6251 6564206f7220
6252 6564206f757420
6253 6f72757320
6254 6172746963
6255 616c73207765726520
6256 2e205265
6257 2e204a6f686e20
6258 72656d696e
6259 7265666572
6260 6f6e6567
6261 6f66204c
6262 6f66207468697320
6263 6f662077686f6d20
6264 612053
6265 6720616e6420
6266 67202f20
6267 656e616e7469
6268 656e6c697374656420
6269 616e6420402d4020
6270 6f6e202220
6271 6f6e2068697320
6272 696e20496e64696120
6273 696e67207769746820
6274 696e672066726f6d20
6275 696e67202c20616e6420
6276 737461
6277 73746f726520
6278 746f20402d4020
6279 746f206861766520
6280 746f2070726f7669646520
6281 6174696e6720746f20
6282 617474726163
6283 726f6c6c20
6284 202c2077617320
6285 6368616e6e
6286 656c6574
6287 6d206f6620
6288 69636f70
6289 616e2043
6290 6f6c6572
6291 6174207468697320
6292 69746120
6293 6974616e20
6294 6974656d
6295 69746162
6296 697465642074686520
6297 666f727761726420
6298 697373
6299 69736f6c
6300 22202e0a
6301 22202e20496e20
6302 7572656420
6303 6163747320
6304 69726c20
6305 616d202c20
6306 616d656e7420
6307 616d6d756e
6308 656e20616e6420
6309 402d402070
6310 402d4020757020
6311 402d4020636c61737320
6312 402d402077696e6e696e6720
6313 402d4020746f20402d4020
6314 7269636820
6315 697320756e
6316 546865204d
6317 666f722074776f20
6318 756e64
6319 756e6720
6320 77697468206f7468657220
6321 6861707320
6322 73202c202220
6323 6167726963
6324 7573656420617320
6325 6574656420
6326 6574746520
6327 6279204d
6328 6f73656c6563
6329 7261696c
6330 72616973656420
6331 65202c20776869636820
6332 696e20746865206561726c7920
6333 282042
6334 2820626f726e20
6335 62656520
6336 62656174656e20
6337 7465642062792074686520
6338 6162736f72
6339 656172746820
6340 6f72202220
6341 657863
6342 73202e2046
6343 69742074686520
6344 6974202c20
6345 6974202220
6346 69742068616420
6347 73706f
6348 73706565
6349 7368656c6c
6350 726563656e7420
6351 7265637275
6352 7265737420
6353 7265737369766520
6354 6f72646e616e636520
6355 7365697a
6356 6174656420616e6420
6357 6174656420776974682074686520
6358 7065727375
6359 696e6773206f6620
6360 68616420746f20
6361 69646c7920
6362 53746566
6363 666967687420
6364 616c6c6f7720
6365 74616b
6366 74616b657320
6367 7477696e20
6368 736869726520
6369 7368697265202c20
6370 617474656e64656420
6371 61202c206120
6372 6573202c20696e636c7564696e6720
6373 68617320616e20
6374 32303133202e20
6375 6974696f6e7320
6376 697469657320616e6420
6377 7374726f6e6f6d
6378 73747261746567
6379 616972706f727420
6380 616972706f72747320
6381 616972737061636520
6382 707265736964
6383 646973706c617920
6384 6172646f20
6385 617264732074686520
6386 636f6e74656d
6387 636f6e74656e7420
6388 6f6c6f6769737420
6389 416e6369656e7420
6390 61667465722068697320
6391 6166746572206265696e6720
6392 506f6c69636520
6393 7368652068616420
6394 3820616e6420
6395 696e636c7564656420696e2074686520
6396 616e6e756c617220
6397 6f766572206120
6398 63617276
6399 6361727279696e6720
6400 4272697374
6401 626173656420696e20
6402 72656c65617365202c20
6403 676f6473202e20
6404 697a65642074686520
6405 6d6f737420696d706f7274616e7420
6406 616c62756d2077617320
6407 656c6c656420746f20
6408 70656f706c
6409 636f61636820
6410 736b756c6c20
6411 6b6e657720
6412 6b6e6f7473202820
6413 657373656e7469616c20
6414 74686f7567682074686520
6415 737562636f6e74696e
6416 7375627374697475
6417 7570206120
6418 6465636f6d
6419 73747275637475726520
6420 726f77202c20
6421 70726f647563656420627920
6422 6869676820402d4020
6423 7475616c20
6424 73697374657220
6425 6d697373696f6e7320
6426 6d697363756f757320
6427 6163636f7264
6428 737461727320
6429 7368697073202c20
6430 6465766f
6431 6c6f636174696f6e20
6432 7468656d20746f20
6433 29202e200a20
6434 646972656374656420627920
6435 6d617474657220
6436 656e67696e6520
6437 6c6f7373206f6620
6438 6d6f76696520
6439 7465616d20277320
6440 72656d61696e646572206f662074686520
6441 4c657769
6442 776f726b206f6620
6443 776f726b20616e6420
6444 2e204d616e7920
6445 73636f726564206120
6446 72656c61746976656c7920
6447 6c696b65206120
6448 4d6172736820
6449 6361707461696e20
6450 3139343420
6451 64657363726970
6452 67616d65706c617920
6453 726f737320
6454 e280942074686520
6455 617070656172656420696e20
6456 6469736369706c
6457 64726577
6458 6c6f6e6720746f6e7320
6459 3139383420
6460 2e20546872
6461 2e205468617420
6462 73696465206f6620
6463 726570726573656e747320
6464 77617320746865206f6e6c7920
6465 6f66662074686520
6466 646576656c6f706564206120
6467 7472656173
6468 637573746f6d
6469 6973737565206f6620
6470 656c656374696f6e7320
6471 676f6420277320
6472 617070726f76
6473 4e6f72746820416d657269636120
6474 4e424120686973746f727920
6475 68656c69636f70
6476 6f6772617068657220
6477 466c79696e6720
6478 706f77657220746f20
6479 6d7573696320766964656f20
6480 4d696e69737472
6481 746f70206f662074686520
6482 73747564656e7420
6483 617274697374
6484 2e20546869732077617320
6485 73202e200a2054686520
6486 77696e206f76657220
6487 4175737472616c69616e20
6488 67756e7320
6489 61732022206120
6490 4672616e6b20
6491 2e204c6174657220
6492 7374617475
6493 696e766f6c76656420
6494 77726f7465207468617420
6495 636f6d706c6574656c7920
6496 736f6d657768617420
6497 466f726d
6498 417567757374202c20
6499 6e6f74656420746861742074686520
6500 53686f72
6501 657373696f6e7320
6502 6372697469637320
6503 6d756e6420
6504 626f6f6b202c20
6505 636f6e73697374696e67206f6620
6506 4772616e6420
6507 4d7573696320566964656f20
6508 696e6372656173696e6720
6509 6d656d62657273206f6620
6510 636f7570
6511 436c61726b736f6e20277320
6512 6f62736572766174696f6e7320
6513 73657820
6514 7265706f72746564207468617420
6515 73657474696e6720
6516 686f7374
6517 72697661746520
6518 70726973696e6720
6519 4368616972
6520 7265746972
6521 636f6e76696e63
6522 4d6f6e756d
6523 6369747920277320
6524 7265706c6163656420627920
6525 76696f6c656e7420
6526 4765726d616e7320
6527 706965636520
6528 616666656374656420
6529 69726f6e636c
6530 70726f66657373696f6e
6531 536246
6532 6d616b657320
6533 7765656b
6534 6d657468796c
6535 43656e74657220
6536 6b696c6c656420
6537 666f63757320
6538 48617274
6539 706c616e657420
6540 6d616e6167656d656e7420
6541 7765656b20656e64696e6720
6542 6265636f6d657320
6543 72656163746f7220
6544 526963686d6f6e6420
6545 6e7969204b
6546 6372756973657220
6547 756e6971756520
6548 646966666963756c7420746f20
6549 626174746c65736869707320
6550 72656167656e7420
6551 737472616967687420
6552 6165726f64726f6d657320
6553 55706461746520
6554 73616372656420
6555 54686169203a20
6556 65617274687374617220
6557 70726520402d402077617220
6558 73656c6620402d4020646570726563
6559 56616c6c657920
6560 7065616b696e6720
6561 2e20496e737465616420
6562 6f7267616e697a6174696f6e7320
6563 616e656174657220
6564 73747265616b20
6565 3020e28093203020
6566 7363756c707475726520
6567 636572656d6f6e7920
6568 73756d6d6572206f6620
6569 426174746c65205371756164726f6e20
6570 64656665617420
6571 7465727269746f7269657320
6572 77616c6c697320
6573 6368616d70696f6e7368697020
6574 416c6c20402d4020537461722047616d6520
6575 466f6f7462616c6c204c656167756520
6576 746f6d6220
6577 6469646e20277420
6578 746563686e6963616c20
6579 736f7572636520
6580 7370656564206f6620
6581 537472616368616e20
6582 6865616c746820
6583 66696e616e6369616c20
6584 6d6172726961676520
6585 736574746c656d656e7420
6586 6e617272617469766520
6587 6d616465206f6620
6588 72656c69656620
6589 536563726574617279206f662074686520
6590 43616272616c20
6591 66616e74727920
6592 6861726d656e64
6593 2e2049747320
6594 4974616c7920
6595 456e7465727461696e6d656e7420
6596 526f6d616e
6597 552e532e20
6598 6368616c6c656e67
6599 656d6261726b
6600 70657220686f7572202820
6601 42726f616477617920
6602 48696768205365617320
6603 436174686f6c696320
6604 476f7665726e6f7220
6605 526573656172636820
6606 736f7567687420746f20
6607 4f726c616e646f20
6608 436f726e77616c6c697320
6609 42616e676b6f6b20
6610 65717569706d656e7420
6611 47656f7267696120
6612 506f727475677565736520
6613 426163686368616e20
6614 536576656e7465656e746820
6615 546869726420
6616 57696c6c20426520
6617 6162616e646f6e
6618 6d696c65732070657220686f7572202820
6619 5265766f6c7574696f6e20
6620 554e4553
6621 656c657068616e7420
6622 63617061626c65206f6620
6623 657574656e616e7420
6624 436861796b6f76736b7920
6625 4b697420277320436f74
6626 616d6d756e6974696f6e20
6627 48696768205365617320466c65657420
6628 202220
6629 20e0b9
6630 3133202c20
6631 3235202c20
6632 3338
6633 333220
6634 343220
6635 34202e2054686520
6636 353620
6637 35202e2054686520
6638 3736
6639 373220
6640 383620
6641 393120
6642 417420
6643 417070
6644 4268
6645 426572
6646 42424320
6647 437269
6648 436176
6649 436f6d6520
6650 436175
6651 436f6e67
6652 436f756e63
6653 447261667420
6654 4820
6655 486f6e
6656 48756d
6657 48616e6e
6658 486f636b657920
6659 496c
6660 496620
6661 4a61
6662 4a6f75726e
6663 4d6172696120
6664 4e696768
6665 4f7574
6666 4f6c79
6667 5061
6668 506174
6669 506f70
6670 50726f70
6671 506574657220
6672 5075626c696320
6673 52656c
6674 526170
6675 5269636b20
6676 52756e20
6677 536172
6678 53616d
6679 536576
6680 536567
6681 534d5320
6682 536176616e6e
6683 546f7572
6684 556b
6685 556c
6686 566972
6687 56697368
6688 5769
6689 57696e
6690 576f6d656e20
6691 5a696c
6692 61756c
6693 61696d
6694 61696d20
6695 627261
6696 626f7264657220
6697 636f737420
6698 6473206f6620
6699 64616e67
6700 646174696e6720
6701 666563
6702 6679696e6720
6703 68656e
6704 69626572
6705 6a6f6220
6706 6b7920
6707 6b6720
6708 6c6f72
6709 6c617720
6710 6e6572
6711 6e696e672074686520
6712 6f6368
6713 6f74696320
6714 70617920
6715 7061636b
6716 7261746520
6717 72616c202c20
6718 73696e
6719 7365202c20
6720 736176
6721 7465202c20
6722 7472656520
6723 74616c6520
6724 746f7070
6725 757472
6726 75616c69747920
6727 766175646576
6728 776974
6729 77617264
6730 77656c6c
6731 776f756e64
6732 7769636b20
6733 796120
6734 7a65
6735 8892
6736 c2b0
6737 e28892
6738 65202e2054686520
6739 73206f7220
6740 74686f73
6741 74686920
6742 74686f7573
6743 6e20616e6420
6744 657274656420
6745 657279202c20
6746 657273202c20616e6420
6747 6572696120
6748 74202e20
6749 742077617320
6750 696e6920
6751 696e756d20
6752 2c204a6f7264616e20
6753 2c207768696c6520
6754 2c207375636820617320
6755 616e74696320
6756 65642069747320
6757 65642061732074686520
6758 61726120
6759 6172746572
6760 616c6465
6761 2e20436f6e
6762 72656c7920
6763 726573697374
6764 726562656c
6765 726573746f72
6766 72656d656d626572
6767 657220746f20
6768 6f662041
6769 6f6620666f757220
6770 6f6620416e74697175
6771 6f6e20616e20
6772 6f6e2069747320
6773 6f6e204e6f76656d62657220
6774 696e2068657220
6775 696e20736f6d6520
6776 696e204e424120686973746f727920
6777 6f75697320
6778 7374756d
6779 7374616e63
6780 73746f6f6420
6781 746f2077696e20
6782 746f20706572666f726d20
6783 65732061742074686520
6784 6174757320
6785 686972
6786 726f6164
6787 63686563
6788 63686f736520
6789 656c69
6790 656c657373202c20
6791 6d20616e6420
6792 69637320
6793 69636f6e
6794 69636b7320
6795 696369646520
6796 686520626563616d6520
6797 69746174696f6e20
6798 6973656420627920
6799 6973c582617720
6800 22202e20486520
6801 2220546865726520277320476f7420746f20426520612057617920
6802 617373756d
6803 61636f
6804 616374656420
6805 6163636c61696d20
6806 776173206e616d
6807 776173206d61646520
6808 776173207468656e20
6809 656e2074686520
6810 402d4020696e20402d4020
6811 7269666c
6812 726967696e
6813 6f662074686520736561736f6e20
6814 776966
6815 7769636820
6816 6973207468617420
6817 73696d70
6818 546865204665617374206f662074686520476f617420
6819 6469656420
6820 6469616c20
6821 6469656420696e20
6822 74686174207468697320
6823 746861742079656172
6824 61646d6974
6825 67686574
6826 2773202c20
6827 68616972
6828 73202c207375636820617320
6829 6c6970
6830 75736820
6831 657620
6832 6f7373
6833 7261696e20
6834 72616973
6835 72617020
6836 7261696420
6837 636f6e73657276
6838 31393138202c20
6839 202e205468697320
6840 202e2053686520
6841 70726f73706563
6842 696e20746865207365636f6e6420
6843 696e2074686520776f726c6420
6844 696e2074686520554b20
6845 2820652e67
6846 686973207769666520
6847 6f7079
6848 6465657020
6849 627563
6850 6f76696c20
6851 6162726f
6852 6162726f616420
6853 6578706563
6854 77657265206e6f7420
6855 73202e20486f7765766572202c20
6856 6f636b656420
6857 73686f726520
6858 636c6f636b20
6859 0a203320
6860 726563656e746c7920
6861 657273206f662074686520
6862 657273202720
6863 696d696572
6864 2e205468652066696c6d20
6865 74696d65202c2074686520
6866 29202e
6867 29206f6620
6868 292077617320
6869 6f646420
6870 736567
6871 73656174656420
6872 6f74726f70
6873 496e2074686520
6874 7065726d697373696f6e20
6875 7465726d696e
6876 696e67696e6720
6877 696e67616c20
6878 696e677320696e20
6879 686164206e6f7420
6880 6f67696520
6881 746963616c6c7920
6882 3b207468657920
6883 706172747320
6884 7061727420696e20
6885 706f7274696e6720
6886 6d616e64
6887 2e204172
6888 776f726c64
6889 747279
6890 35206d696c6c696f6e20
6891 7468656972206f776e20
6892 746865697220666972737420
6893 3230303120
6894 3230303420
6895 3320616e6420
6896 7363616c6520
6897 706f6f7220
6898 656e647320
6899 657374657220
6900 2e0a4f6e20
6901 666c6f77
6902 666c6f7720
6903 202c20616e642077617320
6904 32303131
6905 3230313520
6906 6974696573206f6620
6907 75747920
6908 68617665206e6f7420
6909 313837
6910 736563746f72
6911 73656372657420
6912 677565737420
6913 626f7820
6914 6469736f7264657220
6915 617420746865206261636b20
6916 63726564697420
6917 636f6d6d616e6420
6918 636f6d6d616e64206f6620
6919 556e69746564202c20
6920 6665656c20
6921 6d696e696d
6922 6d656574
6923 6d656368616e
6924 416e746f6e
6925 726567697374
6926 6372696d696e
6927 6372696d6520
6928 6f66666572656420
6929 706f73736962
6930 416c6275
6931 6d616e206f662074686520
6932 6f776e657220
6933 616e6e6578
6934 676f7469
6935 3920402e4020
6936 696e746572616374696f6e20
6937 6361727269
6938 63617276656420
6939 636172626f6e20
6940 3139393220
6941 3139393820
6942 6261736562
6943 676f647320616e6420
6944 636f616368
6945 736b696e20
6946 736b656c6574
6947 74206f6620417070
6948 6b6e6f7720
6949 657373656c20
6950 647572696e67206120
6951 6465636973
6952 416d7920
6953 73796d70
6954 706c616365206f6620
6955 746872696c6c
6956 746f696420
6957 29202c20776869636820
6958 67656e75
6959 68696d20746f20
6960 707269657374
6961 73657276656420617320
6962 596f726b
6963 746f72616c20
6964 7265616d20
6965 617465732074686520
6966 666163656420
6967 666163696c697469657320
6968 61726d6f72656420
6969 6163637573656420
6970 6e616d65642074686520
6971 696e74656e
6972 5468696e677320
6973 616c6961202c20
6974 7269636b20
6975 61707065617220
6976 506f6c69736820756e64657267726f756e6420
6977 696e20313932
6978 7769746864726177
6979 756e64657220402d4020
6980 617374616c20
6981 6172636861656f6c6f67697374
6982 686f6c64696e6720
6983 686f6c647320
6984 2e20466f6c6c6f77
6985 436f6d6d6974
6986 6c696e6b20
6987 6d61746368657320
6988 6d61726b20
6989 65666620
6990 746f6e202c20
6991 66756e6572
6992 736f6c75
6993 73636f7265642074686520
6994 4d617274696e20
6995 74686572652061726520
6996 6e6f206c6f6e67657220
6997 656420666f72206120
6998 6f776576657220
6999 6c6f6e67202c20
7000 31393835202c20
7001 7475726e7320
7002 6e6f7274686561737420
7003 61697263726166742061726520
7004 616e74696d6f6e7920697320
7005 7468656d656420
7006 7468656d202c20
7007 62726f616420
7008 646576656c6f706d656e74206f6620
7009 697479206f66205a616772656220
7010 666f756e6420696e2074686520
7011 666f726d206f6620
7012 636f756e747269
7013 6e65676f7469
7014 67726f75707320
7015 6c6c65727920
7016 636f6c6c617073
7017 65616368206f7468657220
7018 6669766520796561727320
7019 737465616d
7020 7374657020
7021 5368697661202c20
7022 636c7573696f6e20
7023 736974657320
7024 6c6567616c20
7025 3139333920
7026 466c6f72
7027 4368696c6472656e20
7028 6d757369632076696465
7029 6d61726b65642074686520
7030 746f70206669766520
7031 c3ad6e20
7032 617274696c6c65727920
7033 67656e65726174696f6e20
7034 616972207472616e73706f727420
7035 646976696e
7036 68616c66206f6620
7037 68616c66206f662074686520
7038 2e204578
7039 686f6d65207465616d20
7040 736c6f7720
7041 65737461626c69736820
7042 4d696b6520
7043 6e6f746520
7044 417373697374
7045 706572666f726d696e6720
7046 2e20416e74696d6f6e7920
7047 64656c69626572
7048 7375676765737420
7049 73756c667572
7050 7374617465202c20
7051 6f70656e656420
7052 416e646572736f6e20277320
7053 77726f74652074686520
7054 62656c696576656420746f20
7055 7365656e20696e2074686520
7056 53617072616e672077617320
7057 53617072616e6720277320
7058 636c656172
7059 70617373696e6720
7060 76616c696420
7061 63726974696369736d20
7062 50726f6d697363756f757320
7063 61657269616c20
7064 6365707420
7065 426f6f67696520
7066 6c61696420
7067 726967687420746f20
7068 636f6d6d756e697469657320
7069 66726f6e74
7070 6578706c6f
7071 7374796c
7072 7374796c657320
7073 646570696374656420
7074 61637469766974696573202c20
7075 4f7267616e
7076 67726f776e20
7077 6d61737320
7078 666c6f6f7220
7079 736f75746820402d4020
7080 202e20417320
7081 6578616d696e
7082 506f6c616e6420277320
7083 73657875616c69747920
7084 74656d706572
7085 746820402d4020706c61636520
7086 47656f7079
7087 70726f6d6f74656420746f20
7088 626568696e642074686520
7089 61726561206f6620
7090 62616e6420277320
7091 616476616e636520
7092 6561726c6965737420
7093 4c69626572
7094 617665726167656420
7095 707269736f6e
7096 696e666c75656e63656420627920
7097 4c6974746c6520526f636b20417273656e616c20
7098 43686170
7099 636173656d
7100 706f776572656420
7101 7261797320
7102 6f70706f6e
7103 65737461626c6973686d656e7420
7104 63617573656420
7105 656475636174696f6e616c20
7106 5265636f72647320
7107 5265636f7264696e6720
7108 6568626f6f
7109 6368617274206174206e756d62657220
7110 536f7669657420556e696f6e20
7111 4a657769736820436f6d6d756e
7112 46696c6d
7113 52757373696120
7114 74656e64657220
7115 73756c666f6e69756d20
7116 73697820402d4020
7117 6173736f63696174696f6e20
7118 73756273657175656e7420
7119 717561727465727320
7120 6d616e6167657220
7121 6265636f6d696e6720
7122 6265636f6d696e67206120
7123 7375626d6172696e
7124 7375626d6172696e657320
7125 726f7373657220
7126 706f70756c6174696f6e20
7127 766f6963
7128 3620402e40203220
7129 7365636f6e647320
7130 706f6c69637920
7131 6c6f636174656420696e20
7132 4d69636861656c204a6f7264616e20
7133 536f6369657479206f6620416e74697175
7134 70656e616c747920
7135 7061696e74
7136 73706563696d656e7320
7137 646966666963756c747920
7138 626174746c657368697020
7139 2e2054686572652061726520
7140 7363686f6c617220
7141 5472696d7572
7142 4465706172746d656e7420
7143 4361706520
7144 676c6964657220
7145 676c6964696e6720
7146 6f73617572757320
7147 3b20426c61636b6965202c20313932
7148 7061727469616c6c7920
7149 7265636f676e697a
7150 506f6568
7151 55706f6e20
7152 4261736b657462616c6c20
7153 4f2027
7154 726567617264656420617320
7155 446576696e20546f776e73656e642042
7156 7065616b656420
7157 696d7061637420
7158 626c6f636b61646520
7159 74726561747920
7160 73747265616d20
7161 617761726465642074686520
7162 576974682074686520
7163 e381ae
7164 677569746172
7165 67756974617220
7166 696e74657265737420696e20
7167 5365636f6e64204369747920
7168 6b6d202f2068203b20
7169 6172636869746563747572616c20
7170 7465727269746f727920
7171 41757374726f20402d402048756e67617269616e204e61767920
7172 6c69746572617475726520
7173 706c61696e206d61736b72617920
7174 736572766963657320
7175 667275697420626f647920
7176 616e616c7973697320
7177 436f757274206f6620417070
7178 506c617953746174696f6e20
7179 54726f70687920
7180 61646f7074656420
7181 4920276d20
7182 66616d696c79202c20
7183 6469637461746f7220
7184 536f6e74686920
7185 6461726b20
7186 6c656176696e6720
7187 696e74656c6c6967656e636520
7188 67726164756174656420
7189 6d6567616c697468696320
7190 4d756d62616920
7191 6672657175656e746c7920
7192 696e646570656e64656e7420
7193 706c6174696e756d20
7194 73616665747920
7195 61636365737320746f20
7196 636f6c6c65676520
7197 6c61626f7261746f727920
7198 5765656b656e6420
7199 57697a617264
7200 59656f76696c20
7201 656e656d7920
7202 72656372656174696f6e616c20
7203 402c402036303020
7204 6d6574616c6c696320
7205 706f77657266756c20
7206 4d6964646c6520
7207 74726f706963616c20
7208 62656361757365206f6620
7209 6f63636173696f6e
7210 7472616e7366657220
7211 4d79736f726520
7212 4f6273657276
7213 74616e656f75736c7920
7214 64656e6f6d696e6174696f6e20
7215 41726162
7216 546573736120
7217 736561726368696e6720
7218 726f6d616e74696320
7219 7365766572656c7920
7220 7375727665696c6c
7221 466c65746368657220
7222 62656e6566697420
7223 44657075747920
7224 7265696e666f7263
7225 7765627369746520
7226 416e75706f6e6720
7227 536970707920
7228 63697263756d7374616e63
7229 4b72616bc3b3
7230 5465727269746f727920
7231 4b756d617220
7232 4b7261736e7969204b
7233 6b65657020
7234 736c696768746c7920
7235 7265666572656e63
7236 53746566616e20
7237 636f6e74656d706f7261727920
7238 4c6577697320
7239 536576656e7465656e746820416d656e64
7240 4b697420277320436f747920
7241 4f6c796d70
7242 556b7261696e
7243 566973686e75
7244 5a696c746f696420
7245 74686f7365206f6620
7246 73696d706c7920
7247 696d6965727a20
7248 426f6f676965204e696768
7249 536f6369657479206f6620416e74697175617269657320
7250 2e636f
7251 30202e20
7252 30202c2074686520
7253 3030202c20
7254 31333020
7255 3134202c20
7256 31353020
7257 333320
7258 34746820
7259 343720
7260 353420
7261 363920
7262 383220
7263 383920
7264 393620
7265 39202c2074686520
7266 416e20
7267 4120402d4020
7268 426f6c
7269 426972
7270 427564
7271 4265747765656e20
7272 434120
7273 43726f73
7274 436f756c
7275 44656e
7276 446573
7277 446f6e616c6420
7278 456d696c
7279 467269
7280 466c65
7281 46726f6d20
7282 466f757220
7283 4720
7284 47726f7373657220
7285 48696e
7286 486f7573
7287 48616d70
7288 497265
7289 4a6f6e
7290 4a617a
7291 4a61637175
7292 4b656e7420
7293 4b696d
7294 4b61746520
7295 4b617a
7296 4bc3b6
7297 4c6172
7298 4c696e67
7299 4d656d
7300 4d616c6c
7301 4d617373
7302 4d61736f6e20
7303 4f70
7304 4f78666f726420
7305 506f737420
7306 506f727420
7307 5072697661746520
7308 52616a
7309 544f
7310 547265
7311 546f7020
7312 54656c6563
7313 546f64617920
7314 557070657220
7315 566f6c
7316 57657374
7317 616520
7318 626f6d
7319 626164
7320 6275727920
7321 6365
7322 636c6520
7323 63726573
7324 636175
7325 63617374
7326 636f636b20
7327 636974696e6720
7328 64657320
7329 64756e
7330 6475737420
7331 64796e
7332 6472657373
7333 6461636f
7334 6566756c20
7335 66726f
7336 66697420
7337 66696c6c
7338 666f7567687420
7339 676f73
7340 676c65
7341 676f7420
7342 6761646520
7343 6761696e
7344 6769726c
7345 6761696e656420
7346 6865726520
7347 686f74
7348 68617264
7349 686f7020
7350 6962
7351 697265
7352 696f75736c7920
7353 6b617a
7354 6c6974
7355 6c6f7420
7356 6d6120
7357 6d6f6d
7358 6d6170
7359 6d6967
7360 6d6d202820
7361 6d61636869
7362 6d6f737068
7363 6e6120
7364 6e657420
7365 6f7374
7366 6f73202c20
7367 70656e74
7368 707574
7369 70616972
7370 70697374
7371 706f756e64
7372 7120
7373 72696320
7374 726f6e7320
7375 72696e67
7376 72737420
7377 73617920
7378 736f6e7320
7379 736177
7380 73627572
7381 746f75
7382 746173
7383 74756d
7384 74656d70
7385 746f64617920
7386 7567687420
7387 7573206f6620
7388 756767
7389 766163
7390 79696e672074686520
7391 796f75746820
7392 7a6577
7393 c3a4
7394 c487
7395 cebd
7396 7320746861742074686520
7397 73207375636820617320
7398 6572696e6720
7399 6572636520
7400 6572696320
7401 65726564206f6e20
7402 74206120
7403 696e686162
7404 696e73657920
7405 2c207765726520
7406 2c207468657920
7407 2c20686f7765766572202c20
7408 6564207468726f75676820
7409 656420696e746f2074686520
7410 6f7273
7411 6f7261727920
7412 61726d20
7413 617272657374
7414 616c79
7415 2e204920
7416 74697320
7417 72656d
7418 72657374656420
7419 7265706f72747320
7420 6f6e79
7421 6f662042
7422 6f662052
7423 6f6620402d4020
7424 6f662043726f617469
7425 61202e2054686520
7426 6720627920
7427 656e73206f6620
7428 656e61626c
7429 616e64204e
7430 616e64202220
7431 616e642068657220
7432 616e64206f7468657220
7433 616e642074776f20
7434 616e6420646973
7435 6f6e2035
7436 696e206561726c7920
7437 696e20417072696c20
7438 696e20466562727561727920
7439 696e2041756775737420
7440 696e204a756c7920
7441 696e20426c6f6f6420
7442 696e206469616d6574657220
7443 696e67205374
7444 696e672074686174202220
7445 617320697420
7446 6f7574657220
7447 746f207468697320
7448 746f206b65657020
7449 657320746861742074686520
7450 61747320
7451 61747461
7452 726f6f74
7453 726f736520
7454 726f6c6c
7455 202c20696e20
7456 202c20686520
7457 202c20776865726520
7458 202c20616c74686f75676820
7459 63686f73
7460 63686c6f72
7461 656c616e6420
7462 656c202e20
7463 6d2029202e20
7464 696369656e7420
7465 666f72746820
7466 666f72657374
7467 22202e20
7468 22202e200a20
7469 22204920
7470 22205765737420456e64204769726c73202220
7471 75727468657220
7472 616375
7473 6163636f6d70
7474 77617320666972737420
7475 776173207369676e
7476 7761732068656c6420
7477 77617320676976656e20
7478 6f6d6574
7479 6573636f72
7480 6972656420
7481 69726f6e20
7482 6972726567756c617220
7483 616d696c
7484 6f77202c20
7485 776964657220
7486 73696d
7487 5468652047756172
7488 6469657320
7489 6469756d20
7490 7468617420277320
7491 746861742073686520
7492 746861742079656172202c20
7493 666f72207365766572616c20
7494 666f72206578616d706c6520
7495 61646a
7496 61646963
7497 61646d696e69737472
7498 756e6974
7499 756e757375616c20
7500 27732053
7501 636820402d4020
7502 6c696368
7503 6c6976657320
7504 6167726f756e6420
7505 75736574
7506 7573656420696e2074686520
7507 6574776f6f6420
7508 6576656e
7509 6576696e20
7510 65766f6c
7511 6576616375
7512 656e74206f662074686520
7513 726176
7514 72617920
7515 756c7475726520
7516 636f6e666c
7517 636f6e73706972
7518 636f6e646974696f6e
7519 656e746572656420
7520 202e20486f7765766572202c20
7521 70726f76656420
7522 70726f6d70
7523 6c656669656c6420
7524 282050
7525 282053
7526 28205553202420
7527 6265617420
7528 7375737461696e656420
7529 6465706f73
7530 646570617274
7531 74656420666f7220
7532 6561726e
7533 7468656174657220
7534 746865697374696320
7535 6f756e64657220
7536 6578636c7564
7537 657869737420
7538 636f6d696e6720
7539 636f6d696320
7540 636f6d6520746f20
7541 74696f6e206265747765656e20
7542 6974206f6620
7543 73706f7420
7544 65727320746f20
7545 656420746f207265
7546 726573656d626c6520
7547 29206973206120
7548 7365617420
7549 70657273706563
7550 70657273697374
7551 74657273202c20
7552 647562696f757320
7553 697479202c20
7554 697368696e6720
7555 696e6773207765726520
7556 72616e6b206f6620
7557 7768696368207765726520
7558 77686963682068616420
7559 77686963682073686520
7560 6d617374
7561 6f74204c6963
7562 65642062792074776f20
7563 3b2073686520
7564 706172616c6c
7565 706172747920
7566 7061727473206f6620
7567 736f202c20
7568 736f206d75636820
7569 706f7274206f6620
7570 706f726172696c7920
7571 53742e20416e
7572 61766b617a
7573 2e20416c6c20
7574 656420696e2068697320
7575 776f726e20
7576 74726164656d
7577 64657273202c20
7578 6f6c6c6f7720
7579 65706f786964
7580 e2809320436861796b6f76736b7920
7581 73686966
7582 73686972
7583 616e64657220
7584 6e6f7420746f20
7585 6573202c206120
7586 666c616d6520
7587 686173206e6f7420
7588 6861732073696e636520
7589 496e66616e74727920
7590 202c20616e64206120
7591 32303131202c20
7592 32303134202e20
7593 656e642074686520
7594 666972737420402d4020
7595 36202920
7596 666f726d617420
7597 666f726d616c20
7598 617373657274656420
7599 6572202c2062757420
7600 65646974
7601 77686f20697320
7602 73706563756c
7603 7370656369666963
7604 67756520
7605 707265646563
7606 707265646f6d696e
7607 646973706c6179
7608 646973727570
7609 66696c6c20
7610 736572696f757320
7611 7068656e
7612 7965617220402d4020
7613 3720402e4020
7614 6d696e697374
7615 402c402034
7616 7765616c
7617 77656967687420
7618 3a2054686520
7619 2e20496e20313939
7620 6f627374727563
7621 65642061202220
7622 6d65616e7320
7623 416e64
7624 61757468
7625 707269736520
7626 6172696f20
7627 6d696c65202820
7628 696e636c7564657320
7629 6f776e656420
7630 7665727465
7631 63686172676520
7632 2e2053686f72
7633 61696e7420402d4020
7634 696e746572696d20
7635 6465206c6120
7636 3139393120
7637 6d6f6e7468202c20
7638 72656c656173657320
7639 74696d6520696e20
7640 7065646974696f6e20
7641 736576656e
7642 736576656e746820
7643 616e63657374
7644 73202c20616e64206120
7645 7375626d6974
7646 2e204865207468656e20
7647 7570206f6620
7648 6465636b20
7649 656e7469616c6c7920
7650 416d69746162
7651 706c6163656420696e20
7652 22202c206120
7653 70726f647563696e6720
7654 686967686c696768
7655 42726974697368
7656 72656e6577
7657 747562
7658 63636f7264
7659 7369676e6564206120
7660 6d616e79206465697469657320
7661 73617572
7662 65676574
7663 6c616e64202c20
7664 61626f7574206120
7665 61726d616d656e7420
7666 616363657074
7667 7768656e206120
7668 426c61636b20
7669 6e616d656e74
7670 7374617272696e6720
7671 74696f6e73206f662074686520
7672 6d6164652074686520
7673 7468656e20402d4020
7674 6c6f636b20
7675 506f6c6973682063756c7475726520
7676 66756e20
7677 436f6c6c6567
7678 686f6c64
7679 2e2046696c
7680 2e2046726f6d20
7681 2e20466f722074686520
7682 6f70657261746520
7683 6f7065726174696f6e73202c20616e6420
7684 636f6d706f6e
7685 636f6d70696c
7686 436f6d65647920
7687 436f6d6d616e64696e6720
7688 77656c6c206b6e6f776e20
7689 6174696f6e206f66206120
7690 6469726563746f72
7691 6c696e65202c20
7692 6d61746368
7693 76697375616c20
7694 636f6e74696e656e74616c20
7695 616e67657220
7696 7472616e736c
7697 436c6576
7698 776f726b206f6e2074686520
7699 6f6666696369616c7320
7700 66756e64616d
7701 736f6c656c7920
7702 706f736974696f6e7320
7703 6361706974
7704 68796d
7705 73756363657373202c20
7706 646973636f7572
7707 726f706861
7708 77696e74657220
7709 736f6e672077617320
7710 6169726372616674202c20
7711 74726970
7712 66696c6d6d616b
7713 4368726973746d617320616c62756d20
7714 64657363726962656420696e20
7715 73616d652074696d65202c20
7716 736169642073686520
7717 7361696420746f20626520
7718 6e65697468657220
7719 4d616368
7720 4d617572
7721 726573756c74202c20
7722 726573756c74656420696e20
7723 69737375656420
7724 64656d6f6c
7725 6d65204d696e697374657220
7726 72657665616c20
7727 62656c696566
7728 616e74697175
7729 65642068697320666972737420
7730 656e7375726520
7731 656e73656d626c6520
7732 7374616e646172647320
7733 617070726f707269
7734 6d696c6c696f6e20626168
7735 61636875736574
7736 746f6f6b20706c61636520
7737 676c617320
7738 61726561202c20
7739 73697465202c20
7740 73697474696e6720
7741 616c62756d7320
7742 526569676e20
7743 74686972747920402d4020
7744 617761792066726f6d20
7745 6c656164657220
7746 6c656164696e6720746f20
7747 6c6566742074686520
7748 6c6566742068616e6420
7749 6c6f616420
7750 456779707469616e2072656c6967696f6e20
7751 6d6f64656c20
7752 6d6f64657261746520
7753 6174686c6574
7754 636f72726563
7755 636f72727570
7756 73796e6f6e796d
7757 6d656e7473202c20
7758 636f6c6f72
7759 736c6162
7760 6576656e7473206f6620
7761 636f6e73696465726564206120
7762 726f79616c20
7763 776861742077617320
7764 6472756d
7765 656666656e20
7766 2e20416e6420
7767 64656c6567
7768 7068696320
7769 31393730
7770 617474656d7074656420
7771 616c6c6f77656420
7772 676f6c6420646f6c6c61727320
7773 7479706573206f6620
7774 62656c696576656420746861742074686520
7775 4f6e636520
7776 536f757468204361726f6c
7777 617574686f72697a
7778 6672696e67
7779 726f6c6520696e20
7780 6e61747572
7781 70617373657320
7782 746f2072657475726e20
7783 62757269616c20
7784 696d706f7274616e6365206f6620
7785 4775696c
7786 68656164206f6620
7787 2c206275742074686520
7788 72696768742068616e6420
7789 3120402e40203520
7790 666174686572202c20
7791 7761732072656c656173656420
7792 646566656e7369766520
7793 627265616b206f6620
7794 7472616e7366657272656420746f2074686520
7795 6272696566
7796 536f766965747320
7797 6c6162656c
7798 6e75747320
7799 7075626c69636174696f6e7320
7800 7374697475746520
7801 646570696374696e6720
7802 67726f77696e6720
7803 656420746f2062652074686520
7804 41726d7920436f6d6d616e64657220
7805 57616c657320
7806 6265737420402d4020
7807 7363686f6f6c73207765726520
7808 7075626c697368656420696e20
7809 7075626c6973686564206120
7810 6472696e
7811 6569766520
7812 73616c76
7813 74656d706f7261727920
7814 74656d706f726172696c7920
7815 70726f6d6f74696f6e616c20
7816 686f7374656420
7817 6f6363757069
7818 416972706f727420
7819 746f77617264732074686520
7820 617665726167696e6720
7821 494949205371756164726f6e20
7822 636c61696d656420
7823 646973636f766572656420
7824 77616e74656420
7825 6368616d626572
7826 61626f61726420
7827 706f6c696365206f6666696365727320
7828 4765726d616e79202c20
7829 63617573696e6720
7830 616e696d616c20
7831 736872696e657320
7832 656572696e6720
7833 746820616e642066696e616c20
7834 636c6173736963616c20
7835 6d616b696e6720697420
7836 6165726f64726f6d6520
7837 4d6167696320
7838 666f7820
7839 666f637573
7840 746f7572696e6720
7841 696e766f6c76656d656e7420
7842 676f6c6420646f6c6c61722077617320
7843 56616c6b79726961204368726f6e69636c6573204949
7844 262042
7845 4261726b657220277320
7846 74682063656e74757279202c20
7847 707572706f736520
7848 6b612053747265657420
7849 2e204f7468657220
7850 7265667573
7851 776174636820
7852 676f6464657373657320
7853 4b757266c3bc
7854 72756e6e696e6720
7855 746f6d6220402d4020
7856 65642068696d20746f20
7857 6c657474657220
7858 22204d616e656174657220
7859 636f6e7461696e696e6720
7860 73796e61676f6775
7861 7468656174726963616c20
7862 666967757265
7863 657069736f646520
7864 726571756972656420746f20
7865 41746c616e74696320
7866 4b68616e20
7867 4f666669636520
7868 63616e646964
7869 7469737375
7870 70726f6a656374202c20
7871 3b20426c61636b6965202c20313933
7872 73686170656420
7873 636f6d62696e656420
7874 5072696d65204d696e697374657220
7875 5065747269
7876 617373697374616e7420
7877 6173706563747320
7878 61737065637473206f6620
7879 426173616e7469
7880 686561726420
7881 6c646e20277420
7882 70726520402d402064726561646e
7883 676f616c74656e64657220
7884 737572766976
7885 737572766976696e6720
7886 636f6d706f756e64732061726520
7887 636f6c6c61626f726174696f6e207769746820
7888 4649547320
7889 696e737469747574696f6e20
7890 6f70706f7369746520
7891 6f7264657265642074686520
7892 6d65617375726520
7893 7072696e74696e6720
7894 6f7574736964652074686520
7895 6c697374656e
7896 6465616c207769746820
7897 6d6f6e74687320
7898 7265766f6c7574696f6e20
7899 7265766f6c7574696f6e61727920
7900 6578616d706c65202c20
7901 417761726473202c20
7902 4166726963616e20
7903 446566656e636520
7904 48656164
7905 61737369676e656420746f20
7906 646974696f6e616c6c7920
7907 6669676874696e6720
7908 70726576656e74
7909 76657273656c7920
7910 73756d6d657220
7911 426174746c65206f6620
7912 73756e6720627920
7913 636f6e66697363
7914 636f6d6d616e646572206f662074686520
7915 4e6f727468204361726f6c696e61202c20
7916 43726f617469616e20
7917 50616b697374616e20
7918 486f6c6964617920
7919 4a6170616e
7920 4a6170616e202c20
7921 536f757468
7922 6368616d70696f6e73686970
7923 64697363757373
7924 707572636861736520
7925 63697263756c6174696f6e20
7926 2b203320
7927 4f7065726174696f6e20
7928 72697475616c7320
7929 6d656d6f7269616c20
7930 2e20576974682074686520
7931 4341542054656c6563
7932 4f66666963657220
7933 737570706f7274696e6720
7934 457865746572204369747920
7935 65766572797468696e6720
7936 496e73746974757465206f66204172636861656f6c6f677920
7937 5374616e6973c582617720
7938 62726f61646361737420
7939 66616d696c69657320
7940 447265616d
7941 5220262042
7942 53616e666f726420
7943 66616c736520
7944 63686170656c20
7945 72617069646c7920
7946 70726f6869626974656420
7947 7461786f6e6f6d
7948 73637265656e
7949 636f6d6d697474656520
7950 524944
7951 65616e7768696c65202c20
7952 6c656e67746820
7953 746f206265636f6d65206120
7954 496e64757374727920
7955 776f756c64206e6f7420626520
7956 4e6f72746865726e205465727269746f727920
7957 6e6f726d616c20
7958 657870657269656e63656420
7959 507261c5a1
7960 6269727468
7961 666c696768747320
7962 6f63726174696320
7963 70657263757373696f6e20
7964 4375617574
7965 4368657374
7966 537570706f7274696e6720
7967 6a6577656c
7968 626f74746f6d206f662074686520
7969 566963746f72696120
7970 424345
7971 4541534120
7972 47616c6c69616e20
7973 50696c6f74204c6963
7974 54656c6c696368
7975 617263687920
7976 656e6a6f79
7977 636f6e7374616e746c7920
7978 7375627374616e7469
7979 64697374696e6775697368656420
7980 5362200a2032
7981 657665727468656c657373202c20
7982 446f75676c617320
7983 6469766572736520
7984 5374657068656e20
7985 7374726f6e676c7920
7986 506f6c69736820402d40206c616e677561676520
7987 4163747265737320
7988 537269204c616e6b
7989 546f7474656e20
7990 73757370
7991 617276697320
7992 756e6e696e67746f6e20
7993 756e697665727369
7994 64656261746520
7995 64657374726f7920
7996 436f72657920e2809320436861796b6f76736b7920
7997 6170706c69656420746f20
7998 746563686e697175
7999 4172656120
'''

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



