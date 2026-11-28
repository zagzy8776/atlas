"""Atlas HANDSHAKE — Kaggle T4 edition.

Answers three questions with measurements:
  1. Can a Rust process see and use the GPU from inside a Kaggle kernel?
  2. What exactly is the hardware? (name, compute capability, VRAM)
  3. Does GPU compute produce the RIGHT numbers? (NVRTC kernel, host verification)
Plus environment overhead: RAM/VRAM before and after context init.

Self-contained: writes the probe crate, installs a minimal Rust toolchain,
builds with cudarc dynamic-loading (no CUDA libs needed at build time), runs.
"""
import os
import subprocess
import time

WORK = os.path.expanduser("~/gpu_probe")
LOG = "/kaggle/working/handshake_output.txt"

log_lines = []


def sh(cmd, timeout=900):
    print(f"[cmd] {cmd}", flush=True)
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    tail_o, tail_e = r.stdout[-4000:], r.stderr[-4000:]
    print(tail_o)
    print(tail_e, flush=True)
    log_lines.append(f"$ {cmd}\n{r.stdout}\n{r.stderr}\n[exit {r.returncode}]")
    return r.returncode, r.stdout


# ── 0. Environment overhead baseline ────────────────────────────────────────
sh("nvidia-smi")
sh("free -b")
sh("df -h /kaggle/working")

# ── 1. Rust toolchain (minimal profile, ~30s) ──────────────────────────────
sh("curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain stable")
CARGO = os.path.expanduser("~/.cargo/bin/cargo")
sh(f"{CARGO} --version")

# ── 2. Write the probe crate ────────────────────────────────────────────────
os.makedirs(os.path.join(WORK, "src"), exist_ok=True)
with open(os.path.join(WORK, "Cargo.toml"), "w") as f:
    f.write("""[package]
name = "gpu_probe"
version = "0.1.0"
edition = "2021"

[dependencies]
cudarc = { version = "0.19", default-features = false, features = [
    "std", "driver", "nvrtc", "cuda-12010", "fallback-dynamic-loading",
] }

[profile.release]
opt-level = 3
""")

with open(os.path.join(WORK, "src", "main.rs"), "w") as f:
    f.write(r'''use cudarc::driver::{CudaContext, LaunchConfig, PushKernelArg};

fn main() {
    match run() {
        Ok(()) => println!("HANDSHAKE_OK"),
        Err(e) => {
            eprintln!("HANDSHAKE_FAILED: {e}");
            std::process::exit(1);
        }
    }
}

fn run() -> Result<(), String> {
    let count = CudaContext::device_count().map_err(|e| format!("driver query: {e}"))?;
    println!("device_count {count}");
    if count < 1 {
        return Err("no CUDA devices visible to the driver".into());
    }
    let ctx = CudaContext::new(0).map_err(|e| format!("no CUDA context on device 0: {e}"))?;
    println!("device_name {}", ctx.name().map_err(|e| format!("device name: {e}"))?);
    let major = ctx
        .attribute(cudarc::driver::sys::CUdevice_attribute::
            CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)
        .map_err(|e| format!("cc major: {e}"))?;
    let minor = ctx
        .attribute(cudarc::driver::sys::CUdevice_attribute::
            CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)
        .map_err(|e| format!("cc minor: {e}"))?;
    println!("compute_capability {major}.{minor}");
    let sms = ctx
        .attribute(cudarc::driver::sys::CUdevice_attribute::
            CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)
        .map_err(|e| format!("sm count: {e}"))?;
    println!("sm_count {sms}");
    let (free, total) = cudarc::driver::result::mem_get_info()
        .map_err(|e| format!("mem_get_info: {e}"))?;
    println!("vram_total_mb {}", total / (1024 * 1024));
    println!("vram_free_mb_after_ctx {}", free / (1024 * 1024));

    let stream = ctx.default_stream();

    let ptx = cudarc::nvrtc::compile_ptx(
        r#"
extern "C" __global__ void handshake(const float* x, float* y, size_t n) {
    size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { y[i] = 2.0f * x[i] + 1.0f; }
}
"#,
    )
    .map_err(|e| format!("NVRTC compile: {e}"))?;
    println!("nvrtc_compile OK");

    let module = ctx.load_module(ptx).map_err(|e| format!("load PTX: {e}"))?;
    let kernel = module.load_function("handshake").map_err(|e| format!("symbol: {e}"))?;

    const N: usize = 1 << 20;
    let host_x: Vec<f32> = (0..N).map(|i| (i % 1000) as f32 * 0.001).collect();
    let d_x = stream.clone_htod(&host_x).map_err(|e| format!("HtoD: {e}"))?;
    let mut d_y = stream.alloc_zeros::<f32>(N).map_err(|e| format!("alloc: {e}"))?;

    let mut builder = stream.launch_builder(&kernel);
    builder.arg(&d_x);
    builder.arg(&mut d_y);
    builder.arg(&N);
    unsafe { builder.launch(LaunchConfig::for_num_elems(N as u32)) }
        .map_err(|e| format!("launch: {e}"))?;

    let host_y: Vec<f32> = stream.clone_dtoh(&d_y).map_err(|e| format!("DtoH: {e}"))?;
    for i in 0..N {
        let want = 2.0 * host_x[i] + 1.0;
        if (host_y[i] - want).abs() > 1e-6 {
            return Err(format!("MATH_MISMATCH at {i}: gpu={} want={want}", host_y[i]));
        }
    }
    println!("kernel_verified_elements {N}");
    Ok(())
}
''')

# ── 3. Build (release; cudarc downloads, no CUDA libs needed at build) ──────
t0 = time.time()
rc, _ = sh(f"cd {WORK} && {CARGO} build --release 2>&1")
build_secs = int(time.time() - t0)
log_lines.append(f"BUILD_SECS {build_secs} rc={rc}")
print(f"BUILD_SECS {build_secs}")

# ── 4. Run the handshake ────────────────────────────────────────────────────
sh("free -b")
sh("cd " + WORK + " && LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH ./target/release/gpu_probe")
sh("free -b")
sh("nvidia-smi")

# ── 5. Persist everything to /kaggle/working (survives the session) ─────────
with open(LOG, "w") as f:
    f.write("\n".join(log_lines))
print("HANDSHAKE_LOG_WRITTEN", LOG)
