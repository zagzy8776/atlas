// gpu_probe — THE HANDSHAKE, Rust edition.
//
// Answers the operator's three questions with measurements, not claims:
//   1. Can a Rust process see and use the GPU? (context init + device query)
//   2. What are we working with? (name, compute capability, VRAM total)
//   3. Does real GPU compute produce CORRECT numbers? (NVRTC-compiled kernel,
//      exact float verification on the host)
//
// Uses cudarc with dynamic loading: CUDA libraries are dlopen'd at runtime,
// so this binary builds on machines with no CUDA at build time (Kaggle
// kernels, this Haswell box) and runs wherever a driver exists.

use cudarc::driver::{CudaContext, LaunchConfig, PushKernelArg};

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
    // ── Q1: does a CUDA context initialize? ─────────────────────────────────
    let count = CudaContext::device_count().map_err(|e| format!("driver query: {e}"))?;
    println!("device_count {count}");
    if count < 1 {
        return Err("no CUDA devices visible to the driver".into());
    }
    let ctx = CudaContext::new(0).map_err(|e| format!("no CUDA context on device 0: {e}"))?;
    let name = ctx.name().map_err(|e| format!("device name: {e}"))?;
    println!("device_name {name}");

    // ── Q2: what are we working with? ───────────────────────────────────────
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
    // mem_get_info returns (free, total) in bytes as usize — unlike the
    // attribute API, which overflows i32 past 2GiB.
    let (free, total) = cudarc::driver::result::mem_get_info()
        .map_err(|e| format!("mem_get_info: {e}"))?;
    println!("vram_total_mb {}", total / (1024 * 1024));
    println!("vram_free_mb {}", free / (1024 * 1024));

    let stream = ctx.default_stream();

    // ── Q3: does the GPU compute the RIGHT answer? ──────────────────────────
    // y[i] = 2*x[i] + 1 over 1M elements. Compile at runtime via NVRTC —
    // the same path candle kernels take — then verify on the host exactly.
    let ptx = cudarc::nvrtc::compile_ptx(
        r#"
extern "C" __global__ void handshake(const float* x, float* y, size_t n) {
    size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { y[i] = 2.0f * x[i] + 1.0f; }
}
"#,
    )
    .map_err(|e| format!("NVRTC compile: {e}"))?;

    let module = ctx
        .load_module(ptx)
        .map_err(|e| format!("load PTX module: {e}"))?;
    let kernel = module
        .load_function("handshake")
        .map_err(|e| format!("load kernel symbol: {e}"))?;

    // 1M elements — large enough to be a real launch, small enough for any VRAM.
    const N: usize = 1 << 20;
    let host_x: Vec<f32> = (0..N).map(|i| (i % 1000) as f32 * 0.001).collect();

    let d_x = stream
        .clone_htod(&host_x)
        .map_err(|e| format!("HtoD copy: {e}"))?;
    let mut d_y = stream
        .alloc_zeros::<f32>(N)
        .map_err(|e| format!("device alloc: {e}"))?;

    let mut builder = stream.launch_builder(&kernel);
    builder.arg(&d_x);
    builder.arg(&mut d_y);
    builder.arg(&N);
    unsafe { builder.launch(LaunchConfig::for_num_elems(N as u32)) }
        .map_err(|e| format!("kernel launch: {e}"))?;

    let host_y: Vec<f32> = stream
        .clone_dtoh(&d_y)
        .map_err(|e| format!("DtoH copy: {e}"))?;

    // Exact verification: 2*x + 1 is exactly representable for these inputs.
    let mut checked = 0usize;
    for i in 0..N {
        let want = 2.0 * host_x[i] + 1.0;
        if (host_y[i] - want).abs() > 1e-6 {
            return Err(format!(
                "MATH_MISMATCH at {i}: gpu={} host_expected={want}",
                host_y[i]
            ));
        }
        checked += 1;
    }
    println!("kernel_verified_elements {checked}");
    println!("nvrtc_compile OK");
    Ok(())
}