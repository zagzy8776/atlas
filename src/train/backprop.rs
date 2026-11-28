// src/train/backprop.rs
// Real backpropagation for the pure-Rust Transformer.
//
// This replaces the old `train_step` stub (which computed a loss and updated
// NOTHING). It performs a full forward pass that stores activations, then a
// reverse pass that produces analytic gradients for every parameter:
//   output_proj, final RMSNorm, per-layer {RMSNorm1/2, Wq/Wk/Wv/Wo, W1/W2/W3},
//   and the token embedding table (scatter-add).
//
// The loss is next-token cross-entropy at the final position — exactly the
// quantity `forward()` already computes logits for.
//
// Correctness is pinned by a finite-difference gradient check (see tests).

/// Re-exported so batching callers (`train/mod.rs`) can name it alongside
/// `LayerTrace` without importing the pool module separately.
pub use super::pool::{BwdScratch, HeadScratch};
use crate::neural_network::TransformerWeights;

// ── Gradient container (mirrors the weight layout) ───────────────────────────

#[derive(Clone)]
pub struct LayerGrads {
    pub rms1_weight: Vec<f32>,
    pub rms2_weight: Vec<f32>,
    pub wq: Vec<f32>,
    pub wk: Vec<f32>,
    pub wv: Vec<f32>,
    pub wo: Vec<f32>,
    pub w1: Vec<f32>,
    pub w2: Vec<f32>,
    pub w3: Vec<f32>,
}

#[derive(Clone)]
pub struct Grads {
    pub token_embeddings: Vec<f32>,
    pub layers: Vec<LayerGrads>,
    pub rms_final_weight: Vec<f32>,
    pub output_proj: Vec<f32>,
}

impl Grads {
    pub fn zeros_like(w: &TransformerWeights) -> Self {
        let layers = w
            .layers
            .iter()
            .map(|l| LayerGrads {
                rms1_weight: vec![0.0; l.rms1_weight.len()],
                rms2_weight: vec![0.0; l.rms2_weight.len()],
                wq: vec![0.0; l.wq.len()],
                wk: vec![0.0; l.wk.len()],
                wv: vec![0.0; l.wv.len()],
                wo: vec![0.0; l.wo.len()],
                w1: vec![0.0; l.w1.len()],
                w2: vec![0.0; l.w2.len()],
                w3: vec![0.0; l.w3.len()],
            })
            .collect();
        Self {
            token_embeddings: vec![0.0; w.token_embeddings.len()],
            layers,
            rms_final_weight: vec![0.0; w.rms_final_weight.len()],
            output_proj: vec![0.0; w.output_proj.len()],
        }
    }

    pub fn l2_norm(&self) -> f32 {
        let mut s = 0.0f32;
        for t in self.tensors() {
            for &x in t {
                s += x * x;
            }
        }
        s.sqrt()
    }

    /// Scale every gradient in place (e.g. by 1/batch).
    pub fn scale(&mut self, k: f32) {
        for t in self.tensors_mut() {
            for x in t.iter_mut() {
                *x *= k;
            }
        }
    }

    /// Accumulate `other` into `self`.
    pub fn add_(&mut self, other: &Grads) {
        for (a, b) in self.tensors_mut().into_iter().zip(other.tensors().into_iter()) {
            for (x, y) in a.iter_mut().zip(b.iter()) {
                *x += *y;
            }
        }
    }

    /// Global-norm gradient clipping. Returns the norm BEFORE clipping.
    pub fn clip_global_norm(&mut self, max_norm: f32) -> f32 {
        let norm = self.l2_norm();
        if norm > max_norm && norm > 0.0 {
            self.scale(max_norm / norm);
        }
        norm
    }

    /// All gradient tensors in canonical order.
    pub fn tensors(&self) -> Vec<&Vec<f32>> {
        let mut v: Vec<&Vec<f32>> = Vec::with_capacity(self.layers.len() * 9 + 3);
        v.push(&self.token_embeddings);
        for l in &self.layers {
            v.push(&l.rms1_weight);
            v.push(&l.rms2_weight);
            v.push(&l.wq);
            v.push(&l.wk);
            v.push(&l.wv);
            v.push(&l.wo);
            v.push(&l.w1);
            v.push(&l.w2);
            v.push(&l.w3);
        }
        v.push(&self.rms_final_weight);
        v.push(&self.output_proj);
        v
    }

    /// All gradient tensors mutably, same order as `tensors()`.
    pub fn tensors_mut(&mut self) -> Vec<&mut Vec<f32>> {
        let mut v: Vec<&mut Vec<f32>> = Vec::with_capacity(self.layers.len() * 9 + 3);
        v.push(&mut self.token_embeddings);
        for l in self.layers.iter_mut() {
            v.push(&mut l.rms1_weight);
            v.push(&mut l.rms2_weight);
            v.push(&mut l.wq);
            v.push(&mut l.wk);
            v.push(&mut l.wv);
            v.push(&mut l.wo);
            v.push(&mut l.w1);
            v.push(&mut l.w2);
            v.push(&mut l.w3);
        }
        v.push(&mut self.rms_final_weight);
        v.push(&mut self.output_proj);
        v
    }
}

/// Mutable parameter tensors in the SAME ORDER as `Grads::tensors`.
pub fn param_tensors_mut(w: &mut TransformerWeights) -> Vec<&mut Vec<f32>> {
    let mut v: Vec<&mut Vec<f32>> = Vec::with_capacity(w.layers.len() * 9 + 3);
    v.push(&mut w.token_embeddings);
    for l in w.layers.iter_mut() {
        v.push(&mut l.rms1_weight);
        v.push(&mut l.rms2_weight);
        v.push(&mut l.wq);
        v.push(&mut l.wk);
        v.push(&mut l.wv);
        v.push(&mut l.wo);
        v.push(&mut l.w1);
        v.push(&mut l.w2);
        v.push(&mut l.w3);
    }
    v.push(&mut w.rms_final_weight);
    v.push(&mut w.output_proj);
    v
}

// ── RMSNorm + RoPE primitives (forward and reverse) ──────────────────────────

fn rms_forward(x: &[f32], weight: &[f32]) -> (Vec<f32>, f32) {
    let n = x.len();
    let mut sq = 0.0f32;
    for &v in x {
        sq += v * v;
    }
    let inv = 1.0 / (sq / n as f32 + 1e-6).sqrt();
    let y = x.iter().zip(weight.iter()).map(|(&v, &w)| v * inv * w).collect();
    (y, inv)
}

/// Reverse of `rms_forward`. Accumulates into `dw` and returns dL/dx.
fn rms_backward(x: &[f32], weight: &[f32], y: &[f32], dy: &[f32], dw: &mut [f32]) -> Vec<f32> {
    let n = x.len();
    let mut sq = 0.0f32;
    for &v in x {
        sq += v * v;
    }
    let inv = 1.0 / (sq / n as f32 + 1e-6).sqrt();
    let c: f32 = dy.iter().zip(y.iter()).map(|(&a, &b)| a * b).sum();
    let mut dx = vec![0.0f32; n];
    for j in 0..n {
        dw[j] += dy[j] * x[j] * inv;
        dx[j] = inv * weight[j] * dy[j] - c * inv * inv * x[j] / n as f32;
    }
    dx
}

// ── Phase Eta: zero-alloc norm + SIMD attention primitives ───────────────────
//
// Same lesson as the Zeta GEMMs: standalone functions with slice parameters give
// the optimizer `noalias`, so these stride-1 loops vectorize. `*_into` variants
// write into caller buffers, which removes the per-row `Vec` the old helpers
// allocated (and the copy that followed it).

/// `out = rms_norm(x) · weight`, into a caller buffer. Returns inv-rms.
fn rms_norm_into(x: &[f32], weight: &[f32], out: &mut [f32]) -> f32 {
    let n = x.len();
    let mut sq = 0.0f32;
    for &v in x {
        sq += v * v;
    }
    let inv = 1.0 / (sq / n as f32 + 1e-6).sqrt();
    for j in 0..n {
        out[j] = x[j] * inv * weight[j];
    }
    inv
}

/// Reverse of `rms_norm_into`, ACCUMULATING dL/dx into `dx` and dL/dw into `dw`.
fn rms_backward_into(
    x: &[f32],
    weight: &[f32],
    y: &[f32],
    dy: &[f32],
    dw: &mut [f32],
    dx: &mut [f32],
) {
    let n = x.len();
    let mut sq = 0.0f32;
    for &v in x {
        sq += v * v;
    }
    let inv = 1.0 / (sq / n as f32 + 1e-6).sqrt();
    let mut c = 0.0f32;
    for j in 0..n {
        c += dy[j] * y[j];
    }
    for j in 0..n {
        dw[j] += dy[j] * x[j] * inv;
        dx[j] += inv * weight[j] * dy[j] - c * inv * inv * x[j] / n as f32;
    }
}

/// `y[i] += a · x[i]` — the SIMD "axpy" used by the attention accumulation.
fn axpy_into(y: &mut [f32], x: &[f32], a: f32) {
    for i in 0..y.len() {
        y[i] += a * x[i];
    }
}

/// Packed dot product of two equal-length slices (stride-1 ⇒ vectorizes).
fn dot_slice(a: &[f32], b: &[f32]) -> f32 {
    let mut s = 0.0f32;
    for i in 0..a.len() {
        s += a[i] * b[i];
    }
    s
}

fn rope_apply(v: &mut [f32], pos: usize, head_dim: usize) {
    let half = head_dim / 2;
    for i in 0..half {
        let freq = 1.0 / 10000f32.powf(2.0 * i as f32 / head_dim as f32);
        let (sin, cos) = (pos as f32 * freq).sin_cos();
        let a = v[i];
        let b = v[i + half];
        v[i] = a * cos - b * sin;
        v[i + half] = a * sin + b * cos;
    }
}

/// Reverse of `rope_apply`, applied in place to the gradient.
fn rope_backward(dv: &mut [f32], pos: usize, head_dim: usize) {
    let half = head_dim / 2;
    for i in 0..half {
        let freq = 1.0 / 10000f32.powf(2.0 * i as f32 / head_dim as f32);
        let (sin, cos) = (pos as f32 * freq).sin_cos();
        let da = dv[i] * cos + dv[i + half] * sin;
        let db = -dv[i] * sin + dv[i + half] * cos;
        dv[i] = da;
        dv[i + half] = db;
    }
}

// ── Phase Theta: branch-free transcendental core ─────────────────────────────
//
// `f32::exp()` is a libm CALL: scalar, ~20-40 cycles, and immune to
// auto-vectorization. Softmax and SiLU run it millions of times per step, so it
// was the last scalar bottleneck (measurements: 3.09 GF/s end-to-end against
// 11.3 GF/s for the GEMMs).
//
// `exp2_f32` computes 2^x with a degree-5 minimax polynomial on the fractional
// part and bit-exact power-of-two scaling for the integer part. It is pure
// arithmetic — no branches, no tables, no libm — so it vectorizes across lanes.
// Max relative error ≈ 2e-6, i.e. the same order as libm's own f32 rounding, so
// the numerics barely move while the instruction count collapses.

/// 2^x for x ∈ [-126, 127]. Accurate to ~2e-6 relative.
fn exp2_f32(x: f32) -> f32 {
    let x = x.clamp(-126.0, 127.0);
    let n = (x + 0.5).floor();
    let f = x - n; // f ∈ [-0.5, 0.5]
    // Taylor coefficients of 2^f, i.e. (ln2)^k / k!.
    let p = 1.0
        + f * (0.693_147_2
            + f * (0.240_226_5 + f * (0.055_504_11 + f * (0.009_618_129 + f * 0.001_333_355_8))));
    let scale = f32::from_bits((((n as i32) + 127) as u32) << 23);
    p * scale
}

/// exp(x) = 2^(x·log2 e) — the SIMD-friendly replacement for `f32::exp`.
#[inline]
fn fast_exp(x: f32) -> f32 {
    exp2_f32(x * 1.442_695_0)
}

/// `v[i] = exp(v[i] - shift)` over a slice (the softmax numerator pass).
fn exp_shift_in_place(v: &mut [f32], shift: f32) {
    for x in v.iter_mut() {
        *x = fast_exp(*x - shift);
    }
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + fast_exp(-x))
}

#[inline]
fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

/// `out = silu(g) · u`, fused into one pass over the slice (Phase Theta: fuses
/// the activation with the write, so the buffer is touched once).
fn silu_mul_into(g: &[f32], u: &[f32], out: &mut [f32]) {
    for i in 0..out.len() {
        let gi = g[i];
        out[i] = gi * sigmoid(gi) * u[i];
    }
}

/// Derivative of SiLU: sig(x) * (1 + x * (1 - sig(x))).
fn silu_grad(x: f32) -> f32 {
    let s = sigmoid(x);
    s * (1.0 + x * (1.0 - s))
}

// ── Phase Zeta: standalone GEMM kernels ──────────────────────────────────────
//
// WHY THESE ARE SEPARATE FUNCTIONS
// --------------------------------
// These live in their own functions taking slice parameters, so the optimizer
// gets `noalias` on every buffer and can AUTO-VECTORIZE the inner loop. Phase
// Epsilon proved the point the hard way: the same math *inlined* into the caller
// stays scalar (1.3 GF/s) while the standalone form runs at ~8 GF/s. The inner
// (`j`) loop is stride-1 in BOTH the weight row and the output row, which is what
// keeps the SIMD units fed.

/// `y[i][j] += Σ_l x[i][l] · w[l][j]`  (x: rows×inn, w: inn×out row-major, y: rows×out).
fn matmul_acc(x: &[f32], w: &[f32], y: &mut [f32], rows: usize, inn: usize, out: usize) {
    // Phase Gamma: y rows are DISJOINT across i, so this spreads across workers
    // with no reduction at all and stays bit-identical. Below the threshold the
    // original sequential loop runs verbatim, preserving its auto-vectorization.
    if !super::parallel::worth_parallel(rows) {
        for i in 0..rows {
            let xr = &x[i * inn..i * inn + inn];
            let yr = &mut y[i * out..i * out + out];
            for l in 0..inn {
                let xv = xr[l];
                let wr = &w[l * out..l * out + out];
                for j in 0..out {
                    yr[j] += xv * wr[j];
                }
            }
        }
        return;
    }
    super::parallel::par_rows_mut(rows, out, y, |lo, hi, ychunk| {
        for i in lo..hi {
            let xr = &x[i * inn..i * inn + inn];
            let yr = &mut ychunk[(i - lo) * out..(i - lo) * out + out];
            for l in 0..inn {
                let xv = xr[l];
                let wr = &w[l * out..l * out + out];
                for j in 0..out {
                    yr[j] += xv * wr[j];
                }
            }
        }
    });
}

/// `w[l][j] += Σ_i x[i][l] · dy[i][j]`  (weight-gradient outer product).
fn matmul_wgrad(x: &[f32], dy: &[f32], w: &mut [f32], rows: usize, inn: usize, out: usize) {
    // Phase Gamma: this kernel ACCUMULATES over `i`, so every i touches every
    // `w[l]` — splitting by i would race, and a "fixed order reduction" over
    // partial sums would still change the bits (a partial sum is not the same
    // float as a running sum). Split by `l` instead: each worker owns whole
    // `w[l]` rows AND the `Σ_i` still runs in the original order 0, 1, 2, …, so
    // the result is bit-identical with nothing to reduce. The strided
    // `x[i * inn + l]` read is amortised over the full `out`-wide inner loop.
    if !super::parallel::worth_parallel(inn) {
        for i in 0..rows {
            let xr = &x[i * inn..i * inn + inn];
            let dyr = &dy[i * out..i * out + out];
            for l in 0..inn {
                let xv = xr[l];
                let wr = &mut w[l * out..l * out + out];
                for j in 0..out {
                    wr[j] += xv * dyr[j];
                }
            }
        }
        return;
    }
    super::parallel::par_rows_mut(inn, out, w, |lo, hi, wchunk| {
        for l in lo..hi {
            let wr = &mut wchunk[(l - lo) * out..(l - lo) * out + out];
            for i in 0..rows {
                let xv = x[i * inn + l];
                let dyr = &dy[i * out..i * out + out];
                for j in 0..out {
                    wr[j] += xv * dyr[j];
                }
            }
        }
    });
}

/// `dx[i][l] += Σ_j dy[i][j] · w[l][j]`  (x-gradient = dy · Wᵀ; the inner dot is
/// stride-1 in both operands so it vectorizes as a packed reduction).
fn matmul_xgrad(dy: &[f32], w: &[f32], dx: &mut [f32], rows: usize, out: usize, inn: usize) {
    // Phase Gamma: dx rows are DISJOINT across i, so this spreads with no
    // reduction and stays bit-identical to the sequential loop.
    if !super::parallel::worth_parallel(rows) {
        for i in 0..rows {
            let dyr = &dy[i * out..i * out + out];
            let dxr = &mut dx[i * inn..i * inn + inn];
            for l in 0..inn {
                let wr = &w[l * out..l * out + out];
                let mut acc = 0.0f32;
                for j in 0..out {
                    acc += dyr[j] * wr[j];
                }
                dxr[l] += acc;
            }
        }
        return;
    }
    super::parallel::par_rows_mut(rows, inn, dx, |lo, hi, dxchunk| {
        for i in lo..hi {
            let dyr = &dy[i * out..i * out + out];
            let dxr = &mut dxchunk[(i - lo) * inn..(i - lo) * inn + inn];
            for l in 0..inn {
                let wr = &w[l * out..l * out + out];
                let mut acc = 0.0f32;
                for j in 0..out {
                    acc += dyr[j] * wr[j];
                }
                dxr[l] += acc;
            }
        }
    });
}

// ── Phase Gamma — GFLOPs report ──────────────────────────────────────────────

#[cfg(test)]
mod phase_gamma_report {
    use super::*;
    use crate::train::parallel as par;
    use std::time::Instant;

    /// One multiply-accumulate = 2 FLOPs.
    fn gflops(it: Instant, macs: u64, iters: u32) -> f64 {
        (2.0 * macs as f64 * iters as f64) / it.elapsed().as_secs_f64() / 1e9
    }

    /// `speedup` is only meaningful if the output did not change.
    fn verdict(identical: bool, splits: bool) -> String {
        if !identical {
            return "MISMATCH - NOT PARALLEL-SAFE".to_string();
        }
        if splits {
            "bit-identical / parallel".to_string()
        } else {
            "bit-identical / sequential (below threshold)".to_string()
        }
    }

    /// Phase Gamma Priority 1 - the proof of power.
    ///
    /// Runs every GEMM kernel at 1 thread and at N threads IN THE SAME PROCESS and
    /// prints baseline, scaled number, and speedup. Each kernel is also run from an
    /// identical zeroed start at both thread counts and compared bit-for-bit, so the
    /// report doubles as a determinism gate: a kernel only earns a speedup column
    /// if its output is provably unchanged.
    ///
    ///     cargo test --release -- --ignored --nocapture phase_gamma_gflops_report
    #[test]
    #[ignore = "Phase Gamma GFLOPs report - needs --release --nocapture"]
    fn phase_gamma_gflops_report() {
        let n = std::thread::available_parallelism()
            .map(|v| v.get())
            .unwrap_or(1);

        println!("\n=== PHASE GAMMA - GFLOPs REPORT ===");
        println!(" logical cores ................. {n}");
        println!(" parallel row threshold ........ {}", par::PARALLEL_MIN_ROWS);
        println!(
            "\n {:<24} {:<20} {:>10} {:>10} {:>8}   {}",
            "kernel", "shape", "1 thr", "N thr", "speedup", "verdict"
        );
        println!(" {}", "-".repeat(96));

        let mut all_identical = true;

        /// Measures one kernel at 1 thread and at N threads: correctness from an
        /// identical zeroed start at both, then timed runs for the GFLOPs columns.
        fn measure_case(
            n: usize,
            out: &mut [f32],
            macs: u64,
            iters: u32,
            mut run: impl FnMut(&mut [f32]),
        ) -> (f64, f64, bool) {
            // --- correctness: identical start, both thread counts -------------
            par::set_threads_for_bench(1);
            out.fill(0.0);
            run(out);
            let base: Vec<u32> = out.iter().map(|f| f.to_bits()).collect();

            par::set_threads_for_bench(n);
            out.fill(0.0);
            run(out);
            let now: Vec<u32> = out.iter().map(|f| f.to_bits()).collect();
            let identical = base == now;

            // --- throughput --------------------------------------------------
            par::set_threads_for_bench(1);
            out.fill(0.0);
            let t = Instant::now();
            for _ in 0..iters {
                run(out);
            }
            let g1 = gflops(t, macs, iters);

            par::set_threads_for_bench(n);
            out.fill(0.0);
            let t = Instant::now();
            for _ in 0..iters {
                run(out);
            }
            let g_n = gflops(t, macs, iters);

            (g1, g_n, identical)
        }

        fn row(name: &str, shape: String, g1: f64, g_n: f64, ok: bool, split: usize) {
            println!(
                " {:<24} {:<20} {:>9.2} {:>9.2} {:>7.2}x   {}",
                name,
                shape,
                g1,
                g_n,
                g_n / g1,
                verdict(ok, par::worth_parallel(split))
            );
        }

        // ── 1. matmul_acc — forward accumulation; splits on ROWS ──────────────
        {
            let (rows, inn, out) = (512usize, 512usize, 2048usize);
            let x = vec![0.5f32; rows * inn];
            let w = vec![0.25f32; inn * out];
            let mut y = vec![0.0f32; rows * out];
            let (g1, g_n, ok) =
                measure_case(n, &mut y, (rows * inn * out) as u64, 8, |buf| {
                    matmul_acc(&x, &w, buf, rows, inn, out)
                });
            all_identical &= ok;
            row(
                "matmul_acc (FFN up)",
                format!("{rows}x{inn}x{out}"),
                g1,
                g_n,
                ok,
                rows,
            );
        }

        // ── 2. matmul_wgrad — weight gradient; splits on INN, never on i ──────
        // This is the trap kernel: every i touches every w[l], so splitting on i
        // would race AND moving the Σ_i order would move the float bits.
        {
            let (rows, inn, out) = (512usize, 512usize, 2048usize);
            let x = vec![0.5f32; rows * inn];
            let dy = vec![0.002f32; rows * out];
            let mut g = vec![0.0f32; inn * out];
            let (g1, g_n, ok) =
                measure_case(n, &mut g, (rows * inn * out) as u64, 8, |buf| {
                    matmul_wgrad(&x, &dy, buf, rows, inn, out)
                });
            all_identical &= ok;
            row(
                "matmul_wgrad (w grad)",
                format!("{rows}x{inn}x{out}"),
                g1,
                g_n,
                ok,
                inn,
            );
        }

        // ── 3. matmul_xgrad — activation gradient; splits on ROWS ─────────────
        {
            let (rows, out, inn) = (512usize, 2048usize, 512usize);
            let dy = vec![0.002f32; rows * out];
            let w = vec![0.25f32; inn * out];
            let mut dx = vec![0.0f32; rows * inn];
            let (g1, g_n, ok) =
                measure_case(n, &mut dx, (rows * inn * out) as u64, 8, |buf| {
                    matmul_xgrad(&dy, &w, buf, rows, out, inn)
                });
            all_identical &= ok;
            row(
                "matmul_xgrad (x grad)",
                format!("{rows}x{inn}x{out}"),
                g1,
                g_n,
                ok,
                rows,
            );
        }

        // ── 4. head logits — deliberately BELOW the threshold ─────────────────
        // A single example is only `s = 64` rows, under PARALLEL_MIN_ROWS. This row
        // proves the threshold is doing its job: the sequential fast path runs here
        // instead of paying thread overhead for 64 rows.
        {
            let (rows, inn, out) = (64usize, 512usize, 50_000usize);
            let x = vec![0.5f32; rows * inn];
            let w = vec![0.25f32; inn * out];
            let mut y = vec![0.0f32; rows * out];
            let (g1, g_n, ok) =
                measure_case(n, &mut y, (rows * inn * out) as u64, 4, |buf| {
                    matmul_acc(&x, &w, buf, rows, inn, out)
                });
            all_identical &= ok;
            row(
                "matmul_acc (head, 1 ex)",
                format!("{rows}x{inn}x{out}"),
                g1,
                g_n,
                ok,
                rows,
            );
        }

        // Restore normal threading so no other test inherits the override.
        par::set_threads_for_bench(0);

        println!(" {}", "-".repeat(96));
        println!(
            " bit-identity across thread counts ..... {}",
            if all_identical { "IDENTICAL" } else { "MISMATCH" }
        );
        println!(
            " NOTE  These are standalone GEMMs. The engine's end-to-end ceiling is\n\
             \x20      `cargo test --release -- --ignored --nocapture benchmark_throughput`.\n"
        );

        assert!(
            all_identical,
            "Phase Gamma FAILED: a kernel produced different bits at N threads than at 1"
        );
    }
}

// ── Activations stored for the reverse pass ──────────────────────────────────

/// Per-layer activations retained for the reverse pass.
///
/// Phase Alpha (the artery plumbing): this struct IS the activation pool's
/// forward storage — `ActPool.layers` is a `Vec<LayerTrace>`. One type, one
/// source of truth, so the forward pass writes into preallocated memory instead
/// of building a fresh trace per segment.
pub(crate) struct LayerTrace {
    pub(crate) x_in: Vec<f32>, // S*d  residual input
    pub(crate) n1: Vec<f32>,   // S*d  rms1(x_in)
    pub(crate) q: Vec<f32>,    // S*d  post-RoPE queries
    pub(crate) k: Vec<f32>,    // S*d  post-RoPE keys
    pub(crate) v: Vec<f32>,    // S*d  values
    pub(crate) attn: Vec<f32>, // S*d  attention output (pre-Wo)
    pub(crate) xm: Vec<f32>,   // S*d  x_in + attn@Wo
    pub(crate) n2: Vec<f32>,   // S*d  rms2(xm)
    pub(crate) g: Vec<f32>,    // S*h  pre-activation gate
    pub(crate) u: Vec<f32>,    // S*h  up projection
    pub(crate) gate: Vec<f32>, // S*h  silu(g)*u
}

impl LayerTrace {
    /// An empty trace. Cheap — `Vec::new()` does not allocate.
    pub(crate) fn empty() -> Self {
        Self {
            x_in: Vec::new(),
            n1: Vec::new(),
            q: Vec::new(),
            k: Vec::new(),
            v: Vec::new(),
            attn: Vec::new(),
            xm: Vec::new(),
            n2: Vec::new(),
            g: Vec::new(),
            u: Vec::new(),
            gate: Vec::new(),
        }
    }

    /// Grow every buffer to at least `(s, d, h)`. A NO-OP once warm — which is
    /// what makes the training loop allocation-free after the first segment.
    pub(crate) fn ensure_shape(&mut self, s: usize, d: usize, h: usize) {
        let sd = s * d;
        let sh = s * h;
        for b in [
            &mut self.x_in,
            &mut self.n1,
            &mut self.q,
            &mut self.k,
            &mut self.v,
            &mut self.attn,
            &mut self.xm,
            &mut self.n2,
        ] {
            if b.len() < sd {
                b.resize(sd, 0.0);
            }
        }
        for b in [&mut self.g, &mut self.u, &mut self.gate] {
            if b.len() < sh {
                b.resize(sh, 0.0);
            }
        }
    }

    /// Hand the buffers OUT as a fresh `LayerTrace` (leaving empty `Vec`s behind —
    /// `mem::take` does not allocate). The forward pass then uses them as ordinary
    /// owned locals, so **its body does not change**, and `put_back` recycles the
    /// memory for the next segment. Zero allocation after the first call.
    pub(crate) fn take_buffers(&mut self) -> Self {
        Self {
            x_in: std::mem::take(&mut self.x_in),
            n1: std::mem::take(&mut self.n1),
            q: std::mem::take(&mut self.q),
            k: std::mem::take(&mut self.k),
            v: std::mem::take(&mut self.v),
            attn: std::mem::take(&mut self.attn),
            xm: std::mem::take(&mut self.xm),
            n2: std::mem::take(&mut self.n2),
            g: std::mem::take(&mut self.g),
            u: std::mem::take(&mut self.u),
            gate: std::mem::take(&mut self.gate),
        }
    }

    /// Return buffers handed out by [`LayerTrace::take_buffers`].
    pub(crate) fn put_back(&mut self, t: Self) {
        self.x_in = t.x_in;
        self.n1 = t.n1;
        self.q = t.q;
        self.k = t.k;
        self.v = t.v;
        self.attn = t.attn;
        self.xm = t.xm;
        self.n2 = t.n2;
        self.g = t.g;
        self.u = t.u;
        self.gate = t.gate;
    }
}

#[cfg(test)]
mod trace_recycle_tests {
    use super::*;

    /// The recycle contract: after one warm-up, `ensure_shape` + take/put_back
    /// must never reallocate — for ANY number of segments.
    #[test]
    fn trace_buffers_recycle_without_reallocating() {
        let (s, d, h) = (16usize, 8usize, 12usize);
        let mut tr = LayerTrace::empty();

        // Warm-up: this call is allowed to allocate.
        tr.ensure_shape(s, d, h);
        let caps = (
            tr.n1.capacity(),
            tr.q.capacity(),
            tr.gate.capacity(),
            tr.n1.as_ptr() as usize,
        );

        for _ in 0..1_000 {
            tr.ensure_shape(s, d, h); // must be a no-op
            let mut out = tr.take_buffers();
            assert_eq!(out.n1.len(), s * d);
            assert_eq!(out.gate.len(), s * h);
            out.n1[0] = 1.0; // exercise it like a forward pass would
            tr.put_back(out);
        }

        assert_eq!(tr.n1.capacity(), caps.0, "n1 must not reallocate");
        assert_eq!(tr.q.capacity(), caps.1, "q must not reallocate");
        assert_eq!(tr.gate.capacity(), caps.2, "gate must not reallocate");
        assert_eq!(tr.n1.as_ptr() as usize, caps.3, "buffers must not move");
    }

    /// `take_buffers` leaves the source EMPTY (not freed, not aliased), so the
    /// pool slot is always safe to reuse.
    #[test]
    fn take_buffers_empties_the_source() {
        let mut tr = LayerTrace::empty();
        tr.ensure_shape(4, 4, 4);
        let out = tr.take_buffers();
        assert_eq!(out.n1.len(), 16);
        assert!(tr.n1.is_empty(), "the source slot must be emptied");
        assert!(tr.gate.is_empty());
    }
}

/// Shared forward kernel. Runs the transformer forward exactly once and returns
/// the next-token cross-entropy loss at the final position plus the final residual
/// `x` for EVERY position (S*d).
///
/// Phase Alpha (c1): per-layer activations are NOT allocated here. They are handed
/// in by the caller as `traces`, borrowed with [`LayerTrace::take_buffers`] and
/// returned with [`LayerTrace::put_back`], so after the first call the layer loop
/// performs **zero allocations**. Sizing `traces` to `w.layers.len()` is the
/// caller's only obligation; this function does it automatically on first use.
///
/// This is the single source of truth for the forward math; `forward_loss_only`
/// (evaluation), `forward_loss_grads` (single-position training) and
/// `forward_loss_grads_segmented` (Phase Delta: all-position training) all call
/// it, which is what guarantees their losses share one definition.
fn forward_core(
    w: &TransformerWeights,
    context: &[usize],
    target: usize,
    traces: &mut Vec<LayerTrace>,
) -> (f32, Vec<f32>) {
    let cfg = &w.config;
    let d = cfg.embed_dim;
    let h = cfg.hidden_dim;
    let nh = cfg.num_heads;
    let hd = cfg.head_dim;
    let v = cfg.vocab_size;
    let s = context.len().min(cfg.seq_len);
    if s == 0 {
        return (0.0, Vec::new());
    }
    let inv_sqrt_hd = 1.0 / (hd as f32).sqrt();

    // ── Embedding lookup ──
    let mut x = vec![0.0f32; s * d];
    for i in 0..s {
        let t = context[i].min(v - 1);
        x[i * d..(i + 1) * d].copy_from_slice(&w.token_embeddings[t * d..(t + 1) * d]);
    }

    // Phase Alpha (c1): the trace Vec is now CALLER-OWNED storage, recycled across
    // segments. Warm it once here; after that the buffers are handed out and back
    // with `mem::take`, so the loop below allocates nothing.
    while traces.len() < w.layers.len() {
        traces.push(LayerTrace::empty());
    }
    let mut sc = vec![0.0f32; s]; // hoisted: depends only on `s`

    for (li, layer) in w.layers.iter().enumerate() {
        traces[li].ensure_shape(s, d, h);
        // Hand the buffers out as ordinary owned locals. `clear()` keeps capacity,
        // so the `resize` that follows zero-fills IN PLACE and never reaches the
        // allocator — the arithmetic below is byte-for-byte identical to before.
        let LayerTrace {
            mut x_in,
            mut n1,
            mut q,
            mut k,
            v: mut vv,
            mut attn,
            mut xm,
            mut n2,
            mut g,
            mut u,
            mut gate,
        } = traces[li].take_buffers();
        x_in.clone_from(&x); // was `x.clone()` — reuses the recycled buffer
        // RMSNorm 1  (Phase Eta: into-buffer; no per-row allocation).
        n1.clear();
        n1.resize(s * d, 0.0);
        for i in 0..s {
            rms_norm_into(&x[i * d..(i + 1) * d], &layer.rms1_weight, &mut n1[i * d..(i + 1) * d]);
        }
        // QKV + RoPE  (Phase Zeta: standalone vectorizable GEMMs).
        q.clear();
        q.resize(s * d, 0.0);
        k.clear();
        k.resize(s * d, 0.0);
        vv.clear();
        vv.resize(s * d, 0.0);
        matmul_acc(&n1, &layer.wq, &mut q, s, d, d);
        matmul_acc(&n1, &layer.wk, &mut k, s, d, d);
        matmul_acc(&n1, &layer.wv, &mut vv, s, d, d);
        for i in 0..s {
            for hh in 0..nh {
                let st = i * d + hh * hd;
                rope_apply(&mut q[st..st + hd], i, hd);
                rope_apply(&mut k[st..st + hd], i, hd);
            }
        }
        // Causal multi-head attention  (Phase Eta: SIMD dot + axpy, hoisted scratch).
        attn.clear();
        attn.resize(s * d, 0.0);
        for hh in 0..nh {
            let base = hh * hd;
            for i in 0..s {
                let qi = i * d + base;
                let mut mx = f32::NEG_INFINITY;
                for j in 0..=i {
                    let kj = j * d + base;
                    sc[j] = dot_slice(&q[qi..qi + hd], &k[kj..kj + hd]) * inv_sqrt_hd;
                    if sc[j] > mx {
                        mx = sc[j];
                    }
                }
                // Phase Theta: branch-free exp (was a libm call per key).
                exp_shift_in_place(&mut sc[..=i], mx);
                let sum: f32 = sc[..=i].iter().sum();
                for j in 0..=i {
                    sc[j] /= sum;
                }
                for j in 0..=i {
                    let kj = j * d + base;
                    axpy_into(&mut attn[qi..qi + hd], &vv[kj..kj + hd], sc[j]);
                }
            }
        }
        // Output projection + residual → xm  (Phase Zeta GEMM).
        xm.clone_from(&x_in);
        matmul_acc(&attn, &layer.wo, &mut xm, s, d, d);
        // RMSNorm 2  (Phase Eta: into-buffer).
        n2.clear();
        n2.resize(s * d, 0.0);
        for i in 0..s {
            rms_norm_into(&xm[i * d..(i + 1) * d], &layer.rms2_weight, &mut n2[i * d..(i + 1) * d]);
        }
        // SwiGLU FFN  (Phase Zeta GEMMs).
        g.clear();
        g.resize(s * h, 0.0);
        u.clear();
        u.resize(s * h, 0.0);
        matmul_acc(&n2, &layer.w1, &mut g, s, d, h);
        matmul_acc(&n2, &layer.w3, &mut u, s, d, h);
        gate.clear();
        gate.resize(s * h, 0.0);
        silu_mul_into(&g, &u, &mut gate);
        // Down projection + residual → layer output  (Phase Zeta GEMM).
        // Down projection + residual → layer output, accumulated IN PLACE into the
        // running residual `x` (whose previous value is already saved in `x_in`).
        // Equivalent to `x_out = xm.clone(); x_out += w2·gate; x = x_out` but with
        // no allocation at all.
        x.clone_from(&xm);
        matmul_acc(&gate, &layer.w2, &mut x, s, h, d);
        traces[li].put_back(LayerTrace { x_in, n1, q, k, v: vv, attn, xm, n2, g, u, gate });
    }

    // ── Final norm + logits + cross-entropy ──
    let last = (s - 1) * d;
    let (final_norm, _) = rms_forward(&x[last..last + d], &w.rms_final_weight);
    let mut logits = vec![0.0f32; v];
    for i in 0..v {
        let mut dot = 0.0f32;
        for j in 0..d {
            dot += final_norm[j] * w.output_proj[i * d + j];
        }
        logits[i] = dot;
    }
    let tgt = target.min(v - 1);
    let mx = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f32;
    for &l in &logits {
        sum += fast_exp(l - mx);
    }
    let logsumexp = mx + sum.ln();
    let loss = logsumexp - logits[tgt];
    (loss, x)
}

/// Forward pass for EVALUATION: returns only the scalar loss.
///
/// Unlike `forward_loss_grads`, this allocates no `Grads` (a fresh ~192 MB
/// zeroed buffer for the production 10-layer model) and retains no layer
/// activations, so it is dramatically cheaper per example.
pub fn forward_loss_only(w: &TransformerWeights, context: &[usize], target: usize) -> f32 {
    // Eval path: a throwaway recycle vec. (`forward_loss_only_pooled` is the
    // Phase Alpha eval refactor that reuses one pool across a whole request.)
    let mut traces: Vec<LayerTrace> = Vec::new();
    forward_core(w, context, target, &mut traces).0
}

/// Forward pass that stores activations, plus loss-gradient at the output.
///
/// `context` is the input token sequence; `target` is the next token to predict
/// (next-token objective, *not* leaky: the target is never in the context).
pub fn forward_loss_grads(
    w: &TransformerWeights,
    context: &[usize],
    target: usize,
) -> (f32, Grads) {
    let mut grads = Grads::zeros_like(w);
    let mut traces: Vec<LayerTrace> = Vec::new();
    // Convenience wrapper: it already owned a fresh `traces`, so it owns a fresh
    // `BwdScratch` and `HeadScratch` too. Batching callers should hoist all three
    // out of their loop.
    let mut scratch = BwdScratch::new();
    let mut head = HeadScratch::new();
    let loss = forward_loss_grads_into(
        w,
        context,
        target,
        &mut grads,
        &mut traces,
        &mut scratch,
        &mut head,
    );
    (loss, grads)
}

/// Phase Theta: like [`forward_loss_grads`] but ACCUMULATING into a caller-owned
/// `Grads` and never allocating one. The training loop allocates a SINGLE gradient
/// buffer per step; every example adds into it — zero `Grads::zeros_like` calls
/// inside the loop.
///
/// Phase Alpha (c5): `traces` is caller-owned too, so the per-layer activation
/// buffers are allocated ONCE per batch instead of once per example. The trainer
/// holds one `Vec<LayerTrace>` for the whole batch and `put_back`s every entry,
/// so examples 2..N reuse example 1's heap blocks at identical shapes.
pub fn forward_loss_grads_into(
    w: &TransformerWeights,
    context: &[usize],
    target: usize,
    grads: &mut Grads,
    traces: &mut Vec<LayerTrace>,
    scratch: &mut BwdScratch,
    head: &mut HeadScratch,
) -> f32 {
    let cfg = &w.config;
    let d = cfg.embed_dim;
    let h = cfg.hidden_dim;
    let nh = cfg.num_heads;
    let hd = cfg.head_dim;
    let v = cfg.vocab_size;
    // NO `traces.clear()`: clearing would DROP every recycled `LayerTrace`,
    // freeing the heap blocks this change exists to keep. `forward_core` grows the
    // vec only while it is short and `put_back`s each entry, so a reused vec is
    // already at the right length and capacity and the loop allocates nothing.
    let (loss, x) = forward_core(w, context, target, traces);
    // Phase Theta: bail BEFORE the reverse pass when the forward blew up, so a
    // non-finite example contributes NO gradient to the shared batch buffer —
    // exactly the skip the allocating version performed, with no allocation.
    if !loss.is_finite() {
        return loss;
    }
    let s = context.len().min(cfg.seq_len);
    let inv_sqrt_hd = 1.0 / (hd as f32).sqrt();
    let last = (s - 1) * d;
    let (final_norm, _) = rms_forward(&x[last..last + d], &w.rms_final_weight);
    // Recompute logits purely to build dlogits; the loss itself came from
    // forward_core and this path stays numerically identical to it.
    //
    // Foundation #5: BOTH buffers are VOCAB-sized (v = 50,000 -> 200 KB each) and
    // come from the caller's `HeadScratch`, so this is zero heap traffic after the
    // first example of a batch. `head` and `scratch` are SEPARATE objects precisely
    // so `dlogits` (borrowed from `head`) and `&mut scratch` can both be live
    // across the `backward` call below — the compiler rejects that from ONE struct.
    let (logits, dlogits) = head.ensure(v);
    for i in 0..v {
        let mut dot = 0.0f32;
        for j in 0..d {
            dot += final_norm[j] * w.output_proj[i * d + j];
        }
        logits[i] = dot;
    }
    let mx = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f32;
    for &l in logits.iter() {
        sum += fast_exp(l - mx);
    }
    let logsumexp = mx + sum.ln();
    let tgt = target.min(v - 1);
    // dL/dlogits = softmax(logits) - onehot(target)
    for i in 0..v {
        dlogits[i] = fast_exp(logits[i] - logsumexp);
    }
    dlogits[tgt] -= 1.0;

    backward(
        w,
        context,
        traces,
        &x,
        s,
        d,
        h,
        nh,
        hd,
        v,
        inv_sqrt_hd,
        &final_norm,
        dlogits,
        scratch,
        grads,
    );
    loss
}

/// logits = W_out · rms_final(x_pos)  (helper shared by the segmented path).
fn logits_at(w: &TransformerWeights, x_pos: &[f32], d: usize, v: usize) -> Vec<f32> {
    let (final_norm, _) = rms_forward(x_pos, &w.rms_final_weight);
    let mut logits = vec![0.0f32; v];
    for i in 0..v {
        let mut acc = 0.0f32;
        let off = i * d;
        for j in 0..d {
            acc += final_norm[j] * w.output_proj[off + j];
        }
        logits[i] = acc;
    }
    logits
}

/// Cross-entropy of `logits` against `tgt` (no gradient).
fn ce_loss(logits: &[f32], tgt: usize) -> f32 {
    let mx = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f32;
    for &l in logits {
        sum += fast_exp(l - mx);
    }
    (mx + sum.ln()) - logits[tgt]
}

/// Phase Delta: mean next-token cross-entropy over EVERY prediction position of a
/// contiguous segment, WITHOUT gradients.
///
/// For a segment `tokens[0..s]` this predicts `tokens[p+1]` from `tokens[0..=p]`
/// for every `p in 0..s-1` — the standard causal-LM objective. Sharing ONE
/// forward pass across all positions turns the old sliding-window O(N·W) work
/// into O(N): a token is only ever processed by the single segment that holds it.
pub fn forward_loss_only_segmented(w: &TransformerWeights, tokens: &[usize]) -> f32 {
    let cfg = &w.config;
    let d = cfg.embed_dim;
    let v = cfg.vocab_size;
    let s = tokens.len().min(cfg.seq_len);
    if s < 2 {
        return 0.0;
    }
    // `target` is irrelevant here; pass the last token so `forward_core` is uniform.
    let mut traces: Vec<LayerTrace> = Vec::new();
    let (_, x) = forward_core(w, tokens, tokens[s - 1], &mut traces);
    let mut loss_sum = 0.0f32;
    for p in 0..s - 1 {
        let logits = logits_at(w, &x[p * d..(p + 1) * d], d, v);
        loss_sum += ce_loss(&logits, tokens[p + 1].min(v - 1));
    }
    loss_sum / (s - 1) as f32
}

/// Phase Delta: all-position loss + gradients for one contiguous segment.
///
/// The loss is the mean over the `s-1` prediction positions; gradients are the
/// mean likewise (each position's dlogits is scaled by `1/(s-1)`). The reverse
/// pass reuses the exact per-position machinery of the legacy path
/// (`backward_body`); it is only *fed* a dL/dx seeded at EVERY position instead
/// of just the last one.
pub fn forward_loss_grads_segmented(w: &TransformerWeights, tokens: &[usize]) -> (f32, Grads) {
    let mut grads = Grads::zeros_like(w);
    let mut traces: Vec<LayerTrace> = Vec::new();
    // Convenience wrapper owns a fresh scratch, mirroring `forward_loss_grads`.
    let mut scratch = BwdScratch::new();
    let mut head = HeadScratch::new();
    let loss =
        forward_loss_grads_segmented_into(w, tokens, &mut grads, &mut traces, &mut scratch, &mut head);
    (loss, grads)
}

/// Phase Theta: like [`forward_loss_grads_segmented`] but ACCUMULATING into a
/// caller-owned `Grads`. The batch trainer allocates ONE `Grads` per step and
/// every segment adds into it, so a B-segment step performs 1 allocation instead
/// of B.
///
/// Phase Alpha (c6): `traces` is caller-owned here too. The trainer calls
/// `pool.ensure` ONCE per batch and passes the same `Vec<LayerTrace>` to every
/// segment — so a B-segment step goes from B × 11 layer-buffer allocations to 1,
/// with all shapes equal inside a bucket.
pub fn forward_loss_grads_segmented_into(
    w: &TransformerWeights,
    tokens: &[usize],
    grads: &mut Grads,
    traces: &mut Vec<LayerTrace>,
    scratch: &mut BwdScratch,
    head: &mut HeadScratch,
) -> f32 {
    let cfg = &w.config;
    let d = cfg.embed_dim;
    let h = cfg.hidden_dim;
    let nh = cfg.num_heads;
    let hd = cfg.head_dim;
    let v = cfg.vocab_size;
    let s = tokens.len().min(cfg.seq_len);
    if s < 2 {
        return 0.0;
    }
    let inv_sqrt_hd = 1.0 / (hd as f32).sqrt();
    let (_, x) = forward_core(w, tokens, tokens[s - 1], traces);

    let n = (s - 1) as f32;
    let mut loss_sum = 0.0f32;
    // Phase Alpha (c1b): accumulate dL/dx on the caller's scratch instead of a
    // fresh `vec![0.0f32; s * d]` per segment. `zeroed_dx` grows it if needed and
    // zeros it — the exact state the old allocation started in. The returned slice
    // is dropped immediately, so `scratch` stays free for the loop below and for
    // the reverse pass afterwards.
    scratch.zeroed_dx(w.layers.len(), s, d, h);
    // Foundation #5: BOTH head buffers are VOCAB-sized (v = 50,000 -> 200 KB each)
    // and now come from the caller's `HeadScratch`. `logits` used to be allocated
    // AND zeroed for EVERY one of the s-1 positions — roughly 12.6 MB of heap
    // traffic per segment — and `dlogits` once per segment. Both are filled in
    // place now; every element is overwritten before it is read, so the values are
    // bit-identical to the per-position allocations.
    let (logits, dlogits) = head.ensure(v);
    for p in 0..s - 1 {
        let xp = &x[p * d..(p + 1) * d];
        let (final_norm, _) = rms_forward(xp, &w.rms_final_weight);
        for i in 0..v {
            let mut acc = 0.0f32;
            let off = i * d;
            for j in 0..d {
                acc += final_norm[j] * w.output_proj[off + j];
            }
            logits[i] = acc;
        }
        let tgt = tokens[p + 1].min(v - 1);
        let mx = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let mut sum = 0.0f32;
        for &l in logits.iter() {
            sum += fast_exp(l - mx);
        }
        let logsumexp = mx + sum.ln();
        let loss_p = logsumexp - logits[tgt];
        // Phase Theta: a non-finite position contributes NO loss and NO gradient,
        // so it cannot poison the shared batch buffer.
        if !loss_p.is_finite() {
            continue;
        }
        loss_sum += loss_p;
        // dL/dlogits = softmax - onehot, scaled by 1/n so the update is an average.
        for i in 0..v {
            dlogits[i] = fast_exp(logits[i] - logsumexp) / n;
        }
        dlogits[tgt] -= 1.0 / n;
        let dxp = head_backward(w, xp, &final_norm, dlogits, grads);
        for j in 0..d {
            scratch.d_x[p * d + j] += dxp[j];
        }
    }
    backward_body(
        w,
        tokens,
        traces,
        s,
        d,
        h,
        nh,
        hd,
        inv_sqrt_hd,
        v,
        scratch,
        grads,
    );
    loss_sum / n
}

/// Output head + final RMSNorm for ONE position: accumulates `output_proj` and
/// `rms_final_weight` gradients and returns dL/dx for that position.
///
/// Shared by the legacy single-position path and the Phase Delta all-position
/// path so the head has exactly one definition.
fn head_backward(
    w: &TransformerWeights,
    x_pos: &[f32],
    final_norm: &[f32],
    dlogits: &[f32],
    grads: &mut Grads,
) -> Vec<f32> {
    let d = w.config.embed_dim;
    let v = w.config.vocab_size;
    // dW_out[i][j] += dlogits[i] * final_norm[j]
    for i in 0..v {
        let g = dlogits[i];
        if g == 0.0 {
            continue;
        }
        let off = i * d;
        for j in 0..d {
            grads.output_proj[off + j] += g * final_norm[j];
        }
    }
    // d_final_norm[j] = Σ_i dlogits[i] * W_out[i][j]
    let mut d_final_norm = vec![0.0f32; d];
    for j in 0..d {
        let mut acc = 0.0f32;
        for i in 0..v {
            acc += dlogits[i] * w.output_proj[i * d + j];
        }
        d_final_norm[j] = acc;
    }
    rms_backward(
        x_pos,
        &w.rms_final_weight,
        final_norm,
        &d_final_norm,
        &mut grads.rms_final_weight,
    )
}

/// Full reverse pass for the LEGACY single-prediction path.
///
/// Only the final position feeds the head, so `d_x` is non-zero only at `last`
/// before the shared body runs. Behaviour is bit-identical to the original.
#[allow(clippy::too_many_arguments)]
fn backward(
    w: &TransformerWeights,
    context: &[usize],
    traces: &[LayerTrace],
    x_final: &[f32],
    s: usize,
    d: usize,
    h: usize,
    nh: usize,
    hd: usize,
    v: usize,
    inv_sqrt_hd: f32,
    final_norm: &[f32],
    dlogits: &[f32],
    scratch: &mut BwdScratch,
    grads: &mut Grads,
) {
    let last = (s - 1) * d;
    let dx = head_backward(w, &x_final[last..last + d], final_norm, dlogits, grads);
    // Phase Alpha (c1b): the dL/dx accumulation buffer lives on the caller's
    // scratch, zeroed to reproduce the `vec![0.0f32; s * d]` it replaces. Scoped so
    // the borrow ends before `scratch` is handed to the reverse pass.
    {
        let d_x = scratch.zeroed_dx(w.layers.len(), s, d, h);
        d_x[last..last + d].copy_from_slice(&dx);
    }
    backward_body(w, context, traces, s, d, h, nh, hd, inv_sqrt_hd, v, scratch, grads);
}

/// Shared reverse pass from a pre-computed dL/dx over ALL positions.
///
/// Phase Alpha (c1b): every scratch buffer now comes from the caller-owned
/// `BwdScratch` instead of thirteen fresh allocations per layer. `ensure` grows
/// it once and is a no-op for the rest of the batch; each accumulating buffer is
/// re-zeroed to reproduce the `vec![0.0; …]` it replaces (`matmul_xgrad` does
/// `dx += …`, so zeroing is load-bearing); and the running dL/dx advances by an
/// O(1) `mem::swap` instead of by assignment. Net effect: a batch of B examples
/// goes from B × 13 × layers heap allocations in the reverse pass to 0.
#[allow(clippy::too_many_arguments)]
fn backward_body(
    w: &TransformerWeights,
    context: &[usize],
    traces: &[LayerTrace],
    s: usize,
    d: usize,
    h: usize,
    nh: usize,
    hd: usize,
    inv_sqrt_hd: f32,
    v: usize,
    scratch: &mut BwdScratch,
    grads: &mut Grads,
) {
    // Grow, then split into disjoint bindings so each buffer can be borrowed
    // independently inside the layer loop without fighting over `scratch`.
    scratch.ensure(w.layers.len(), s, d, h);
    let BwdScratch {
        layers: bwd,
        sc,
        d_a,
        d_x,
    } = scratch;
    let sd = s * d;
    let sh = s * h;

    // ── Layers, in reverse ──
    for li in (0..w.layers.len()).rev() {
        let layer = &w.layers[li];
        let tr = &traces[li];
        let lg = &mut grads.layers[li];
        let bd = &mut bwd[li];

        // x_out = xm + ff  →  d_xm = d_x (skip) and d_ff = d_x
        // (was `let mut d_xm = d_x.clone();` — a fresh S·D allocation per layer)
        bd.d_xm[..sd].copy_from_slice(&d_x[..sd]);

        // d_gate[i][l] = Σ_j d_ff[i][j] * W2[l*d+j]  (Phase Zeta xgrad).
        // `matmul_xgrad` accumulates, so the pooled buffer must start at zero —
        // exactly what the old `vec![0.0f32; s * h]` guaranteed.
        bd.d_gate[..sh].fill(0.0);
        matmul_xgrad(&d_x[..], &layer.w2, &mut bd.d_gate[..], s, d, h);
        // dW2[l*d+j] += gate[i][l] * d_ff[i][j]  (Phase Zeta wgrad).
        matmul_wgrad(&tr.gate, &d_x[..], &mut lg.w2, s, h, d);

        // gate = silu(g) * u
        for i in 0..s {
            for j in 0..h {
                let dg = bd.d_gate[i * h + j];
                let g = tr.g[i * h + j];
                bd.d_g[i * h + j] = dg * silu_grad(g) * tr.u[i * h + j];
                bd.d_u[i * h + j] = dg * silu(g);
            }
        }
        // g = n2@W1 ; u = n2@W3  (Phase Zeta wgrads).
        matmul_wgrad(&tr.n2, &bd.d_g[..], &mut lg.w1, s, d, h);
        matmul_wgrad(&tr.n2, &bd.d_u[..], &mut lg.w3, s, d, h);
        bd.d_n2[..sd].fill(0.0);
        matmul_xgrad(&bd.d_g[..], &layer.w1, &mut bd.d_n2[..], s, h, d);
        matmul_xgrad(&bd.d_u[..], &layer.w3, &mut bd.d_n2[..], s, h, d);
        // n2 = rms2(xm)  →  d_xm += d_rms2  (Phase Eta: into-buffer, zero-alloc).
        for i in 0..s {
            rms_backward_into(
                &tr.xm[i * d..(i + 1) * d],
                &layer.rms2_weight,
                &tr.n2[i * d..(i + 1) * d],
                &bd.d_n2[i * d..(i + 1) * d],
                &mut lg.rms2_weight,
                &mut bd.d_xm[i * d..(i + 1) * d],
            );
        }

        // xm = x_in + attn@Wo  (Phase Zeta xgrad + wgrad).
        bd.d_attn[..sd].fill(0.0);
        matmul_xgrad(&bd.d_xm[..], &layer.wo, &mut bd.d_attn[..], s, d, d);
        matmul_wgrad(&tr.attn, &bd.d_xm[..], &mut lg.wo, s, d, d);
        // Skip connection: the layer input feeds both norm1 and the skip.
        //
        // Phase Alpha (c1b): the old code did `let mut d_x_in = d_xm.clone();` right
        // here and accumulated the RMS1 gradient into that copy. `d_xm` is never
        // read again after the two Wo reads above, so the RMS1 term is accumulated
        // straight into it — bit-identical (the clone began as `d_xm` and
        // `rms_backward_into` only ever `+=`s), one S·D buffer saved, no clone.

        // ── Attention ──
        // `matmul_xgrad` accumulates, so each pooled buffer is re-zeroed exactly as
        // its `vec![0.0; s * d]` replacement was.
        bd.d_q[..sd].fill(0.0);
        bd.d_k[..sd].fill(0.0);
        bd.d_v[..sd].fill(0.0);
        // Phase Zeta: `sc`/`d_a` are shared scratch rows, now living on the
        // caller-owned `BwdScratch` and reused across every layer and head. Each is
        // written for all j in 0..=i BEFORE anything reads it, so neither needs
        // zeroing.
        // Borrow the four attention buffers ONCE as disjoint field paths of `bd`.
        // The head loop keeps its original local names this way, while the borrow
        // checker can still prove `d_q`/`d_k`/`d_v` (mut) never alias `d_attn`
        // (shared) — they are separate places inside the same `&mut BwdLayer`.
        let d_attn = &bd.d_attn[..];
        let d_q = &mut bd.d_q[..];
        let d_k = &mut bd.d_k[..];
        let d_v = &mut bd.d_v[..];
        for hh in 0..nh {
            let base = hh * hd;
            for i in 0..s {
                // recompute the softmax weights  (Phase Eta: SIMD dot + axpy)
                let qi = i * d + base;
                let mut mx = f32::NEG_INFINITY;
                for j in 0..=i {
                    let kj = j * d + base;
                    sc[j] = dot_slice(&tr.q[qi..qi + hd], &tr.k[kj..kj + hd]) * inv_sqrt_hd;
                    if sc[j] > mx {
                        mx = sc[j];
                    }
                }
                // Phase Theta: branch-free exp.
                exp_shift_in_place(&mut sc[..=i], mx);
                let sum: f32 = sc[..=i].iter().sum();
                for j in 0..=i {
                    sc[j] /= sum;
                }
                // dA[j] = dL/d(softmax_j)
                for j in 0..=i {
                    let kj = j * d + base;
                    d_a[j] = dot_slice(&d_attn[qi..qi + hd], &tr.v[kj..kj + hd]);
                }
                // accumulate d_v[j] += sc[j] · d_attn[i]
                for j in 0..=i {
                    let kj = j * d + base;
                    axpy_into(&mut d_v[kj..kj + hd], &d_attn[qi..qi + hd], sc[j]);
                }
                // softmax backward
                let mut dot_sum = 0.0f32;
                for j in 0..=i {
                    dot_sum += sc[j] * d_a[j];
                }
                for j in 0..=i {
                    let dsc = sc[j] * (d_a[j] - dot_sum) * inv_sqrt_hd;
                    let kj = j * d + base;
                    axpy_into(&mut d_q[qi..qi + hd], &tr.k[kj..kj + hd], dsc);
                    axpy_into(&mut d_k[kj..kj + hd], &tr.q[qi..qi + hd], dsc);
                }
            }
        }
        // RoPE backward
        for i in 0..s {
            for hh in 0..nh {
                let st = i * d + hh * hd;
                rope_backward(&mut d_q[st..st + hd], i, hd);
                rope_backward(&mut d_k[st..st + hd], i, hd);
            }
        }
        // q,k,v = n1 @ W{q,k,v}  (Phase Zeta wgrads).
        matmul_wgrad(&tr.n1, &*d_q, &mut lg.wq, s, d, d);
        matmul_wgrad(&tr.n1, &*d_k, &mut lg.wk, s, d, d);
        matmul_wgrad(&tr.n1, &*d_v, &mut lg.wv, s, d, d);
        bd.d_n1[..sd].fill(0.0);
        matmul_xgrad(&*d_q, &layer.wq, &mut bd.d_n1[..], s, d, d);
        matmul_xgrad(&*d_k, &layer.wk, &mut bd.d_n1[..], s, d, d);
        matmul_xgrad(&*d_v, &layer.wv, &mut bd.d_n1[..], s, d, d);
        // n1 = rms1(x_in)  (Phase Eta: into-buffer, zero-alloc).
        // Phase Alpha (c1b): accumulated into `d_xm`, which went dead the moment the
        // Wo x-grad was computed. This replaces the old `d_x_in` clone entirely.
        for i in 0..s {
            rms_backward_into(
                &tr.x_in[i * d..(i + 1) * d],
                &layer.rms1_weight,
                &tr.n1[i * d..(i + 1) * d],
                &bd.d_n1[i * d..(i + 1) * d],
                &mut lg.rms1_weight,
                &mut bd.d_xm[i * d..(i + 1) * d],
            );
        }
        // Advance the running dL/dx by SWAP instead of assignment: `d_x` takes this
        // layer's result while `bd.d_xm` takes the spent buffer, which the next
        // layer overwrites wholesale with `copy_from_slice`. O(1), zero allocations,
        // and both buffers are >= s*d after `ensure`, so `d_x` never comes back short.
        if d_x.len() == bd.d_xm.len() {
            std::mem::swap(&mut *d_x, &mut bd.d_xm);
        } else {
            d_x[..sd].copy_from_slice(&bd.d_xm[..sd]);
        }
    }

    // ── Token embeddings (scatter-add) ──
    for i in 0..s {
        let t = context[i].min(v - 1);
        for j in 0..d {
            grads.token_embeddings[t * d + j] += d_x[i * d + j];
        }
    }
}

#[cfg(test)]
mod fwd_tests {
    use super::*;
    use crate::neural_network::TransformerConfig;

    /// Tiny model so the tests run fast (matches `train::tests::tiny`).
    fn tiny() -> TransformerWeights {
        let cfg = TransformerConfig {
            vocab_size: 24,
            embed_dim: 8,
            hidden_dim: 16,
            seq_len: 8,
            num_layers: 1,
            num_heads: 2,
            head_dim: 4,
        };
        TransformerWeights::new(cfg)
    }

    /// LOSS IDENTITY PROOF (the whole point of Priority 1).
    ///
    /// The evaluation path must return the *exact* same scalar the training
    /// path computes. Because both call `forward_core`, the float operations
    /// are identical, so this asserts bit-for-bit equality (not a tolerance).
    #[test]
    fn loss_only_matches_loss_grads_bit_for_bit() {
        let w = tiny();
        let cases: Vec<(Vec<usize>, usize)> = vec![
            (vec![1, 2, 3, 4], 5),
            (vec![2, 4, 6], 8),
            (vec![9, 9, 9, 1, 2, 3], 3),
            (vec![5], 7),
        ];
        for (ctx, tgt) in cases {
            let only = forward_loss_only(&w, &ctx, tgt);
            let (grads_loss, _) = forward_loss_grads(&w, &ctx, tgt);
            assert_eq!(
                only.to_bits(),
                grads_loss.to_bits(),
                "loss mismatch for ctx={ctx:?} tgt={tgt}: only={only} grads={grads_loss}"
            );
            assert!(only.is_finite() && only > 0.0);
        }
    }

    /// c5/c6/c7 — the batch trainer now reuses ONE `Vec<LayerTrace>` for a whole
    /// batch instead of allocating per example. Reusing it must not change a
    /// single bit: a fresh vec per example and one shared vec must produce
    /// bit-identical losses AND bit-identical gradients. Otherwise the allocation
    /// win would have been bought with correctness.
    ///
    /// This is the property `traces.clear()` would have silently destroyed: a
    /// clear frees the recycled buffers, so the shared vec would have re-allocated
    /// on every example and this test would still pass — which is why the batch
    /// trainers deliberately do NOT clear.
    #[test]
    fn batch_reused_traces_are_bit_identical_to_fresh_ones() {
        fn vecs_eq(x: &[f32], y: &[f32]) -> bool {
            x.len() == y.len() && x.iter().zip(y).all(|(p, q)| p.to_bits() == q.to_bits())
        }
        fn grads_eq(a: &Grads, b: &Grads) -> bool {
            if !vecs_eq(&a.token_embeddings, &b.token_embeddings)
                || !vecs_eq(&a.rms_final_weight, &b.rms_final_weight)
                || !vecs_eq(&a.output_proj, &b.output_proj)
                || a.layers.len() != b.layers.len()
            {
                return false;
            }
            for (la, lb) in a.layers.iter().zip(&b.layers) {
                for (x, y) in [
                    (&la.rms1_weight[..], &lb.rms1_weight[..]),
                    (&la.rms2_weight[..], &lb.rms2_weight[..]),
                    (&la.wq[..], &lb.wq[..]),
                    (&la.wk[..], &lb.wk[..]),
                    (&la.wv[..], &lb.wv[..]),
                    (&la.wo[..], &lb.wo[..]),
                    (&la.w1[..], &lb.w1[..]),
                    (&la.w2[..], &lb.w2[..]),
                    (&la.w3[..], &lb.w3[..]),
                ] {
                    if !vecs_eq(x, y) {
                        return false;
                    }
                }
            }
            true
        }

        let w = tiny();
        let batch: Vec<(Vec<usize>, usize)> = vec![
            (vec![1, 2, 3, 4], 5),
            (vec![2, 4, 6], 8),
            (vec![9, 9, 9, 1, 2, 3], 3),
            (vec![1, 2], 7),
        ];

        // Reference: a brand-new `Vec<LayerTrace>` AND `BwdScratch` per example.
        let mut ref_losses = Vec::new();
        let mut ref_grads = Vec::new();
        for (ctx, tgt) in &batch {
            let mut g = Grads::zeros_like(&w);
            let l = forward_loss_grads_into(
                &w,
                ctx,
                *tgt,
                &mut g,
                &mut Vec::new(),
                &mut BwdScratch::new(),
                &mut HeadScratch::new(),
            );
            ref_losses.push(l);
            ref_grads.push(g);
        }

        // The batch path: ONE vec, ONE reverse-pass scratch and ONE head scratch,
        // never cleared, shared by every example — exactly what `train_batch` does.
        let mut shared: Vec<LayerTrace> = Vec::new();
        let mut shared_bwd = BwdScratch::new();
        let mut shared_head = HeadScratch::new();
        let mut got_losses = Vec::new();
        let mut got_grads = Vec::new();
        for (ctx, tgt) in &batch {
            let mut g = Grads::zeros_like(&w);
            let l = forward_loss_grads_into(
                &w,
                ctx,
                *tgt,
                &mut g,
                &mut shared,
                &mut shared_bwd,
                &mut shared_head,
            );
            got_losses.push(l);
            got_grads.push(g);
        }

        for (i, (a, b)) in ref_losses.iter().zip(&got_losses).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "example {i}: reusing the traces vec changed the loss ({a} vs {b})"
            );
        }
        for (i, (a, b)) in ref_grads.iter().zip(&got_grads).enumerate() {
            assert!(grads_eq(a, b), "example {i}: reusing the traces vec changed the gradients");
        }

        // The vec reached the layer count on the FIRST example and never grew again.
        assert_eq!(shared.len(), w.layers.len());
        assert!(w.layers.len() > 0);
    }

    /// Foundation #5: a batch sharing ONE `HeadScratch` must produce bit-identical
    /// loss and bit-identical gradients to a reference that hands every segment a
    /// brand-new one. This is the whole safety argument for reusing the vocab-sized
    /// buffers: `ensure` overwrites every element before it is read, so segment 2
    /// cannot see segment 1's logits.
    ///
    /// The segment list deliberately includes a SHORTER segment after a longer one
    /// and a repeat of the first segment — a stale value left anywhere in either
    /// buffer would change a loss or a gradient here.
    #[test]
    fn shared_head_scratch_is_bit_identical_to_fresh_scratches() {
        fn vecs_eq(x: &[f32], y: &[f32]) -> bool {
            x.len() == y.len() && x.iter().zip(y).all(|(p, q)| p.to_bits() == q.to_bits())
        }
        fn grads_eq(a: &Grads, b: &Grads) -> bool {
            if !vecs_eq(&a.token_embeddings, &b.token_embeddings) {
                return false;
            }
            for (la, lb) in a.layers.iter().zip(&b.layers) {
                for (x, y) in [
                    (&la.rms1_weight[..], &lb.rms1_weight[..]),
                    (&la.rms2_weight[..], &lb.rms2_weight[..]),
                    (&la.wq[..], &lb.wq[..]),
                    (&la.wk[..], &lb.wk[..]),
                    (&la.wv[..], &lb.wv[..]),
                    (&la.wo[..], &lb.wo[..]),
                    (&la.w1[..], &lb.w1[..]),
                    (&la.w2[..], &lb.w2[..]),
                    (&la.w3[..], &lb.w3[..]),
                ] {
                    if !vecs_eq(x, y) {
                        return false;
                    }
                }
            }
            true
        }

        let w = tiny();
        let segments: Vec<Vec<usize>> = vec![
            vec![1, 2, 3, 4, 5, 6],
            vec![2, 4],
            vec![9, 9, 9, 1, 2, 3],
            vec![1, 2, 3, 4, 5, 6],
        ];

        // Reference: a FRESH HeadScratch, traces vec and BwdScratch per segment.
        let mut ref_losses = Vec::new();
        let mut ref_grads = Vec::new();
        for seg in &segments {
            let mut g = Grads::zeros_like(&w);
            let l = forward_loss_grads_segmented_into(
                &w,
                seg,
                &mut g,
                &mut Vec::new(),
                &mut BwdScratch::new(),
                &mut HeadScratch::new(),
            );
            ref_losses.push(l);
            ref_grads.push(g);
        }

        // The batch path: ONE head scratch, one traces vec, one bwd scratch —
        // exactly what `train_on_batch_segmented_ref` does.
        let mut shared_traces: Vec<LayerTrace> = Vec::new();
        let mut shared_bwd = BwdScratch::new();
        let mut shared_head = HeadScratch::new();
        let mut got_losses = Vec::new();
        let mut got_grads = Vec::new();
        for seg in &segments {
            let mut g = Grads::zeros_like(&w);
            let l = forward_loss_grads_segmented_into(
                &w,
                seg,
                &mut g,
                &mut shared_traces,
                &mut shared_bwd,
                &mut shared_head,
            );
            got_losses.push(l);
            got_grads.push(g);
        }

        for (i, (a, b)) in ref_losses.iter().zip(&got_losses).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "segment {i}: the shared HeadScratch changed the loss ({a} vs {b})"
            );
        }
        for (i, (a, b)) in ref_grads.iter().zip(&got_grads).enumerate() {
            assert!(
                grads_eq(a, b),
                "segment {i}: the shared HeadScratch changed the gradients"
            );
        }

        // Allocated ONCE for the whole batch: exactly two vocab-sized f32 buffers.
        assert_eq!(shared_head.bytes(), 2 * w.config.vocab_size * 4);
    }


    /// The evaluation path must be strictly cheaper. We assert it is at least
    /// as fast on average and typically much faster (it skips the reverse pass
    /// and the ~192 MB `Grads` allocation). Timing is noisy, so we run several
    /// iterations and compare totals.
    #[test]
    fn loss_only_is_not_slower_than_loss_grads() {
        let w = tiny();
        let ctx: Vec<usize> = vec![1, 2, 3, 4, 5, 6];
        let tgt = 7usize;
        let iters = 200;

        let t0 = std::time::Instant::now();
        for _ in 0..iters {
            let _ = forward_loss_only(&w, &ctx, tgt);
        }
        let only = t0.elapsed();

        let t1 = std::time::Instant::now();
        for _ in 0..iters {
            let _ = forward_loss_grads(&w, &ctx, tgt);
        }
        let grads = t1.elapsed();

        // The loss-only path does strictly less work; require it is not slower
        // than the full-loss+grads path (allows for timer noise).
        assert!(
            only <= grads,
            "forward_loss_only ({only:?}) should not be slower than forward_loss_grads ({grads:?})"
        );
    }
}



