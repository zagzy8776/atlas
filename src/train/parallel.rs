// src/train/parallel.rs
// Phase Gamma — deterministic row-parallel dispatch.
//
// WHY DETERMINISM SURVIVES FOR FREE
// ---------------------------------
// This is not a "parallelise and then fix the ordering" story. Every kernel here
// is split along a dimension where the OUTPUT ROWS ARE DISJOINT, so there is
// literally nothing to reduce and therefore no reduction order to get wrong:
//
//   * `matmul_acc`   writes y[i]    -> split by i
//   * `matmul_xgrad` writes dx[i]   -> split by i
//   * `matmul_wgrad` writes w[l]    -> split by l, NOT by i
//
// The wgrad case is the trap. `w[l][j] += Σ_i x[i][l] · dy[i][j]` accumulates
// over i, so every i writes every w[l] — splitting by i would race, and any
// "fixed order reduction" over partial sums would still change the bits (a
// partial sum is not the same float as the running sum). Splitting by `l`
// instead gives each worker its own w[l] rows AND leaves the i-summation in
// exactly the order it ran in sequentially: i = 0, 1, 2, …. So the result is
// bit-identical, the same identity-function guarantee c1b earned.
//
// SAFETY MODEL
// ------------
// The crate forbids `unsafe`, so workers receive their disjoint `&mut` slices
// from `split_at_mut` — the borrow checker enforces non-aliasing rather than a
// comment asserting it.
//
// THE FAST PATH IS UNTOUCHED
// --------------------------
// Below `PARALLEL_MIN_ROWS` the kernels run their original sequential loop
// verbatim. That matters: Phase Epsilon proved the sequential GEMMs sit at ~7.4
// GF/s because the standalone function gets `noalias` and auto-vectorizes. We
// must not trade that away on small calls, so the sequential codegen is
// byte-for-byte the pre-Phase-Gamma path.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::OnceLock;
use std::thread;

/// Benchmark override for the worker count (`0` = use the normal value).
///
/// The Phase Gamma GFLOPs report must measure 1 thread and N threads in the SAME
/// process to draw an honest scaling curve, but `OnceLock` latches the first
/// answer forever. This is the escape hatch that makes one run tell the whole
/// story. It exists ONLY for that report — production code never touches it.
static THREAD_OVERRIDE: AtomicUsize = AtomicUsize::new(0);

/// Force the worker count for subsequent measurements; `0` restores the default.
pub fn set_threads_for_bench(n: usize) {
    THREAD_OVERRIDE.store(n, Ordering::Relaxed);
}

/// Below this many output rows, thread spawn (~20-50us on Windows) is a
/// meaningful fraction of the work. Chosen from the measured kernels: the
/// smallest row-disjoint GEMM in the 50M model is d=512 rows, which costs
/// ~0.5ms — comfortably above the threshold — while per-position attention
/// calls are far below it and correctly stay sequential.
pub const PARALLEL_MIN_ROWS: usize = 256;

/// Worker count. `ATLAS_THREADS` overrides it for benchmarking (so the GFLOPs
/// report can measure 1 vs N and show the scaling curve honestly); otherwise the
/// OS reports the machine's parallelism.
pub fn num_threads() -> usize {
    // The bench override wins outright so a single report can walk 1 → N.
    let over = THREAD_OVERRIDE.load(Ordering::Relaxed);
    if over > 0 {
        return over;
    }
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("ATLAS_THREADS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .filter(|&n| n >= 1)
            .unwrap_or_else(|| {
                std::thread::available_parallelism()
                    .map(|n| n.get())
                    .unwrap_or(1)
            })
    })
}

/// Contiguous chunk boundaries for `rows` split over `n` workers. The last chunk
/// absorbs the remainder, and empty chunks are dropped so a worker is never
/// handed nothing to do.
fn chunk_bounds(rows: usize, n: usize) -> Vec<(usize, usize)> {
    let per = (rows + n - 1) / n;
    (0..n)
        .map(|t| {
            let lo = t * per;
            let hi = ((t + 1) * per).min(rows);
            (lo, hi)
        })
        .filter(|&(lo, hi)| lo < hi)
        .collect()
}

/// Run `body(lo, hi, rowslice)` once per contiguous chunk of `[0, rows)`, where
/// `rowslice` is that chunk's DISJOINT `row_len`-strided view of `out`.
///
/// The caller's `body` must only touch `rowslice` for the rows it was given —
/// that is what makes the result bit-identical to the sequential loop.
pub fn par_rows_mut<'a>(
    rows: usize,
    row_len: usize,
    out: &'a mut [f32],
    body: impl Fn(usize, usize, &mut [f32]) + Sync + Send,
) {
    let nt = num_threads();
    // Fast path: keep the original sequential loop (and its vectorization).
    if nt <= 1 || rows < PARALLEL_MIN_ROWS {
        body(0, rows, &mut out[..rows * row_len]);
        return;
    }
    let bounds = chunk_bounds(rows, nt);
    // Cut `out` into one disjoint slice per chunk. `split_at_mut` is what proves
    // no two workers can alias: the borrow checker will not allow the slices to
    // overlap, so the claim is mechanical, not asserted.
    let mut parts: Vec<&mut [f32]> = Vec::with_capacity(bounds.len());
    let mut rest = &mut out[..rows * row_len];
    for &(lo, hi) in &bounds {
        let take = (hi - lo) * row_len;
        let (head, tail) = rest.split_at_mut(take);
        parts.push(head);
        rest = tail;
    }
    thread::scope(|scope| {
        for (k, part) in parts.into_iter().enumerate() {
            let (lo, hi) = bounds[k];
            let body = &body;
            scope.spawn(move || body(lo, hi, part));
        }
        // `thread::scope` joins every spawned thread before it returns, so all
        // writes are complete when this function returns.
    });
}

/// True when a kernel of `rows` output rows is worth spreading across workers.
/// Used by the GFLOPs bench to explain what was and was not parallelised.
pub fn worth_parallel(rows: usize) -> bool {
    rows >= PARALLEL_MIN_ROWS && num_threads() > 1
}
