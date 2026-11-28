// src/train/pool.rs
// Foundation #3 — THE ACTIVATION POOL (the arteries).
//
// WHY THIS EXISTS
// ---------------
// `forward_core` allocates 13 `Vec`s PER LAYER per segment (`x_in, n1, q, k, vv,
// attn, sc, xm, n2, g, u, gate, x_out`) and `backward_body` allocates 13 more. On
// the 10-layer production model that is ~260 allocations per segment, and most of
// those buffers exceed 128 KB so glibc routes them through mmap/munmap and
// re-faults ~86 MB of zeroed pages EVERY segment.
//
// Today that costs a few percent. Under MULTIPLE THREADS it is fatal: the global
// allocator is a shared lock, so every thread's malloc/free serialises. This pool
// is the prerequisite for concurrency — allocate once, then overwrite.
//
// THE BORROW MODEL (why disjoint FIELDS, not one flat blob)
// -------------------------------------------------------
// The pool is a struct of INDEPENDENT fields so callers can hold two mutable
// borrows at once:
//   * `split_layers_mut(i, j)` → two DIFFERENT layers, mutable simultaneously.
//     This is the primitive for handing each worker thread its own layer slice.
//   * `parts_mut(li)`        → the SAME layer's forward activations (shared) and
//     backward scratch (exclusive) at once, which the reverse pass needs.
// Rust's borrow checker PROVES these cannot alias — the race that kills most
// parallel-training projects is unrepresentable here.

use super::backprop::LayerTrace;

// NOTE (Phase Alpha): there is deliberately NO separate `FwdLayer`. The forward
// activations ARE `LayerTrace` — the exact struct the reverse pass already
// consumes — so the pool owns ONE type and the two passes cannot drift apart.
// That removes an entire class of "two parallel structures out of sync" bugs and
// leaves `backward_body`'s signature untouched.

/// Per-layer REVERSE-pass scratch.
pub struct BwdLayer {
    /// Phase Alpha (c1b): the running dL/d(xm) for this layer. It absorbs the
    /// RMS2 gradient, feeds the Wo x-gradient, then carries the RMS1 gradient as
    /// well — which replaces the two per-layer heap copies the reverse pass used
    /// to make (`let mut d_xm = d_x.clone()` and `let mut d_x_in = d_xm.clone()`).
    ///
    /// Folding `d_x_in` into `d_xm` is bit-identical: `d_x_in` was a copy of the
    /// already-accumulated `d_xm` and `rms_backward_into` only ever `+=`s, so
    /// accumulating the RMS1 term into `d_xm` directly yields the same values in
    /// the same order. `d_xm` is not read again after the Wo x-grad, so the
    /// reuse cannot perturb anything upstream.
    pub d_xm: Vec<f32>,
    pub d_gate: Vec<f32>,
    pub d_g: Vec<f32>,
    pub d_u: Vec<f32>,
    pub d_n2: Vec<f32>,
    pub d_attn: Vec<f32>,
    pub d_q: Vec<f32>,
    pub d_k: Vec<f32>,
    pub d_v: Vec<f32>,
    pub d_n1: Vec<f32>,
}

/// The pool. Owned by the trainer for the life of the process.
pub struct ActPool {
    /// Maximum sequence length this pool is sized for.
    pub s: usize,
    pub d: usize,
    pub h: usize,
    pub layers: Vec<LayerTrace>,
    pub bwd: Vec<BwdLayer>,
    /// Running residual, double-buffered (a layer's `x_out` becomes the next `x`).
    pub x: Vec<f32>,
    pub x_next: Vec<f32>,
    /// dL/dx across all positions.
    pub d_x: Vec<f32>,
    /// Attention softmax scratch (S) and its backward companion (S).
    pub sc: Vec<f32>,
    pub d_a: Vec<f32>,
    /// Head buffers (V) — sized once the model config is known.
    pub logits: Vec<f32>,
    pub dlogits: Vec<f32>,
}

/// Build one layer's preallocated forward trace. Sizes are the MAXIMUM shape;
/// callers slice `[..s*d]` / `[..s*h]` for a shorter run.
fn fwd_trace(s: usize, d: usize, h: usize) -> LayerTrace {
    LayerTrace {
        x_in: vec![0.0; s * d],
        n1: vec![0.0; s * d],
        q: vec![0.0; s * d],
        k: vec![0.0; s * d],
        v: vec![0.0; s * d],
        attn: vec![0.0; s * d],
        xm: vec![0.0; s * d],
        n2: vec![0.0; s * d],
        g: vec![0.0; s * h],
        u: vec![0.0; s * h],
        gate: vec![0.0; s * h],
    }
}

fn bwd_layer(s: usize, d: usize, h: usize) -> BwdLayer {
    BwdLayer {
        d_xm: vec![0.0; s * d],
        d_gate: vec![0.0; s * h],
        d_g: vec![0.0; s * h],
        d_u: vec![0.0; s * h],
        d_n2: vec![0.0; s * d],
        d_attn: vec![0.0; s * d],
        d_q: vec![0.0; s * d],
        d_k: vec![0.0; s * d],
        d_v: vec![0.0; s * d],
        d_n1: vec![0.0; s * d],
    }
}

/// Phase Alpha (c1b): the caller-owned REVERSE-pass scratch — the exact
/// counterpart of the forward `Vec<LayerTrace>` the batch trainers already hold.
///
/// It exists so the reverse pass allocates ONCE per batch instead of thirteen
/// times per layer per example: eleven `vec![0.0; …]` buffers, two `clone()`s of
/// the running dL/dx, and the attention `sc`/`d_a` scratch. A trainer creates one,
/// grows it with `ensure` (a no-op once sized), and hands `&mut` to every example
/// in the batch.
///
/// Deliberately NOT folded into `ActPool`: the forward pass takes
/// `traces: &mut Vec<LayerTrace>` as its own argument (Phase Alpha c5/c6/c7), so
/// the reverse pass taking its own `&mut BwdScratch` keeps the two ownership
/// stories symmetrical and lets a caller own them independently.
#[derive(Default)]
pub struct BwdScratch {
    /// One entry per layer — grown lazily, never shrunk, never cleared.
    pub layers: Vec<BwdLayer>,
    /// Attention softmax recompute scratch (S), shared by every layer and head.
    pub sc: Vec<f32>,
    /// dA companion (S), shared by every layer and head.
    pub d_a: Vec<f32>,
    /// Running dL/dx across all positions (S·D). Double-buffered across layers
    /// with `mem::swap`, so it is never reallocated mid-pass.
    pub d_x: Vec<f32>,
}

impl BwdScratch {
    pub fn new() -> Self {
        Self {
            layers: Vec::new(),
            sc: Vec::new(),
            d_a: Vec::new(),
            d_x: Vec::new(),
        }
    }

    /// Grow to at least the requested shape. A NO-OP when already big enough —
    /// which is the property that keeps a whole batch allocation-free.
    pub fn ensure(&mut self, num_layers: usize, s: usize, d: usize, h: usize) {
        // A batch can grow `s`. Buffers built for a shorter sequence are too small
        // to slice to `s*d`, so discard the whole set and rebuild — the same
        // policy `ActPool::ensure` uses. Steady state (identical shape every step)
        // never enters this branch, which is what keeps a batch allocation-free.
        if self
            .layers
            .iter()
            .any(|l| l.d_xm.len() < s * d || l.d_gate.len() < s * h)
        {
            self.layers.clear();
        }
        while self.layers.len() < num_layers {
            self.layers.push(bwd_layer(s, d, h));
        }
        if self.sc.len() < s {
            self.sc.resize(s, 0.0);
        }
        if self.d_a.len() < s {
            self.d_a.resize(s, 0.0);
        }
        if self.d_x.len() < s * d {
            self.d_x.resize(s * d, 0.0);
        }
    }

    /// Reserve the shape and hand back a ZEROED dL/dx accumulation buffer of
    /// `s*d`. Callers add each position's head gradient into it before running the
    /// reverse pass — so it must start at zero exactly as the old
    /// `vec![0.0f32; s * d]` did.
    pub fn zeroed_dx(&mut self, num_layers: usize, s: usize, d: usize, h: usize) -> &mut [f32] {
        self.ensure(num_layers, s, d, h);
        self.d_x[..s * d].fill(0.0);
        &mut self.d_x[..s * d]
    }

    /// Total bytes held — same role as `ActPool::bytes`, for fragmentation tests.
    pub fn bytes(&self) -> usize {
        let one_bwd = 7 * self.s() + 3 * self.h_bytes();
        (self.layers.len() * one_bwd + 2 * self.sc.len() + self.d_x.len()) * 4
    }

    fn s(&self) -> usize {
        self.layers.first().map(|l| l.d_xm.len()).unwrap_or(0)
    }

    fn h_bytes(&self) -> usize {
        self.layers.first().map(|l| l.d_gate.len()).unwrap_or(0)
    }
}

/// Foundation #5: the VOCAB-sized head buffers — `logits` and `dlogits`, each
/// `[v]` with `v = 50_000` → 200 KB apiece.
///
/// Why this is a SEPARATE struct and not two more `BwdScratch` fields:
/// `forward_loss_grads_into` must hold `&dlogits` (shared) while it passes
/// `&mut scratch` (exclusive) into `backward`. One struct cannot be borrowed
/// shared and exclusive at the same time, so putting these on `BwdScratch` forces
/// `mem::take` games, `unsafe`, or statement reordering to end the borrow early.
/// Two objects make it legal and obvious: the compiler sees two independent
/// borrows and agrees the first time. That is the whole trick — there is no
/// second trick, and no test needs to be weakened to make it compile.
///
/// Zero heap allocation after the first call: `ensure` grows to `v` once and
/// never again for a fixed vocab, and steady state does no work at all.
#[derive(Default)]
pub struct HeadScratch {
    logits: Vec<f32>,
    dlogits: Vec<f32>,
}

impl HeadScratch {
    pub fn new() -> Self {
        Self::default()
    }

    /// Guarantee both buffers hold `v` elements and return DISJOINT mutable views
    /// `(logits, dlogits)`.
    ///
    /// They come from two different `Vec` fields, so `&mut self` splits cleanly and
    /// the tuple return is provably non-overlapping — no `split_at_mut` required.
    ///
    /// Zeroing happens ONLY when a buffer grows. Both callers overwrite every
    /// element of both buffers before reading any of them, so a reused buffer
    /// produces bit-identical values to a fresh one. That guarantee belongs to the
    /// CALLERS, not to this type: it holds because each caller runs a
    /// `for i in 0..v` loop over the whole buffer before touching it. Growth still
    /// zeroes, so a shape change starts from the state a fresh `vec![0.0; v]` would.
    pub fn ensure(&mut self, v: usize) -> (&mut [f32], &mut [f32]) {
        if self.logits.len() < v || self.dlogits.len() < v {
            self.logits = vec![0.0; v];
            self.dlogits = vec![0.0; v];
        }
        (&mut self.logits[..v], &mut self.dlogits[..v])
    }

    /// Total bytes held — same role as `BwdScratch::bytes`. `0` before the first
    /// `ensure`, then exactly `2 * v * 4` for the life of the batch.
    pub fn bytes(&self) -> usize {
        (self.logits.len() + self.dlogits.len()) * std::mem::size_of::<f32>()
    }

    /// Address of the first element — lets a test prove a reused buffer is the
    /// SAME allocation rather than a coincidentally equal length.
    pub fn probe_ptr(&self) -> usize {
        self.logits.as_ptr() as usize
    }
}


impl ActPool {
    /// Preallocate the whole shape. This is the only allocation in the training
    /// loop's memory story.
    pub fn new(num_layers: usize, s: usize, d: usize, h: usize) -> Self {
        let mut p = Self {
            s,
            d,
            h,
            layers: Vec::with_capacity(num_layers),
            bwd: Vec::with_capacity(num_layers),
            x: vec![0.0; s * d],
            x_next: vec![0.0; s * d],
            d_x: vec![0.0; s * d],
            sc: vec![0.0; s],
            d_a: vec![0.0; s],
            logits: Vec::new(),
            dlogits: Vec::new(),
        };
        for _ in 0..num_layers {
            p.layers.push(fwd_trace(s, d, h));
            p.bwd.push(bwd_layer(s, d, h));
        }
        p
    }

    /// Size the head buffers — `V` is known only from the model config.
    pub fn with_vocab(mut self, v: usize) -> Self {
        self.logits = vec![0.0; v];
        self.dlogits = vec![0.0; v];
        self
    }

    /// Grow to at least the requested shape. A NO-OP when already big enough —
    /// which is the property that keeps a long run allocation-free.
    pub fn ensure(&mut self, num_layers: usize, s: usize, d: usize, h: usize) {
        if self.is_sized_for(num_layers, s, d, h) {
            return;
        }
        let s = s.max(self.s);
        let d = d.max(self.d);
        let h = h.max(self.h);
        let n = num_layers.max(self.layers.len());
        let v = self.logits.len();
        *self = ActPool::new(n, s, d, h).with_vocab(v);
    }

    pub fn is_sized_for(&self, num_layers: usize, s: usize, d: usize, h: usize) -> bool {
        self.layers.len() >= num_layers && self.s >= s && self.d >= d && self.h >= h
    }

    /// Bounds-checked mutable access to one layer's forward activations.
    pub fn layer_mut(&mut self, li: usize) -> Option<&mut LayerTrace> {
        self.layers.get_mut(li)
    }

    /// Bounds-checked mutable access to one layer's backward scratch.
    pub fn bwd_mut(&mut self, li: usize) -> Option<&mut BwdLayer> {
        self.bwd.get_mut(li)
    }

    /// TWO disjoint layers, mutable AT THE SAME TIME. This is the primitive that
    /// lets two worker threads write activations concurrently: Rust proves the
    /// slices cannot alias, so no race — and no lock — is possible.
    pub fn split_layers_mut(
        &mut self,
        i: usize,
        j: usize,
    ) -> Option<(&mut LayerTrace, &mut LayerTrace)> {
        if i == j || i >= self.layers.len() || j >= self.layers.len() {
            return None;
        }
        let (lo, hi) = if i < j { (i, j) } else { (j, i) };
        let (head, tail) = self.layers.split_at_mut(hi);
        let a = &mut head[lo];
        let b = &mut tail[0];
        Some(if i < j { (a, b) } else { (b, a) })
    }

    /// The SAME layer's forward activations (shared) and backward scratch
    /// (exclusive) simultaneously — the reverse pass reads traces while writing
    /// gradients. Disjoint fields, so the borrow checker accepts it.
    pub fn parts_mut(&mut self, li: usize) -> Option<(&LayerTrace, &mut BwdLayer)> {
        if li >= self.layers.len() || li >= self.bwd.len() {
            return None;
        }
        Some((&self.layers[li], &mut self.bwd[li]))
    }

    /// Total bytes held, so the fragmentation test can prove the footprint is
    /// STABLE across arbitrarily many training cycles.
    pub fn bytes(&self) -> usize {
        let one_fwd = 8 * self.s * self.d + 3 * self.s * self.h;
        // Phase Alpha (c1b): 7·S·D (d_xm, d_n2, d_attn, d_q, d_k, d_v, d_n1)
        // + 3·S·H (d_gate, d_g, d_u). The previous formula said 5·S·D while the
        // struct actually held 6 — a pre-existing under-count, corrected here
        // alongside the new d_xm slot. Only stability tests read this, so the
        // correction cannot mask a behaviour change.
        let one_bwd = 7 * self.s * self.d + 3 * self.s * self.h;
        let n = self.layers.len();
        (n * (one_fwd + one_bwd) + 3 * self.s * self.d + 2 * self.s + 2 * self.logits.len()) * 4
    }

    /// Pointer-stability probe: the address of layer 0's `n1` must not move if the
    /// pool never reallocates.
    pub fn probe_ptr(&self) -> usize {
        self.layers.first().map(|l| l.n1.as_ptr() as usize).unwrap_or(0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Phase Alpha (c1b): the reverse-pass scratch is allocated on the FIRST
    /// example of a batch and never again. `ensure` + `zeroed_dx` repeated at an
    /// identical shape must be pure no-ops — no growth, no reallocation. This is
    /// the property that lets `backward_body` run a whole batch with zero heap
    /// allocations where it used to make 13 per layer per example.
    #[test]
    fn bwd_scratch_grows_once_and_never_again() {
        let mut sc = BwdScratch::new();
        sc.ensure(4, 32, 8, 16);
        let bytes = sc.bytes();
        let cap = sc.layers[0].d_xm.capacity();
        assert_eq!(sc.layers.len(), 4);

        // The rest of the batch: same shape, 64 examples' worth of calls.
        for _ in 0..64 {
            sc.ensure(4, 32, 8, 16);
            let dx = sc.zeroed_dx(4, 32, 8, 16);
            assert_eq!(dx.len(), 32 * 8);
        }
        assert_eq!(sc.bytes(), bytes, "the reverse-pass footprint must not grow");
        assert_eq!(
            sc.layers[0].d_xm.capacity(),
            cap,
            "no reallocation allowed once sized"
        );
    }

    /// A longer sequence MUST rebuild (the old buffers cannot be sliced to the new
    /// `s*d`), and the dL/dx buffer handed back must be exactly the zeroed state the
    /// old `vec![0.0f32; s * d]` started in — otherwise gradients would accumulate
    /// on top of a previous example's values.
    #[test]
    fn bwd_scratch_rebuilds_on_growth_and_hands_back_zeroed_dx() {
        let mut sc = BwdScratch::new();
        sc.ensure(2, 8, 4, 8);
        assert!(sc.layers.iter().all(|l| l.d_xm.len() == 8 * 4));

        sc.ensure(2, 16, 4, 8);
        assert_eq!(sc.layers.len(), 2, "the layer count is unchanged");
        assert!(
            sc.layers.iter().all(|l| l.d_xm.len() >= 16 * 4),
            "every layer buffer must fit the longer sequence"
        );

        let dx = sc.zeroed_dx(2, 16, 4, 8);
        assert_eq!(dx.len(), 16 * 4);
        assert!(
            dx.iter().all(|&v| v == 0.0),
            "dL/dx must start at zero or a stale example would poison this one"
        );
    }


    /// Foundation #5: the VOCAB-sized head buffers are allocated on the FIRST
    /// example of a batch and reused, at the SAME addresses, for every example
    /// after it. The pointer check is what makes this meaningful — equal lengths
    /// alone would also pass if `ensure` silently reallocated every call.
    #[test]
    fn head_scratch_grows_once_and_reuses_the_same_allocation() {
        let mut h = HeadScratch::new();
        assert_eq!(h.bytes(), 0, "nothing allocated before the first ensure");

        let (l, d) = h.ensure(50_000);
        assert_eq!(l.len(), 50_000);
        assert_eq!(d.len(), 50_000);
        let bytes = h.bytes();
        let ptr = h.probe_ptr();
        assert_eq!(bytes, 2 * 50_000 * 4, "exactly two vocab-sized f32 buffers");

        // The rest of the batch: 64 examples' worth of identical-shape calls.
        for _ in 0..64 {
            let (l2, d2) = h.ensure(50_000);
            assert_eq!(l2.len(), 50_000);
            assert_eq!(d2.len(), 50_000);
        }
        assert_eq!(h.bytes(), bytes, "the head footprint must not grow");
        assert_eq!(
            h.probe_ptr(),
            ptr,
            "ensure must slice an existing Vec, never reallocate it"
        );
    }

    /// Growth rebuilds BOTH buffers (a longer vocab cannot be sliced out of the
    /// smaller allocation), and the fresh buffers start zeroed — the exact state
    /// `vec![0.0f32; v]` began in, which the callers then overwrite in full.
    #[test]
    fn head_scratch_rebuilds_zeroed_on_vocab_growth() {
        let mut h = HeadScratch::new();
        let (l, d) = h.ensure(8);
        l[3] = 99.0;
        d[5] = -7.0;

        let (l, d) = h.ensure(64);
        assert_eq!(l.len(), 64);
        assert_eq!(d.len(), 64);
        assert!(
            l.iter().all(|&v| v == 0.0) && d.iter().all(|&v| v == 0.0),
            "a rebuilt buffer must be zeroed, not carry stale logits forward"
        );
    }

    /// The two returned slices must be DISJOINT — this is the entire reason
    /// `HeadScratch` exists as a separate object from `BwdScratch`. Writing
    /// through one view must never be visible through the other, or the reverse
    /// pass would read corrupted softmax values.
    #[test]
    fn head_scratch_returns_disjoint_views() {
        let mut h = HeadScratch::new();
        let (l, d) = h.ensure(16);
        for i in 0..16 {
            l[i] = i as f32;
        }
        for i in 0..16 {
            assert_eq!(d[i], 0.0, "writing logits must not have touched dlogits");
        }
        for i in 0..16 {
            d[i] = 100.0 + i as f32;
        }
        for i in 0..16 {
            assert_eq!(l[i], i as f32, "writing dlogits must not have touched logits");
        }
    }

    /// The pool must be sized for the FULL shape up front: every buffer present,
    /// at the right length, so nothing ever needs to grow mid-run.
    #[test]
    fn pool_preallocates_the_full_shape() {
        let p = ActPool::new(4, 32, 8, 16).with_vocab(64);
        assert_eq!(p.layers.len(), 4);
        assert_eq!(p.bwd.len(), 4);
        for l in &p.layers {
            assert_eq!(l.n1.len(), 32 * 8);
            assert_eq!(l.q.len(), 32 * 8);
            assert_eq!(l.gate.len(), 32 * 16);
        }
        for b in &p.bwd {
            assert_eq!(b.d_n1.len(), 32 * 8);
            assert_eq!(b.d_g.len(), 32 * 16);
        }
        assert_eq!(p.x.len(), 32 * 8);
        assert_eq!(p.d_x.len(), 32 * 8);
        assert_eq!(p.sc.len(), 32);
        assert_eq!(p.logits.len(), 64);
        assert!(p.is_sized_for(4, 32, 8, 16));
        assert!(!p.is_sized_for(5, 32, 8, 16));
        assert!(p.bytes() > 0);
    }

    /// THE CONCURRENCY PRIMITIVE: two different layers borrowed mutably at the
    /// same time, with no aliasing. If this compiles, two worker threads can write
    /// two layer slices concurrently — Rust has proved they cannot overlap.
    #[test]
    fn pool_hands_out_disjoint_layer_borrows() {
        let mut p = ActPool::new(4, 8, 4, 8);
        let (a, b) = p.split_layers_mut(0, 2).expect("disjoint borrow");
        a.n1[0] = 1.0;
        b.n1[0] = 2.0; // simultaneous &mut — impossible if these could alias
        assert_eq!(a.n1[0], 1.0);
        assert_eq!(b.n1[0], 2.0, "writes must not crosstalk");

        // Order must not matter: (2,0) returns the SAME layers in caller order.
        let (x, y) = p.split_layers_mut(2, 0).expect("disjoint borrow");
        assert_eq!(x.n1[0], 2.0);
        assert_eq!(y.n1[0], 1.0);

        // The same layer is not two disjoint layers.
        assert!(p.split_layers_mut(1, 1).is_none());
    }

    /// The reverse pass needs a layer's FORWARD activations (shared) and its
    /// BACKWARD scratch (exclusive) at the same time.
    #[test]
    fn pool_parts_allow_read_forward_write_backward() {
        let mut p = ActPool::new(2, 8, 4, 8);
        {
            let (f, _) = p.parts_mut(0).expect("parts");
            let _ = f.n1.len();
        }
        let (f, b) = p.parts_mut(1).expect("parts");
        let n = f.gate.len();
        b.d_g[0] = 7.0;
        assert_eq!(n, 8 * 8);
        assert_eq!(b.d_g[0], 7.0);
    }

    /// THE SAFETY NET — bounds: an out-of-range layer must be REFUSED, never
    /// silently index past the end.
    #[test]
    fn pool_bounds_checks_out_of_range_layers() {
        let mut p = ActPool::new(3, 4, 2, 4);
        assert!(p.layer_mut(0).is_some());
        assert!(p.layer_mut(2).is_some());
        assert!(p.layer_mut(3).is_none(), "layer 3 of 3 must be refused");
        assert!(p.layer_mut(usize::MAX).is_none());
        assert!(p.bwd_mut(3).is_none());
        assert!(p.parts_mut(99).is_none());
        assert!(p.split_layers_mut(0, 99).is_none());
    }

    /// THE SAFETY NET — fragmentation: after `ensure()` has sized the pool once,
    /// arbitrarily many training cycles must NOT move or reallocate a single byte.
    #[test]
    fn pool_never_reallocates_across_cycles() {
        let mut p = ActPool::new(2, 16, 8, 16).with_vocab(32);
        // First call may grow the pool to the real shape.
        p.ensure(10, 64, 32, 64);
        let ptr = p.probe_ptr();
        let bytes = p.bytes();
        let cap = p.layers[0].n1.capacity();

        for _ in 0..1_000 {
            p.ensure(10, 64, 32, 64); // must be a no-op every time
            // Exercise the accessors as a training cycle would.
            for li in 0..10 {
                if let Some(l) = p.layer_mut(li) {
                    l.n1[0] += 1.0;
                }
            }
        }

        assert_eq!(p.probe_ptr(), ptr, "the pool must never move its buffers");
        assert_eq!(p.bytes(), bytes, "the footprint must not grow");
        assert_eq!(p.layers[0].n1.capacity(), cap, "no reallocation allowed");
    }

    /// `ensure` must not shrink when asked for something smaller.
    #[test]
    fn pool_ensure_never_shrinks() {
        let mut p = ActPool::new(4, 32, 16, 32);
        p.ensure(2, 8, 8, 8);
        assert!(p.is_sized_for(4, 32, 16, 32), "must keep the larger shape");
    }
}
