// src/bin/convert_t4_checkpoint.rs
//
// ATLASGPCKPT1 (T4) -> local `TransformerWeights` (bincode) converter.
//
// ── WHY THIS FILE WAS REWRITTEN ───────────────────────────────────────────────
// The previous revision walked the tensor stream using LOCAL architecture
// constants. It read `min(T4_LAYERS, local_layers)` = min(12, 10) = 10 layer
// groups from a file holding 12, so the stream desynced: `rms_final` was read
// from layer 10's `rms1`, and the `len != T4_D` guard PASSED because `rms1` is
// also 512 floats. The next read therefore took layer 10's `rms2` as the
// `output_proj` length (512, not 4,096,000) and aborted. Verified byte-for-byte:
//
//     [A] read 10 layers -> offset 552,592,128 next u64 = 512 ("rms_final")
//                        -> offset 552,598,280 next u64 = 512 ("output_proj")
//     [B] read 12 layers -> offset 653,280,144 next u64 = 512 (true rms_final)
//                        -> offset 653,286,296 next u64 = 4,096,000 (true output_proj)
//
// Four guarantees now hold, each with a regression test:
//
//   1. SOVEREIGN WALK - the loop iterates the file's OWN `tensor_count`, not a
//      local constant. The count also determines how many layers the file holds
//      ((tensor_count - 3) / 9), so a 16-layer T4 run needs no code change. The
//      walk is only accepted if it lands EXACTLY on the FNV trailer.
//   2. NO FABRICATED WEIGHTS - every random-initialisation path is gone. A
//      mismatch returns Err. Nothing is ever silently substituted with noise.
//   3. INTEGRITY SEAL - the FNV-1a trailer is recomputed over every `w`/`m`/`v`
//      payload byte (matching the writer, which does not hash length headers)
//      and compared. A truncated or corrupted checkpoint is refused.
//   4. ATOMIC COMMIT - conversion happens entirely in memory; the artifact is
//      written to a temp path and renamed only after every check passes. A
//      failure leaves no partial artifact and exits non-zero.
//
// ── THE LAYOUT QUESTION, SETTLED ─────────────────────────────────────────────
// How T4's physical tensor axes correspond to the local access order was the one
// thing a length check cannot answer: a TRANSPOSED matrix keeps every length, so it
// passes the walk, the FNV seal and the shape cross-check while computing nonsense.
//
// It is settled by reading both implementations. T4's `gemm_rm` documents its
// contract — "op_b(B) is (k×n)" — and `cpu_forward_loss` indexes the same buffers:
// `w1`/`w3` are (D,H), `w2` is (H,D), `wq..wo` are (D,D), `output_proj` is (V,D).
// The local forward indexes `w1[l*hdim + j]`, `w2[l*d + j]`, `wq[l*d + j]` — the
// same (in, out) convention throughout. RoPE pairs `(p, p + head_dim/2)` in both.
// NO TRANSPOSE IS REQUIRED.
//
// The trap this closed: the writer's nominal `meta` tuples declare the OPPOSITE
// axis order for w1/w3/w2. They are labels, not layouts. An earlier revision of
// this file trusted them and shrank the wrong axis, producing a matrix that was
// silently wrong while every length check passed. That is now pinned by
// `the_converted_ffn_matches_the_t4_reference_identity`, which evaluates one FFN
// layer through BOTH conventions and requires the results to agree.

use std::path::{Path, PathBuf};

use atlas_engine::learning::lifecycle::ArchitectureFingerprint;
use atlas_engine::neural_network::{
    BpeTokenizer, TransformerConfig, TransformerLayerWeights, TransformerWeights,
};

// ─────────────────────────────────────────────────────────────────────────────
// ATLASGPCKPT1 format
// ─────────────────────────────────────────────────────────────────────────────
const CKPT_MAGIC: &[u8; 12] = b"ATLASGPCKPT1";
const CKPT_VERSION: u32 = 1;
/// magic(12) + version(4) + step(8) + shard_tokens(8) + tensor_count(8)
const HEADER_LEN: usize = 12 + 4 + 8 + 8 + 8;
const TRAILER_LEN: usize = 8;
/// rms1, rms2, wq, wk, wv, wo, w1, w3, w2 — in the writer's order.
const TENSORS_PER_LAYER: usize = 9;
/// token_embeddings + rms_final_weight + output_proj (everything not in a layer).
const FIXED_TENSORS: usize = 3;

/// Tensor ORIENTATION conventions — proven, not assumed.
///
/// Settled by reading BOTH implementations rather than by a statistical test:
///
///   * T4 reference (`t4_ascent/src/main.rs`): every weight is the second operand
///     of `out(s×n) = a(s×k) · b(k×n)`, documented at `gemm_rm` — "op_b(B) is
///     (k×n)". Hence `w1`/`w3` are `(D,H)`, `w2` is `(H,D)`, `wq..wo` are `(D,D)`
///     and `output_proj` is `(V,D)`. `cpu_forward_loss` indexes them identically.
///   * local forward (`neural_network.rs`): `w1[l*hdim + j]`, `w3[l*hdim + j]`,
///     `w2[l*d + j]`, `wq[l*d + j]`, `output_proj[i*d + j]` — the SAME (in, out)
///     conventions.
///   * RoPE pairs `(p, p + head_dim/2)` in both.
///
/// So no transpose is required. Note the writer's nominal `meta` tuples report the
/// OPPOSITE of `w1`/`w3`/`w2`; they are labels, not layouts, and must not be used to
/// infer axis order — doing so once already produced a converter that shrank the
/// wrong axis. That case is now pinned by
/// `the_converted_ffn_matches_the_t4_reference_identity`.
///
/// This flag only suppresses the "not installed" warning; it is not the guarantee.
/// The test is.
pub const LAYOUT_VERIFIED: bool = true;

/// T4-architecture dimensions, parameterised so tests can use a tiny file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct T4Shape {
    pub vocab: usize,
    pub d: usize,
    pub h: usize,
}

impl T4Shape {
    /// The shipped T4 configuration (ascent.py: VOCAB=16000 D=512 H=2048 LAYERS=12).
    ///
    /// Was 8000 — the v10 geometry. The v11+ domain runs train VOCAB=16000; a
    /// stale vocab here fails on the FIRST tensor's length header
    /// (16,000×512 = 8,192,000 vs the 8,000×512 the constant predicts), so the
    /// walk cannot silently mis-serve a mixed-vocab file.
    pub const SHIPPED: Self = Self { vocab: 16000, d: 512, h: 2048 };
}

const FNV_SEED: u64 = 0xcbf2_9ce4_8422_2325;

/// FNV-1a (64-bit). Byte-for-byte the same routine the T4 trainer uses
/// (`t4_ascent/src/main.rs::fnv1a64`), including the offset basis.
fn fnv1a64(state: u64, bytes: &[u8]) -> u64 {
    let mut h = state;
    for &x in bytes {
        h ^= x as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

// ─────────────────────────────────────────────────────────────────────────────
// Bounds-checked cursor over an in-memory checkpoint
// ─────────────────────────────────────────────────────────────────────────────
//
// Every read is checked against the buffer, so a truncated file produces a named
// error instead of a panic or a short read. Payload bytes are hashed AS READ, so
// the FNV result cannot drift from what the writer hashed.
struct Cursor<'a> {
    buf: &'a [u8],
    pos: usize,
    hash: u64,
}

impl<'a> Cursor<'a> {
    fn new(buf: &'a [u8], start: usize) -> Self {
        Self { buf, pos: start, hash: FNV_SEED }
    }

    fn need(&self, n: usize, what: &str) -> Result<(), String> {
        if self.pos + n > self.buf.len() {
            return Err(format!(
                "truncated checkpoint: need {n} bytes for {what} at offset {}, \
                 only {} remain (file is {} bytes)",
                self.pos,
                self.buf.len() - self.pos,
                self.buf.len()
            ));
        }
        Ok(())
    }

    fn u32(&mut self, what: &str) -> Result<u32, String> {
        self.need(4, what)?;
        let mut b = [0u8; 4];
        b.copy_from_slice(&self.buf[self.pos..self.pos + 4]);
        self.pos += 4;
        Ok(u32::from_le_bytes(b))
    }

    fn u64(&mut self, what: &str) -> Result<u64, String> {
        self.need(8, what)?;
        let mut b = [0u8; 8];
        b.copy_from_slice(&self.buf[self.pos..self.pos + 8]);
        self.pos += 8;
        Ok(u64::from_le_bytes(b))
    }

    /// Read one tensor's WEIGHTS and step over its AdamW `m` and `v` moments.
    ///
    /// The writer hashes the `w`, `m` and `v` payloads but NOT the length
    /// header, so all three payloads are folded into the hash and the header is
    /// not. Getting this order wrong makes the seal fail on a valid file.
    fn weights_skip_moments(&mut self, len: usize, what: &str) -> Result<Vec<f32>, String> {
        let nbytes = len
            .checked_mul(4)
            .ok_or_else(|| format!("{what}: length {len} overflows usize"))?;

        self.need(nbytes, &format!("{what} weights"))?;
        let wbytes = &self.buf[self.pos..self.pos + nbytes];
        self.hash = fnv1a64(self.hash, wbytes);
        let vals: Vec<f32> = wbytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        self.pos += nbytes;

        for tag in ["m", "v"] {
            self.need(nbytes, &format!("{what} {tag}"))?;
            self.hash = fnv1a64(self.hash, &self.buf[self.pos..self.pos + nbytes]);
            self.pos += nbytes;
        }
        Ok(vals)
    }

    /// A tensor whose LENGTH header must equal `expected` before it is read.
    ///
    /// This is the guard the old revision lacked. Because `rms1` and `rms2` are
    /// BOTH `d` wide, a desynced walk can land on a tensor of the *right* size and
    /// pass a naive check — which is exactly how the layer-10 desync stayed
    /// silent. The declared shape is passed in so an off-by-one in layer count is
    /// caught here instead of being absorbed downstream.
    fn tensor_of_len(
        &mut self,
        expected: usize,
        what: &str,
    ) -> Result<Vec<f32>, String> {
        let off = self.pos;
        let len = self.u64(&format!("{what} length"))? as usize;
        if len != expected {
            return Err(format!(
                "{what}: length header at offset {off} says {len}, expected {expected}"
            ));
        }
        self.weights_skip_moments(len, what)
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Conversion
// ─────────────────────────────────────────────────────────────────────────────

/// What the file actually said, so an operator reads reality rather than
/// assumptions. Every field here is measured, not derived from a constant.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConvertReport {
    pub step: u64,
    pub shard_tokens: u64,
    pub tensor_count: usize,
    /// Derived from `tensor_count`, NOT from a local constant.
    pub layers_in_file: usize,
    pub layers_kept: usize,
    pub fnv: u64,
    pub bytes_consumed: usize,
    pub file_len: usize,
    /// Vocabulary rows that were COPIES of the last real row (padded when the
    /// file's vocab is SMALLER than the local vocab).
    pub padded_vocab_rows: usize,
    /// FFN units dropped when T4 `h` exceeds the local `hidden_dim`.
    pub dropped_ffn_units: usize,
}

/// Resize the ROWS of a row-major matrix, keeping every retained value.
///
/// Shrinking truncates whole rows. Growing REPEATS THE LAST ROW — that is a copy,
/// not a learned vector, so the count is returned for the caller to report
/// instead of letting the artifact imply the vocabulary was trained.
fn resize_rows(
    src: &[f32],
    src_rows: usize,
    dst_rows: usize,
    width: usize,
    what: &str,
) -> Result<(Vec<f32>, usize), String> {
    if width == 0 {
        return Err(format!("{what}: zero row width"));
    }
    if src.len() != src_rows * width {
        return Err(format!(
            "{what}: {} values is not {src_rows} rows x {width}",
            src.len()
        ));
    }
    if src_rows == dst_rows {
        return Ok((src.to_vec(), 0));
    }
    if src_rows > dst_rows {
        let mut out = vec![0.0f32; dst_rows * width];
        out.copy_from_slice(&src[..dst_rows * width]);
        return Ok((out, 0));
    }
    if src_rows == 0 {
        return Err(format!("{what}: cannot grow from zero rows"));
    }
    let mut out = vec![0.0f32; dst_rows * width];
    out[..src_rows * width].copy_from_slice(src);
    let last = src[(src_rows - 1) * width..].to_vec();
    for r in src_rows..dst_rows {
        out[r * width..(r + 1) * width].copy_from_slice(&last);
    }
    Ok((out, dst_rows - src_rows))
}

/// Resize the COLUMNS of a row-major (rows x src_w) matrix, row by row.
///
/// Every retained element is copied. The previous implementation copied ONE
/// element per row (`w2[h*512] = w2_full[h*512]`) and left the other 511 at 0.0,
/// which zeroed 99.80% of the FFN down-projection while keeping the correct
/// length — a corruption no length check could catch.
fn resize_cols(
    src: &[f32],
    rows: usize,
    src_w: usize,
    dst_w: usize,
    what: &str,
) -> Result<Vec<f32>, String> {
    if rows == 0 || src_w == 0 {
        return Err(format!("{what}: degenerate shape {rows}x{src_w}"));
    }
    if src.len() != rows * src_w {
        return Err(format!(
            "{what}: {} values is not {rows} x {src_w}",
            src.len()
        ));
    }
    if src_w == dst_w {
        return Ok(src.to_vec());
    }
    let mut out = vec![0.0f32; rows * dst_w];
    if src_w > dst_w {
        for r in 0..rows {
            let s = r * src_w;
            out[r * dst_w..(r + 1) * dst_w].copy_from_slice(&src[s..s + dst_w]);
        }
    } else {
        for r in 0..rows {
            let s = r * src_w;
            let d = r * dst_w;
            out[d..d + src_w].copy_from_slice(&src[s..s + src_w]);
            let last = src[s + src_w - 1];
            for k in src_w..dst_w {
                out[d + k] = last;
            }
        }
    }
    Ok(out)
}

/// Resize both dimensions of a square matrix, rows first then columns.
fn fit_square(src: &[f32], src_n: usize, dst_n: usize, what: &str) -> Result<Vec<f32>, String> {
    let (r, _) = resize_rows(src, src_n, dst_n, src_n, what)?;
    resize_cols(&r, dst_n, src_n, dst_n, what)
}

/// Convert an in-memory ATLASGPCKPT1 record into local `TransformerWeights`.
///
/// Reads nothing from disk and fabricates nothing: on any inconsistency it
/// returns `Err`, and the caller must then write no artifact at all. The
/// tokenizer is an input because which artifact serves is a policy decision
/// (see `serving_tokenizer`); tests pass a bare byte tokenizer since they never
/// exercise encoding.
pub fn convert_bytes(
    buf: &[u8],
    t4: T4Shape,
    local: &TransformerConfig,
    tokenizer: BpeTokenizer,
) -> Result<(TransformerWeights, ConvertReport), String> {
    if buf.len() < HEADER_LEN + TRAILER_LEN {
        return Err(format!(
            "file is {} bytes; an ATLASGPCKPT1 record needs at least {}",
            buf.len(),
            HEADER_LEN + TRAILER_LEN
        ));
    }
    if &buf[..CKPT_MAGIC.len()] != CKPT_MAGIC {
        return Err(format!(
            "bad magic: expected {:?}, got {:?}",
            String::from_utf8_lossy(CKPT_MAGIC),
            String::from_utf8_lossy(&buf[..CKPT_MAGIC.len()])
        ));
    }

    let mut c = Cursor::new(buf, CKPT_MAGIC.len());
    let version = c.u32("version")?;
    if version != CKPT_VERSION {
        return Err(format!(
            "unsupported checkpoint version {version} (this build reads {CKPT_VERSION})"
        ));
    }
    let step = c.u64("global step")?;
    let shard_tokens = c.u64("shard_tokens")?;
    let tensor_count = c.u64("tensor_count")? as usize;

    // ── GUARANTEE 1: the FILE's count decides the layout ─────────────────────
    // The old revision read this header field and threw it away, then walked with
    // a local constant. Deriving the layer count from the file means a 16-layer
    // T4 run needs no code change, and a 12-layer file can no longer be walked as
    // though it held 10.
    if tensor_count < FIXED_TENSORS {
        return Err(format!(
            "tensor_count {tensor_count} is below the {FIXED_TENSORS} non-layer tensors"
        ));
    }
    let rem = tensor_count - FIXED_TENSORS;
    if rem % TENSORS_PER_LAYER != 0 {
        return Err(format!(
            "tensor_count {tensor_count} does not fit the ATLASGPCKPT1 layout \
             ({FIXED_TENSORS} fixed + k*{TENSORS_PER_LAYER}); remainder {rem} is not \
             a multiple of {TENSORS_PER_LAYER}"
        ));
    }
    let layers_in_file = rem / TENSORS_PER_LAYER;

    // ── token_embeddings ─────────────────────────────────────────────────────
    let emb_full = c.tensor_of_len(t4.vocab * t4.d, "token_embeddings")?;

    // ── layers: CONSUME EVERY ONE, KEEP THE FIRST local.num_layers ───────────
    // THE FIX. The read count now comes from the file, so layers deeper than the
    // local model are still consumed and the stream stays aligned. Bounding the
    // READ by the local depth is precisely what desynced the old walk at layer 10.
    let mut layers: Vec<TransformerLayerWeights> = Vec::with_capacity(local.num_layers);
    for li in 0..layers_in_file {
        let tag = |n: &str| format!("layer[{li}].{n}");
        let rms1 = c.tensor_of_len(t4.d, &tag("rms1"))?;
        let rms2 = c.tensor_of_len(t4.d, &tag("rms2"))?;
        let wq = c.tensor_of_len(t4.d * t4.d, &tag("wq"))?;
        let wk = c.tensor_of_len(t4.d * t4.d, &tag("wk"))?;
        let wv = c.tensor_of_len(t4.d * t4.d, &tag("wv"))?;
        let wo = c.tensor_of_len(t4.d * t4.d, &tag("wo"))?;
        let w1_full = c.tensor_of_len(t4.d * t4.h, &tag("w1"))?;
        let w3_full = c.tensor_of_len(t4.d * t4.h, &tag("w3"))?;
        let w2_full = c.tensor_of_len(t4.h * t4.d, &tag("w2"))?;

        if li >= local.num_layers {
            continue; // consumed deliberately, then dropped
        }

        let rms1 = resize_cols(&rms1, 1, t4.d, local.embed_dim, &tag("rms1"))?;
        let rms2 = resize_cols(&rms2, 1, t4.d, local.embed_dim, &tag("rms2"))?;
        let wq = fit_square(&wq, t4.d, local.embed_dim, &tag("wq"))?;
        let wk = fit_square(&wk, t4.d, local.embed_dim, &tag("wk"))?;
        let wv = fit_square(&wv, t4.d, local.embed_dim, &tag("wv"))?;
        let wo = fit_square(&wo, t4.d, local.embed_dim, &tag("wo"))?;
        // ── AXIS ORDER MATTERS. See `LAYOUT_VERIFIED` above. ──────────────────
        // T4 `w1`/`w3` are (D, H) — indexed `d*H + h`, proven from `gemm_rm`'s
        // "op_b(B) is (k×n)" and from `cpu_forward_loss`. Local `w1[l*hdim + j]`
        // uses the SAME convention. Shrinking H therefore drops COLUMNS from each
        // of the D rows. The writer's `meta` tuple says (H, D); that is a label,
        // not a layout — trusting it here is what previously produced a matrix
        // that was silently wrong while every length check still passed.
        let w1 = resize_cols(&w1_full, t4.d, t4.h, local.hidden_dim, &tag("w1"))?;
        let w3 = resize_cols(&w3_full, t4.d, t4.h, local.hidden_dim, &tag("w3"))?;
        // T4 `w2` is (H, D) — indexed `h*D + d`, matching local `w2[l*d + j]`.
        // Shrinking H therefore drops ROWS.
        let (w2, _) = resize_rows(&w2_full, t4.h, local.hidden_dim, t4.d, &tag("w2"))?;

        layers.push(TransformerLayerWeights {
            rms1_weight: rms1,
            rms2_weight: rms2,
            wq,
            wk,
            wv,
            wo,
            w1,
            w2,
            w3,
        });
    }

    // ── rms_final_weight ─────────────────────────────────────────────────────
    let rms_final_full = c.tensor_of_len(t4.d, "rms_final_weight")?;
    let rms_final_weight =
        resize_cols(&rms_final_full, 1, t4.d, local.embed_dim, "rms_final_weight")?;

    // ── output_proj ──────────────────────────────────────────────────────────
    let out_full = c.tensor_of_len(t4.vocab * t4.d, "output_proj")?;

    // ── GUARANTEE 1 (the seal): the walk must land EXACTLY on the trailer ────
    let bytes_consumed = c.pos;
    let trailer_at = buf.len() - TRAILER_LEN;
    if bytes_consumed != trailer_at {
        let diff = bytes_consumed as i64 - trailer_at as i64;
        return Err(format!(
            "sovereign walk desync: {tensor_count} tensors consumed {bytes_consumed} bytes, \
             but the FNV trailer sits at {trailer_at} (file is {} bytes) — off by {diff:+}. \
             Refusing to emit an artifact.",
            buf.len()
        ));
    }

    // ── GUARANTEE 3: FNV integrity seal ──────────────────────────────────────
    let mut t = [0u8; 8];
    t.copy_from_slice(&buf[trailer_at..]);
    let trailer = u64::from_le_bytes(t);
    if trailer != c.hash {
        return Err(format!(
            "FNV integrity mismatch: file trailer {trailer:#018x} != recomputed {:#018x}. \
             The checkpoint is truncated or corrupted.",
            c.hash
        ));
    }

    // ── Vocabulary resize. Rows beyond the T4 vocab are COPIES of the last real
    //    row, which is reported rather than silently implied to be trained. ────
    let (token_embeddings, emb_padded) =
        resize_rows(&emb_full, t4.vocab, local.vocab_size, local.embed_dim, "token_embeddings")?;
    let (output_proj, out_padded) =
        resize_rows(&out_full, t4.vocab, local.vocab_size, local.embed_dim, "output_proj")?;

    let report = ConvertReport {
        step,
        shard_tokens,
        tensor_count,
        layers_in_file,
        layers_kept: layers.len(),
        fnv: c.hash,
        bytes_consumed,
        file_len: buf.len(),
        padded_vocab_rows: emb_padded.max(out_padded),
        dropped_ffn_units: t4.h.saturating_sub(local.hidden_dim),
    };

    let weights = TransformerWeights {
        config: TransformerConfig {
            vocab_size: local.vocab_size,
            embed_dim: local.embed_dim,
            hidden_dim: local.hidden_dim,
            seq_len: local.seq_len,
            num_layers: local.num_layers,
            num_heads: local.num_heads,
            head_dim: local.head_dim,
        },
        token_embeddings,
        layers,
        rms_final_weight,
        output_proj,
        tokenizer,
    };
    Ok((weights, report))
}

/// Load the tokenizer the converted artifact MUST ship with.
///
/// The T4 checkpoint was trained on 16k-BPE ids. `BpeTokenizer::new()` is a
/// 256-entry byte tokenizer with no merges, so serving with one feeds the model
/// raw byte ids it has never seen — garbage output indistinguishable from a
/// broken model (SPEC-serve-trained-ckpt, the one REQUIRED fix). Default is the
/// domain artifact the shard was packed with; `ATLAS_TOKENIZER` overrides it.
fn serving_tokenizer(local_vocab: usize) -> Result<BpeTokenizer, String> {
    const DEFAULT: &str =
        concat!(env!("CARGO_MANIFEST_DIR"), "/checkpoints/tokenizer_domain_v10.bin");
    let path = std::env::var("ATLAS_TOKENIZER").unwrap_or_else(|_| DEFAULT.to_string());
    let tok = BpeTokenizer::load(&path).map_err(|e| {
        format!(
            "cannot load serving tokenizer from {path}: {e} — set ATLAS_TOKENIZER to the \
             project BpeTokenizer artifact the training shard was packed with"
        )
    })?;
    if tok.merges.is_empty() {
        return Err(format!(
            "serving tokenizer {path} has NO merges — refusing: a byte-level tokenizer would \
             feed the checkpoint ids it was never trained on"
        ));
    }
    if tok.vocab.len() < local_vocab {
        return Err(format!(
            "serving tokenizer {path} has vocab {} < model vocab {local_vocab} — wrong artifact? \
             (production_tokenizer_16k.bin is vocab 2929 and must never serve this model)",
            tok.vocab.len()
        ));
    }
    let probe = "The quick brown fox jumps over the lazy dog.";
    if tok.decode(&tok.encode(probe)) != probe {
        return Err(format!(
            "serving tokenizer {path} failed the encode/decode round-trip on a plain ASCII probe"
        ));
    }
    Ok(tok)
}

/// Read `path` fully, convert in memory, and return the model with its report.
///
/// Nothing is written here. The caller decides whether to commit an artifact, and
/// only after this returns `Ok`. The serving tokenizer is loaded and verified
/// here, at the CLI boundary, so the pure conversion core stays disk-free.
pub fn convert_file(
    path: &Path,
    t4: T4Shape,
    local: &TransformerConfig,
) -> Result<(TransformerWeights, ConvertReport), String> {
    let buf = std::fs::read(path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    let tokenizer = serving_tokenizer(local.vocab_size)?;
    convert_bytes(&buf, t4, local, tokenizer)
}

/// Write `weights` to `out`, via a temp file in the same directory so a partial
/// write can never be mistaken for a finished artifact.
///
/// Returns the number of bytes written.
pub fn commit_atomically(weights: &TransformerWeights, out: &Path) -> Result<u64, String> {
    if let Some(dir) = out.parent() {
        if !dir.as_os_str().is_empty() {
            std::fs::create_dir_all(dir)
                .map_err(|e| format!("cannot create {}: {e}", dir.display()))?;
        }
    }
    let tmp: PathBuf = out.with_extension("bin.partial");
    let tmp_str = tmp
        .to_str()
        .ok_or_else(|| format!("non-UTF8 temp path: {}", tmp.display()))?;
    weights
        .save_to_file(tmp_str)
        .map_err(|e| format!("cannot write {}: {e}", tmp.display()))?;
    let bytes = std::fs::metadata(&tmp).map(|m| m.len()).unwrap_or(0);

    // On Windows a freshly written large file is frequently held open for a moment
    // by the OS itself (search indexer, anti-virus) and `MoveFileEx` then fails with
    // a sharing violation even though nothing in this process still holds a handle.
    // Observed on the first real 201 MB artifact. Retrying briefly is the standard
    // remedy; discarding a fully computed and verified artifact is not.
    //
    // A persistent failure is still reported as an error, and still leaves the
    // `.partial` in place so nothing verified is ever thrown away.
    let mut last: Option<std::io::Error> = None;
    for attempt in 0..12u64 {
        match std::fs::rename(&tmp, out) {
            Ok(()) => return Ok(bytes),
            Err(e) => {
                last = Some(e);
                std::thread::sleep(std::time::Duration::from_millis(40 * (attempt + 1)));
            }
        }
    }
    Err(format!(
        "cannot move {} into place at {} after 12 attempts: {}. The verified artifact \
         is intact at {} — rename it by hand; nothing was lost.",
        tmp.display(),
        out.display(),
        last.map(|e| e.to_string()).unwrap_or_else(|| "unknown".into()),
        tmp.display()
    ))
}

// ─────────────────────────────────────────────────────────────────────────────
// CLI
// ─────────────────────────────────────────────────────────────────────────────

/// Local config that keeps EVERY layer the file carries — the T4-exact geometry.
///
/// `TransformerConfig::default()` is the 10L/1536 deployment shape, whose
/// conversion surgery (drop 2 of 12 layers, 25% of FFN width) measured
/// eval 3.15 on T4 → 7.25 locally. `--full` converts into the file's own
/// geometry instead, so the served model IS the trained model; the price is a
/// ~35% larger artifact and ~1.6x slower CPU inference.
fn full_local_config(t4: T4Shape, layers_in_file: usize) -> TransformerConfig {
    let deploy = TransformerConfig::default();
    TransformerConfig {
        vocab_size: t4.vocab,
        embed_dim: t4.d,
        hidden_dim: t4.h,
        seq_len: deploy.seq_len,
        num_layers: layers_in_file,
        num_heads: deploy.num_heads,
        head_dim: deploy.head_dim,
    }
}

/// Read the file's OWN layer count from its header, so `--full` drops nothing.
///
/// tensor_count is the last u64 of the 40-byte header; layers =
/// (tensor_count - fixed) / per-layer. A count that cannot fit the layout is
/// refused here rather than surprising the walk later.
fn layers_in_file_of(path: &Path) -> Result<usize, String> {
    use std::io::Read;
    let mut f =
        std::fs::File::open(path).map_err(|e| format!("cannot open {}: {e}", path.display()))?;
    let mut header = [0u8; HEADER_LEN];
    f.read_exact(&mut header)
        .map_err(|e| format!("cannot read header of {}: {e}", path.display()))?;
    let tensor_count = u64::from_le_bytes(header[32..40].try_into().unwrap()) as usize;
    if tensor_count < FIXED_TENSORS + TENSORS_PER_LAYER
        || (tensor_count - FIXED_TENSORS) % TENSORS_PER_LAYER != 0
    {
        return Err(format!(
            "tensor_count {tensor_count} cannot fit {FIXED_TENSORS} fixed + N×{TENSORS_PER_LAYER} layer tensors"
        ));
    }
    Ok((tensor_count - FIXED_TENSORS) / TENSORS_PER_LAYER)
}

fn usage(prog: &str) -> ! {
    eprintln!("Usage: {prog} [--full] <t4-checkpoint.bin> [output.bin]");
    eprintln!();
    eprintln!("Converts an ATLASGPCKPT1 T4 checkpoint into the local");
    eprintln!("TransformerWeights bincode format.");
    eprintln!();
    eprintln!("  --full  convert into the file's OWN geometry (e.g. 12 layers, FFN");
    eprintln!("          2048) instead of the 10L/1536 deployment shape. NOTHING is");
    eprintln!("          dropped; artifact ~35% larger, CPU serving ~1.6x slower.");
    eprintln!();
    eprintln!("  * reads the whole file and converts in memory");
    eprintln!("  * walks the file's own tensor_count and must land on the FNV trailer");
    eprintln!("  * verifies the FNV-1a trailer over every w/m/v payload");
    eprintln!("  * writes only on success, via a .partial file and a rename");
    eprintln!();
    eprintln!("Default output: <input stem>.local.bin (--full: <input stem>.full.bin)");
    std::process::exit(2);
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let full = args.iter().any(|a| a == "--full");
    let positional: Vec<&String> = args
        .iter()
        .skip(1)
        .filter(|a| a.as_str() != "--full")
        .collect();
    if positional.is_empty() || positional.len() > 2 {
        usage(&args[0]);
    }

    let input = Path::new(positional[0]);
    if !input.exists() {
        eprintln!("✗ {} does not exist", input.display());
        std::process::exit(2);
    }

    // NOTE: the previous revision used `with_extension(".bin")`, which appends a
    // DOT to the extension and turned `atlas_ckpt.bin` into `atlas_ckpt..bin`.
    let output: PathBuf = if positional.len() == 2 {
        PathBuf::from(positional[1])
    } else {
        let stem = input
            .file_stem()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| "converted".to_string());
        let suffix = if full { "full" } else { "local" };
        input.with_file_name(format!("{stem}.{suffix}.bin"))
    };
    if output == input {
        eprintln!("✗ refusing to overwrite the input file {}", input.display());
        std::process::exit(2);
    }

    let t4 = T4Shape::SHIPPED;
    let local = if full {
        match layers_in_file_of(input) {
            Ok(layers) => {
                println!("  --full: keeping ALL {layers} layer(s) from the file (no capacity drop)");
                full_local_config(t4, layers)
            }
            Err(e) => {
                eprintln!("✗ {e}");
                std::process::exit(1);
            }
        }
    } else {
        TransformerConfig::default()
    };

    println!("Converting T4 checkpoint: {}", input.display());
    println!("  file  : T4    VOCAB={} D={} H={}", t4.vocab, t4.d, t4.h);
    println!(
        "  target: local VOCAB={} embed={} hidden={} layers={} heads={} ctx={}",
        local.vocab_size,
        local.embed_dim,
        local.hidden_dim,
        local.num_layers,
        local.num_heads,
        local.seq_len
    );

    // Conversion happens entirely here, in memory. Nothing is written until every
    // check has passed.
    let (weights, report) = match convert_file(input, t4, &local) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("✗ Conversion failed: {e}");
            eprintln!("  No artifact was written.");
            std::process::exit(1);
        }
    };

    // The tensor count, layer count and byte count below are MEASURED from the
    // file, not taken from a constant on either side.
    println!("  --- measured from the file ---");
    println!(
        "  step {} | shard_tokens {} | tensor_count {}",
        report.step, report.shard_tokens, report.tensor_count
    );
    println!(
        "  layers in file {} -> kept {}",
        report.layers_in_file, report.layers_kept
    );
    println!(
        "  consumed {} bytes + {} trailer = {} (file is {})",
        report.bytes_consumed,
        TRAILER_LEN,
        report.bytes_consumed + TRAILER_LEN,
        report.file_len
    );
    println!("  FNV-1a {:#018x} OK — walk landed exactly on the trailer", report.fnv);

    let fp = ArchitectureFingerprint::of(&weights);
    println!("  result: {}", fp.describe());
    println!(
        "  tokenizer: {} vocab entries, {} merges (empty byte-level would be 256 / 0)",
        weights.tokenizer.vocab.len(),
        weights.tokenizer.merges.len()
    );

    if report.padded_vocab_rows > 0 {
        println!(
            "  NOTE: {} vocabulary rows ({}+) are COPIES of the last real row, not trained\n\
             \x20       weights. Ids in that range will behave identically to id {}.",
            report.padded_vocab_rows,
            t4.vocab,
            t4.vocab - 1
        );
    }
    if report.dropped_ffn_units > 0 {
        println!(
            "  NOTE: {} FFN units were discarded (T4 H={} -> local hidden={}).",
            report.dropped_ffn_units, t4.h, local.hidden_dim
        );
    }
    if report.layers_in_file > report.layers_kept {
        println!(
            "  NOTE: {} T4 layer(s) were consumed and discarded (local depth {}).",
            report.layers_in_file - report.layers_kept,
            local.num_layers
        );
    }

    if !LAYOUT_VERIFIED {
        eprintln!();
        eprintln!("⚠  LAYOUT UNVERIFIED — this artifact must NOT be installed yet.");
        eprintln!("   Length checks cannot prove HOW the T4 tensors (declared w1/w3=(H,D),");
        eprintln!("   w2=(D,H)) correspond to the local access order (w1=(d,h), w2=(h,d)).");
        eprintln!("   Settle it with a forward-pass parity test against the T4 reference loss");
        eprintln!("   before promoting anything built by this tool.");
        eprintln!();
    }

    match commit_atomically(&weights, &output) {
        Ok(bytes) => {
            println!("✓ wrote {} ({bytes} bytes)", output.display());
            println!("  NOT installed. Inspect it, then copy it into place deliberately.");
        }
        Err(e) => {
            eprintln!("✗ Conversion succeeded but the artifact could not be written: {e}");
            std::process::exit(1);
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Regression tests
// ─────────────────────────────────────────────────────────────────────────────
//
// These build ATLASGPCKPT1 records in memory with a tiny T4 shape, so every
// guarantee is exercised without a 700 MB file or a GPU.
#[cfg(test)]
mod tests {
    use super::*;

    /// Small stand-in for the shipped T4 geometry. `h=6` deliberately exceeds the
    /// local `hidden_dim=4`, and `vocab=8` is exceeded by the local 16, so both the
    /// FFN resize and the vocabulary padding are on the hot path.
    const TINY: T4Shape = T4Shape { vocab: 8, d: 4, h: 6 };
    const TINY_LAYERS: usize = 12;

    fn local_cfg(layers: usize) -> TransformerConfig {
        TransformerConfig {
            vocab_size: 16,
            embed_dim: 4,
            hidden_dim: 4,
            seq_len: 8,
            num_layers: layers,
            num_heads: 2,
            head_dim: 2,
        }
    }

    /// Append one tensor as `[u64 len][w][m][v]`, folding w/m/v into `hash`.
    /// The length header is NOT hashed — matching `t4_ascent::save_checkpoint`.
    fn append_tensor(out: &mut Vec<u8>, hash: &mut u64, vals: &[f32]) {
        let len = vals.len();
        out.extend_from_slice(&(len as u64).to_le_bytes());
        let mut wbytes = Vec::with_capacity(len * 4);
        for v in vals {
            wbytes.extend_from_slice(&v.to_le_bytes());
        }
        *hash = fnv1a64(*hash, &wbytes);
        out.extend_from_slice(&wbytes);
        for _ in 0..2 {
            // m and v are zero in these fixtures; they are still hashed, because the
            // writer hashes them.
            let zeros = vec![0u8; len * 4];
            *hash = fnv1a64(*hash, &zeros);
            out.extend_from_slice(&zeros);
        }
    }

    /// `n` copies of `v` — the uniform fill used by most fixtures.
    fn fill(n: usize, v: f32) -> Vec<f32> {
        vec![v; n]
    }

    /// Test entry for the pure core: fixtures never exercise encoding, so the
    /// bare byte tokenizer is fine here.
    fn cvt(
        buf: &[u8],
        t4: T4Shape,
        local: &TransformerConfig,
    ) -> Result<(TransformerWeights, ConvertReport), String> {
        convert_bytes(buf, t4, local, BpeTokenizer::new())
    }

    /// A well-formed record. Each weight class carries a DISTINCT value so a
    /// mis-ordered read is visible in the output, not just in the lengths.
    fn synthetic_ckpt(t4: T4Shape, layers: usize, checksum_ok: bool) -> Vec<u8> {
        let mut out = Vec::new();
        let mut hash = FNV_SEED;
        out.extend_from_slice(CKPT_MAGIC);
        out.extend_from_slice(&CKPT_VERSION.to_le_bytes());
        out.extend_from_slice(&7u64.to_le_bytes()); // step
        out.extend_from_slice(&1234u64.to_le_bytes()); // shard_tokens
        let count = FIXED_TENSORS + layers * TENSORS_PER_LAYER;
        out.extend_from_slice(&(count as u64).to_le_bytes());

        // Layouts follow the PROVEN conventions (see `LAYOUT_VERIFIED`): w1/w3 are
        // (D, H), w2 is (H, D). The LENGTH is the same either way, which is exactly
        // why orientation can never be caught by a length check — only by arithmetic.
        append_tensor(&mut out, &mut hash, &fill(t4.vocab * t4.d, 0.25)); // token_embeddings
        for l in 0..layers {
            let lf = l as f32 + 1.0;
            append_tensor(&mut out, &mut hash, &fill(t4.d, lf)); // rms1
            append_tensor(&mut out, &mut hash, &fill(t4.d, lf)); // rms2
            append_tensor(&mut out, &mut hash, &fill(t4.d * t4.d, lf)); // wq
            append_tensor(&mut out, &mut hash, &fill(t4.d * t4.d, lf)); // wk
            append_tensor(&mut out, &mut hash, &fill(t4.d * t4.d, lf)); // wv
            append_tensor(&mut out, &mut hash, &fill(t4.d * t4.d, lf)); // wo
            append_tensor(&mut out, &mut hash, &fill(t4.d * t4.h, 2.0 * lf)); // w1 (D,H)
            append_tensor(&mut out, &mut hash, &fill(t4.d * t4.h, 2.5 * lf)); // w3 (D,H)
            append_tensor(&mut out, &mut hash, &fill(t4.h * t4.d, 3.0 * lf)); // w2 (H,D)
        }
        append_tensor(&mut out, &mut hash, &fill(t4.d, 1.0)); // rms_final_weight
        append_tensor(&mut out, &mut hash, &fill(t4.vocab * t4.d, 0.5)); // output_proj

        let trailer = if checksum_ok { hash } else { hash ^ 0xdead_beef };
        out.extend_from_slice(&trailer.to_le_bytes());
        out
    }

    #[test]
    fn the_walk_consumes_every_tensor_and_lands_on_the_trailer() {
        let buf = synthetic_ckpt(TINY, TINY_LAYERS, true);
        let (w, r) = cvt(&buf, TINY, &local_cfg(4)).expect("valid file must convert");

        assert_eq!(r.tensor_count, FIXED_TENSORS + TINY_LAYERS * TENSORS_PER_LAYER);
        assert_eq!(r.layers_in_file, TINY_LAYERS);
        // THE SEAL: the walk ended exactly where the trailer begins.
        assert_eq!(
            r.bytes_consumed + TRAILER_LEN,
            buf.len(),
            "the walk must consume up to the trailer and not one byte less"
        );
        assert_eq!(w.layers.len(), 4);
        assert_eq!(w.token_embeddings.len(), 16 * 4);
        assert_eq!(w.output_proj.len(), 16 * 4);
    }

    /// THE ORIGINAL BUG, in miniature: a file holding TWELVE layers converted
    /// into a model that wants TEN. The old walk read `min(12,10) = 10` layer
    /// groups and desynced, because layer 10's `rms1` is `d` wide and sailed
    /// through the `len == d` check meant for `rms_final`. The walk must now
    /// consume all 12 and keep 10.
    #[test]
    fn a_file_deeper_than_the_local_model_is_walked_to_the_end() {
        let buf = synthetic_ckpt(TINY, 12, true);
        let (w, r) = cvt(&buf, TINY, &local_cfg(10)).expect("depth must not desync");

        assert_eq!(r.layers_in_file, 12);
        assert_eq!(r.layers_kept, 10);
        assert_eq!(w.layers.len(), 10);
        assert_eq!(r.bytes_consumed + TRAILER_LEN, buf.len());
    }

    #[test]
    fn a_truncated_file_is_refused() {
        let buf = synthetic_ckpt(TINY, 2, true);
        assert!(buf.len() > 200, "fixture too small to cut meaningfully");
        for cut in [8usize, 40, 200, buf.len() - 1] {
            assert!(
                cvt(&buf[..cut], TINY, &local_cfg(2)).is_err(),
                "a file truncated to {cut} bytes must be refused"
            );
        }
    }

    #[test]
    fn an_fnv_mismatch_is_refused() {
        let buf = synthetic_ckpt(TINY, 2, false);
        let err = cvt(&buf, TINY, &local_cfg(2)).err().expect("a bad seal must refuse");
        assert!(err.contains("FNV"), "the error should name the seal, got: {err}");
    }

    #[test]
    fn a_bad_magic_is_refused() {
        let mut buf = synthetic_ckpt(TINY, 2, true);
        buf[0] = b'X';
        let err = cvt(&buf, TINY, &local_cfg(2)).err().expect("bad magic must refuse");
        assert!(err.contains("magic"), "got: {err}");
    }

    #[test]
    fn a_tensor_count_that_cannot_fit_the_layout_is_refused() {
        let mut buf = synthetic_ckpt(TINY, TINY_LAYERS, true);
        // tensor_count sits immediately before the first tensor's length header.
        let at = CKPT_MAGIC.len() + 4 + 8 + 8;
        buf[at..at + 8].copy_from_slice(&110u64.to_le_bytes());
        let err = cvt(&buf, TINY, &local_cfg(10)).err().expect("must refuse");
        assert!(err.contains("tensor_count"), "got: {err}");
    }

    #[test]
    fn vocabulary_padding_copies_the_last_real_row_and_reports_it() {
        let buf = synthetic_ckpt(TINY, 1, true);
        let (w, r) = cvt(&buf, TINY, &local_cfg(1)).expect("valid");

        assert_eq!(
            r.padded_vocab_rows, 8,
            "vocab 8 -> 16 must report 8 copied rows, not claim 16 trained ones"
        );
        let width = 4;
        let last_real = &w.token_embeddings[(TINY.vocab - 1) * width..TINY.vocab * width];
        for row in TINY.vocab..16 {
            assert_eq!(
                &w.token_embeddings[row * width..(row + 1) * width],
                last_real,
                "row {row} must be a copy of the last real row"
            );
        }
    }

    /// The old `w2` branch copied ONE element per row
    /// (`w2[h*T4_D] = w2_full[h*T4_D]`), leaving 99.80% of the FFN down-projection
    /// at 0.0 while still producing a vector of the CORRECT length — so no length
    /// check could ever see it. Under the shipped geometry that is 1,535 of every
    /// 1,536 values silently lost.
    #[test]
    fn the_down_projection_is_not_left_at_zero() {
        let buf = synthetic_ckpt(TINY, 1, true);
        let (w, _) = cvt(&buf, TINY, &local_cfg(1)).expect("valid");
        let w2 = &w.layers[0].w2;

        assert_eq!(w2.len(), 4 * 4, "w2 must be local hidden x embed");
        let zeros = w2.iter().filter(|v| **v == 0.0).count();
        assert_eq!(zeros, 0, "the down-projection must not be silently zeroed");
        // Layer 0's w2 carries 3.0 in every position (see the fixture).
        assert!(
            w2.iter().all(|v| (*v - 3.0).abs() < 1e-6),
            "w2 values were mangled: {w2:?}"
        );
    }

    #[test]
    fn weight_classes_arrive_in_the_writers_order() {
        let buf = synthetic_ckpt(TINY, 1, true);
        let (w, _) = cvt(&buf, TINY, &local_cfg(1)).expect("valid");
        let l = &w.layers[0];

        // Fixture values for layer 0: wq/rms1 = 1.0, w1 = 2.0, w3 = 2.5, w2 = 3.0.
        let all = |v: &[f32], want: f32, name: &str| {
            assert!(
                v.iter().all(|x| (*x - want).abs() < 1e-6),
                "{name} slot holds the wrong tensor: {v:?}"
            );
        };
        all(&l.wq, 1.0, "wq");
        all(&l.w1, 2.0, "w1");
        all(&l.w3, 2.5, "w3");
        all(&l.w2, 3.0, "w2");
    }

    /// A one-layer checkpoint carrying EXPLICIT `w1`/`w3`/`w2` values, so element
    /// identity — not merely per-tensor uniformity — can be tested.
    fn ckpt_with_ffn(t4: T4Shape, w1: &[f32], w3: &[f32], w2: &[f32]) -> Vec<u8> {
        let mut out = Vec::new();
        let mut hash = FNV_SEED;
        out.extend_from_slice(CKPT_MAGIC);
        out.extend_from_slice(&CKPT_VERSION.to_le_bytes());
        out.extend_from_slice(&7u64.to_le_bytes());
        out.extend_from_slice(&1234u64.to_le_bytes());
        out.extend_from_slice(&((FIXED_TENSORS + TENSORS_PER_LAYER) as u64).to_le_bytes());

        // Writer order: rms1, rms2, wq, wk, wv, wo, w1, w3, w2.
        append_tensor(&mut out, &mut hash, &fill(t4.vocab * t4.d, 0.25));
        append_tensor(&mut out, &mut hash, &fill(t4.d, 1.0));
        append_tensor(&mut out, &mut hash, &fill(t4.d, 1.0));
        append_tensor(&mut out, &mut hash, &fill(t4.d * t4.d, 0.1));
        append_tensor(&mut out, &mut hash, &fill(t4.d * t4.d, 0.1));
        append_tensor(&mut out, &mut hash, &fill(t4.d * t4.d, 0.1));
        append_tensor(&mut out, &mut hash, &fill(t4.d * t4.d, 0.1));
        append_tensor(&mut out, &mut hash, w1);
        append_tensor(&mut out, &mut hash, w3);
        append_tensor(&mut out, &mut hash, w2);
        append_tensor(&mut out, &mut hash, &fill(t4.d, 1.0));
        append_tensor(&mut out, &mut hash, &fill(t4.vocab * t4.d, 0.5));

        out.extend_from_slice(&hash.to_le_bytes());
        out
    }

    /// THE MATHEMATICAL IDENTITY. This is the answer to "transposed or truncated?".
    ///
    /// A transposed matrix keeps every length, so the walk, the FNV seal and the shape
    /// cross-check all pass on one. Only ARITHMETIC can decide. This evaluates one FFN
    /// layer twice — once through the T4 convention on the original (D,H) / (H,D)
    /// tensors, once through the local convention on the tensors the converter actually
    /// produced — and requires the retained units to agree. Every element carries a
    /// distinct value, so a wrong axis cannot cancel out.
    #[test]
    fn the_converted_ffn_matches_the_t4_reference_identity() {
        let t4 = TINY; // d = 4, h = 6
        let local = local_cfg(1); // hidden_dim = 4, so H really shrinks 6 -> 4
        let (d, h_t4, h_lo) = (t4.d, t4.h, local.hidden_dim);

        // Distinct per (row, col).
        let w1_t4: Vec<f32> = (0..d * h_t4)
            .map(|i| {
                let (r, c) = (i / h_t4, i % h_t4);
                (r as f32 + 1.0) * 100.0 + (c as f32 + 1.0)
            })
            .collect();
        let w3_t4: Vec<f32> = w1_t4.iter().map(|v| v * 0.5).collect();
        let w2_t4: Vec<f32> = (0..h_t4 * d)
            .map(|i| {
                let (r, c) = (i / d, i % d);
                (r as f32 + 1.0) * 10.0 + (c as f32 + 1.0)
            })
            .collect();

        let buf = ckpt_with_ffn(t4, &w1_t4, &w3_t4, &w2_t4);
        let (w, _) = cvt(&buf, t4, &local).expect("conversion must succeed");
        let layer = &w.layers[0];

        let n2: Vec<f32> = vec![0.3, -1.2, 0.7, 2.1]; // one row of post-norm activations

        // ── w1: T4 (D,H) `[d*H + h]` vs local (d,h) `[l*hdim + j]` ─────────────
        let mut g_t4 = vec![0.0f32; h_t4];
        for j in 0..h_t4 {
            for l in 0..d {
                g_t4[j] += n2[l] * w1_t4[l * h_t4 + j];
            }
        }
        let mut g_lo = vec![0.0f32; h_lo];
        for j in 0..h_lo {
            for l in 0..d {
                g_lo[j] += n2[l] * layer.w1[l * h_lo + j];
            }
        }
        for j in 0..h_lo {
            assert!(
                (g_lo[j] - g_t4[j]).abs() < 1e-2,
                "w1 hidden unit {j}: t4={} local={} — the H-shrink hit the wrong axis, \
                 or the matrix was transposed",
                g_t4[j],
                g_lo[j]
            );
        }

        // ── w3: same orientation as w1 ─────────────────────────────────────────
        let mut u_t4 = vec![0.0f32; h_t4];
        for j in 0..h_t4 {
            for l in 0..d {
                u_t4[j] += n2[l] * w3_t4[l * h_t4 + j];
            }
        }
        let mut u_lo = vec![0.0f32; h_lo];
        for j in 0..h_lo {
            for l in 0..d {
                u_lo[j] += n2[l] * layer.w3[l * h_lo + j];
            }
        }
        for j in 0..h_lo {
            assert!(
                (u_lo[j] - u_t4[j]).abs() < 1e-2,
                "w3 hidden unit {j}: t4={} local={}",
                u_t4[j],
                u_lo[j]
            );
        }

        // ── w2: T4 (H,D) `[h*D + d]` -> local (h,D), by dropping ROWS ───────────
        let gate_t4: Vec<f32> = (0..h_t4).map(|j| 0.5 * (j as f32 + 1.0)).collect();

        let mut x_t4 = vec![0.0f32; d]; // all six hidden units
        for j in 0..h_t4 {
            for l in 0..d {
                x_t4[l] += gate_t4[j] * w2_t4[j * d + l];
            }
        }
        let mut x_t4_kept = vec![0.0f32; d]; // only the units the local model retains
        for j in 0..h_lo {
            for l in 0..d {
                x_t4_kept[l] += gate_t4[j] * w2_t4[j * d + l];
            }
        }
        let mut x_lo = vec![0.0f32; d];
        for j in 0..h_lo {
            for l in 0..d {
                x_lo[l] += gate_t4[j] * layer.w2[j * d + l];
            }
        }
        for l in 0..d {
            assert!(
                (x_lo[l] - x_t4_kept[l]).abs() < 1e-2,
                "w2 output dim {l}: local={} t4(retained units)={} — wrong axis on the \
                 down-projection",
                x_lo[l],
                x_t4_kept[l]
            );
        }
        // Guard against a vacuous test: the dropped units must actually matter, or the
        // comparison above would pass no matter which units were kept.
        assert!(
            (0..d).any(|l| (x_t4[l] - x_t4_kept[l]).abs() > 1e-3),
            "the fixture must depend on the dropped hidden units, otherwise this proves nothing"
        );
    }
}









