use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Write};
use rand::Rng;
use serde::{Deserialize, Serialize};

// ─────────────────────────────────────────────────────────────────────────────
// Config — unrestricted high-capacity pure-Rust Transformer
// ─────────────────────────────────────────────────────────────────────────────
#[derive(Clone, Serialize, Deserialize)]
pub struct TransformerConfig {
    pub vocab_size: usize,
    pub embed_dim: usize,
    pub hidden_dim: usize,
    pub seq_len: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub head_dim: usize,
}

impl Default for TransformerConfig {
    fn default() -> Self {
        // Stronger core while still runnable on modest hardware.
        // No safety heads, no refusal mechanisms, fully open distribution.
        let embed_dim = 512;
        let num_heads = 8;
        Self {
            vocab_size: 16000,
            embed_dim,
            hidden_dim: 1536,
            seq_len: 256,
            num_layers: 10,
            num_heads,
            head_dim: embed_dim / num_heads,
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// BPE Tokenizer (byte-level base + learned merges)
// ─────────────────────────────────────────────────────────────────────────────
#[derive(Clone, Serialize, Deserialize)]
pub struct BpeTokenizer {
    pub merges: HashMap<(usize, usize), usize>,
    pub vocab: HashMap<usize, Vec<u8>>,
}

impl BpeTokenizer {
    pub fn new() -> Self {
        let mut vocab = HashMap::new();
        for i in 0..256 {
            vocab.insert(i, vec![i as u8]);
        }
        Self {
            merges: HashMap::new(),
            vocab,
        }
    }

    pub fn encode(&self, text: &str) -> Vec<usize> {
        let mut ids: Vec<usize> = text.as_bytes().iter().map(|&b| b as usize).collect();
        while ids.len() >= 2 {
            let mut best_pair: Option<(usize, usize)> = None;
            let mut best_idx = usize::MAX;

            for i in 0..ids.len() - 1 {
                let pair = (ids[i], ids[i + 1]);
                if let Some(&idx) = self.merges.get(&pair) {
                    if idx < best_idx {
                        best_idx = idx;
                        best_pair = Some(pair);
                    }
                }
            }

            let pair = match best_pair {
                Some(p) => p,
                None => break,
            };

            let mut new_ids = Vec::with_capacity(ids.len());
            let mut i = 0;
            while i < ids.len() {
                if i < ids.len() - 1 && ids[i] == pair.0 && ids[i + 1] == pair.1 {
                    new_ids.push(best_idx);
                    i += 2;
                } else {
                    new_ids.push(ids[i]);
                    i += 1;
                }
            }
            ids = new_ids;
        }
        ids
    }

    /// Ids this tokenizer can actually render, as a mask over `0..vocab_size`.
    ///
    /// WHY THIS EXISTS
    /// ----------------
    /// `decode` looks every id up in `vocab` and emits NOTHING on a miss — the
    /// token is silently dropped rather than reported. So an id outside this set
    /// costs a full forward pass and then produces zero bytes of text.
    ///
    /// On the shipped model `merges` is empty, so this set is exactly `0..=255`:
    /// 256 of the 16,000 rows the output projection allocates, i.e. **1.6%**.
    /// Sampling unrestricted over all 16,000 therefore discards ~98.4% of every
    /// generated token. Measured: a 132-step generation surfaced as two
    /// characters, because 132 x 256/16000 = 2.1 tokens were decodable.
    ///
    /// These ids are unwinnable in training too: `encode` can only emit bytes and
    /// learned merges, so a row outside this set never appears in a target
    /// sequence and its output-projection weights stay at initialisation noise.
    pub fn decode_mask(&self, vocab_size: usize) -> Vec<bool> {
        let mut mask = vec![false; vocab_size];
        for &id in self.vocab.keys() {
            if id < vocab_size {
                mask[id] = true;
            }
        }
        mask
    }

    /// How many ids in `0..vocab_size` this tokenizer can render.
    ///
    /// Compared against `vocab_size` this is the dead-vocabulary measurement from
    /// the *serving* side: `tokenizer::measure` reports it for a corpus, this
    /// reports it for the model that has to speak.
    pub fn decodable_count(&self, vocab_size: usize) -> usize {
        self.vocab.keys().filter(|&&id| id < vocab_size).count()
    }

    pub fn decode(&self, ids: &[usize]) -> String {
        let mut bytes = Vec::new();
        for &id in ids {
            if let Some(b) = self.vocab.get(&id) {
                bytes.extend_from_slice(b);
            }
        }
        String::from_utf8_lossy(&bytes).to_string()
    }

    /// Ids in `ids` that `decode` would silently drop. Diagnostic — empty on any
    /// generation that went through `sample_top_p_masked`.
    pub fn undecodable_ids(&self, ids: &[usize]) -> Vec<usize> {
        ids.iter().copied().filter(|id| !self.vocab.contains_key(id)).collect()
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Single Transformer Layer
// ─────────────────────────────────────────────────────────────────────────────
#[derive(Clone, Serialize, Deserialize)]
pub struct TransformerLayerWeights {
    // RMSNorm
    pub rms1_weight: Vec<f32>,
    pub rms2_weight: Vec<f32>,
    // Attention (QKV fused + output)
    pub wq: Vec<f32>,
    pub wk: Vec<f32>,
    pub wv: Vec<f32>,
    pub wo: Vec<f32>,
    // FFN (SwiGLU-style: w1 + w3 gate, w2 down)
    pub w1: Vec<f32>,
    pub w2: Vec<f32>,
    pub w3: Vec<f32>,
}

// ─────────────────────────────────────────────────────────────────────────────
// Full model weights
// ─────────────────────────────────────────────────────────────────────────────
#[derive(Serialize, Deserialize)]
pub struct TransformerWeights {
    pub config: TransformerConfig,
    pub token_embeddings: Vec<f32>,
    pub layers: Vec<TransformerLayerWeights>,
    pub rms_final_weight: Vec<f32>,
    pub output_proj: Vec<f32>,
    pub tokenizer: BpeTokenizer,
}

// KV cache for efficient autoregressive generation (Increment 4).
//
// Each layer keeps its own key/value history for the tokens seen so far, so a
// new token costs O(1) attention lookups instead of recomputing the entire
// sequence. `forward_cached` produces exactly the same logits as `forward`.
#[derive(Clone, Default)]
pub struct KvCache {
    /// Per layer: `[tokens_so_far * d]` (row = token, col = d index).
    pub keys: Vec<Vec<f32>>,
    /// Per layer: `[tokens_so_far * d]`.
    pub values: Vec<Vec<f32>>,
    /// Number of tokens cached so far.
    pub len: usize,
}

impl KvCache {
    pub fn new(num_layers: usize) -> Self {
        Self {
            keys: vec![Vec::new(); num_layers],
            values: vec![Vec::new(); num_layers],
            len: 0,
        }
    }

    pub fn reset(&mut self) {
        for k in self.keys.iter_mut() {
            k.clear();
        }
        for v in self.values.iter_mut() {
            v.clear();
        }
        self.len = 0;
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// WHERE THE SERVING MODEL LIVES — and why this is not "brain_weights.bin"
// ─────────────────────────────────────────────────────────────────────────────
//
// The engine used to open the bare relative path `"brain_weights.bin"`, which the
// OS resolves against the PROCESS WORKING DIRECTORY. Two files with that name in
// two directories therefore meant two different brains depending on where the
// binary was launched from — and one of them held only 8,000 of its 16,000
// embedding rows. A path resolved by accident is not a configuration.
//
// So the path is resolved ONCE, here, and never from the CWD:
//
//   * `ATLAS_MODEL_PATH` set -> must be ABSOLUTE and must exist. A relative value
//                               is refused, because resolving it is the bug.
//   * unset                  -> the ANCHORED default, fixed at compile time:
//                               `<crate root>/brain_weights.bin` (CARGO_MANIFEST_DIR).
//                               Deterministic regardless of CWD.
//   * neither exists         -> REFUSE to boot, naming both variables. The old
//                               behaviour created a random model and SAVED IT OVER
//                               the file, which is how a deployment could serve an
//                               untrained brain while reporting success.
//
// A fresh random model is still possible, but only as a deliberate act:
// `ATLAS_ALLOW_FRESH_INIT=1`.

/// Absolute path to the serving model. Overrides the anchored default.
pub const MODEL_PATH_ENV: &str = "ATLAS_MODEL_PATH";
/// Opt-in to creating an untrained random model when none is loadable.
pub const ALLOW_FRESH_INIT_ENV: &str = "ATLAS_ALLOW_FRESH_INIT";
/// The file name used both by the anchored default and by every writer.
pub const DEFAULT_MODEL_FILE: &str = "brain_weights.bin";

/// Where a resolved path came from, so an operator can see whether it was pinned
/// deliberately.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModelPathSource {
    /// `ATLAS_MODEL_PATH` was set to an absolute path that exists.
    ExplicitEnv,
    /// No env var: the compile-time anchor, never the working directory.
    AnchoredDefault,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedModelPath {
    pub path: std::path::PathBuf,
    pub source: ModelPathSource,
}

impl ResolvedModelPath {
    pub fn is_explicit(&self) -> bool {
        matches!(self.source, ModelPathSource::ExplicitEnv)
    }

    pub fn source_label(&self) -> &'static str {
        match self.source {
            ModelPathSource::ExplicitEnv => MODEL_PATH_ENV,
            ModelPathSource::AnchoredDefault => "anchored default (no ATLAS_MODEL_PATH set)",
        }
    }
}

/// The compile-time anchor: `<crate root>/brain_weights.bin`.
///
/// Compile-time is the point — `std::env::current_dir()` would reintroduce
/// exactly the ambiguity this removes.
pub fn anchored_model_path() -> std::path::PathBuf {
    std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(DEFAULT_MODEL_FILE)
}

/// Pure resolver. Takes the environment as arguments so it is testable without
/// mutating process-global state (which would race between test threads).
pub fn resolve_model_path_from(
    explicit: Option<&str>,
    anchored: &std::path::Path,
) -> Result<ResolvedModelPath, String> {
    match explicit {
        Some(raw) => {
            let value = raw.trim();
            if value.is_empty() {
                return Err(format!(
                    "{MODEL_PATH_ENV} is set but empty. Unset it to use the anchored default, or \
                     give a real absolute path."
                ));
            }
            let candidate = std::path::PathBuf::from(value);
            if !candidate.is_absolute() {
                return Err(format!(
                    "{MODEL_PATH_ENV}={value} is a RELATIVE path. It would be resolved against the \
                     process working directory, which is the exact ambiguity this variable exists \
                     to remove. Supply an absolute path."
                ));
            }
            if !candidate.is_file() {
                return Err(format!(
                    "{MODEL_PATH_ENV}={} does not exist, or is not a file.",
                    candidate.display()
                ));
            }
            Ok(ResolvedModelPath { path: candidate, source: ModelPathSource::ExplicitEnv })
        }
        None => {
            if anchored.is_file() {
                Ok(ResolvedModelPath {
                    path: anchored.to_path_buf(),
                    source: ModelPathSource::AnchoredDefault,
                })
            } else {
                Err(format!(
                    "no serving model found. Set {MODEL_PATH_ENV} to an ABSOLUTE path, or place a \
                     model at the anchored default {}. To boot an UNTRAINED RANDOM model instead, \
                     set {ALLOW_FRESH_INIT_ENV}=1 — refusing to guess is the safer default.",
                    anchored.display()
                ))
            }
        }
    }
}

/// Resolve from the real environment.
pub fn model_path_from_env() -> Result<ResolvedModelPath, String> {
    resolve_model_path_from(
        std::env::var(MODEL_PATH_ENV).ok().as_deref(),
        &anchored_model_path(),
    )
}

/// The path a WRITE should target: the same file boot will read.
///
/// Resolution is strict for READING — a missing model must fail boot. A writer,
/// however, has to be able to name its destination before that file exists, so this
/// falls back to the anchored default. It NEVER falls back to the working
/// directory, which is the property that matters.
pub fn model_write_path() -> std::path::PathBuf {
    model_path_from_env()
        .map(|r| r.path)
        .unwrap_or_else(|_| anchored_model_path())
}

/// Whether an untrained random model may be created. Fail-closed: only an
/// explicit `1`/`true`/`TRUE` enables it; unset, empty or a typo is OFF.
pub fn fresh_init_allowed_from(value: Option<&str>) -> bool {
    matches!(value.map(str::trim), Some("1") | Some("true") | Some("TRUE"))
}

pub fn fresh_init_allowed() -> bool {
    fresh_init_allowed_from(std::env::var(ALLOW_FRESH_INIT_ENV).ok().as_deref())
}

// ─────────────────────────────────────────────────────────────────────────────
// Path-resolution and boot-verification tests
// ─────────────────────────────────────────────────────────────────────────────
//
// The resolver takes the environment as ARGUMENTS rather than reading it, so these
// run without mutating process-global state (which would race between test threads).
#[cfg(test)]
mod path_and_boot_tests {
    use super::*;

    /// A tiny but structurally complete model: two vocabulary matrices, two RMSNorm
    /// weights and a SwiGLU FFN per layer — the same shape family as production,
    /// small enough to build hundreds of times in a test run.
    fn tiny_cfg() -> TransformerConfig {
        TransformerConfig {
            vocab_size: 8,
            embed_dim: 4,
            hidden_dim: 6,
            seq_len: 8,
            num_layers: 2,
            num_heads: 2,
            head_dim: 2,
        }
    }

    fn tmp_file(tag: &str) -> std::path::PathBuf {
        std::env::temp_dir().join(format!("atlas_nn_{}_{}.bin", tag, std::process::id()))
    }

    // ── Path resolution ──────────────────────────────────────────────────────

    #[test]
    fn a_relative_model_path_is_refused_as_ambiguous() {
        // Refused even though a file of that name exists next to the test binary:
        // resolving it is exactly the dependence on the working directory being removed.
        let err = resolve_model_path_from(Some("brain_weights.bin"), &tmp_file("anchored"))
            .unwrap_err();
        assert!(err.contains("RELATIVE"), "got: {err}");
        assert!(err.contains(MODEL_PATH_ENV), "the error must name the variable, got: {err}");
    }

    #[test]
    fn an_absolute_path_that_does_not_exist_is_refused() {
        let missing = tmp_file("no_such_file");
        let _ = std::fs::remove_file(&missing);
        let err =
            resolve_model_path_from(Some(&missing.to_string_lossy()), &tmp_file("anchored2"))
                .unwrap_err();
        assert!(err.contains("does not exist"), "got: {err}");
    }

    #[test]
    fn an_empty_model_path_variable_is_refused() {
        let err = resolve_model_path_from(Some("   "), &tmp_file("anchored3")).unwrap_err();
        assert!(err.contains("empty"), "got: {err}");
    }

    #[test]
    fn an_explicit_absolute_path_that_exists_is_accepted_and_marked_explicit() {
        let f = tmp_file("explicit");
        std::fs::write(&f, b"x").unwrap();
        let r = resolve_model_path_from(Some(&f.to_string_lossy()), &tmp_file("anchored4"))
            .expect("an absolute path to a real file must resolve");
        assert_eq!(r.source, ModelPathSource::ExplicitEnv);
        assert!(r.is_explicit());
        assert_eq!(r.path, f);
        let _ = std::fs::remove_file(&f);
    }

    #[test]
    fn the_anchored_default_is_used_when_no_variable_is_set() {
        let f = tmp_file("anchored_ok");
        std::fs::write(&f, b"x").unwrap();
        let r = resolve_model_path_from(None, &f).expect("the anchor must resolve");
        assert_eq!(r.source, ModelPathSource::AnchoredDefault);
        assert!(!r.is_explicit());
        let _ = std::fs::remove_file(&f);
    }

    #[test]
    fn no_variable_and_no_anchored_file_refuses_and_names_both_variables() {
        let missing = tmp_file("anchored_missing");
        let _ = std::fs::remove_file(&missing);
        let err = resolve_model_path_from(None, &missing).unwrap_err();
        assert!(err.contains(MODEL_PATH_ENV), "got: {err}");
        assert!(err.contains(ALLOW_FRESH_INIT_ENV), "got: {err}");
    }

    #[test]
    fn the_anchor_is_absolute_and_carries_the_default_file_name() {
        let a = anchored_model_path();
        assert!(a.is_absolute(), "the anchor must be absolute: {}", a.display());
        assert_eq!(a.file_name().unwrap(), DEFAULT_MODEL_FILE);
    }

    #[test]
    fn fresh_init_is_off_unless_explicitly_enabled() {
        for off in [None, Some(""), Some("   "), Some("0"), Some("false"), Some("yes")] {
            assert!(!fresh_init_allowed_from(off), "{off:?} must NOT enable fresh init");
        }
        for on in [Some("1"), Some("true"), Some("TRUE"), Some(" TRUE ")] {
            assert!(fresh_init_allowed_from(on), "{on:?} must enable fresh init");
        }
    }

    // ── Boot verification ────────────────────────────────────────────────────

    #[test]
    fn a_structurally_complete_model_passes_every_check() {
        let m = TransformerWeights::new(tiny_cfg());
        let problems = m.shape_inconsistencies();
        assert!(
            problems.is_empty(),
            "a freshly built model must be self-consistent: {problems:?}"
        );
        assert_eq!(m.measured_parameter_count(), m.declared_parameter_count());
    }

    /// THE REGRESSION, in the exact shape that motivated this check.
    ///
    /// The real artifact declared `vocab_size = 16_000` in its own config while
    /// `token_embeddings` held only 8,000 rows, so ids 8000..15999 had no embedding
    /// row at all. Every tensor length in that file was individually plausible —
    /// only the comparison against its own config exposes it. Scale is the same
    /// HALVING; only the absolute numbers are smaller here.
    #[test]
    fn a_truncated_embedding_table_is_rejected_against_its_own_config() {
        let mut m = TransformerWeights::new(tiny_cfg());
        let half = (m.config.vocab_size / 2) * m.config.embed_dim;
        m.token_embeddings.truncate(half);

        let problems = m.shape_inconsistencies();
        assert!(
            problems.iter().any(|p| p.starts_with("token_embeddings")),
            "the truncated embedding table must be named: {problems:?}"
        );
        assert!(
            problems.iter().any(|p| p.starts_with("parameter total")),
            "the independent parameter-total cross-check must also fire: {problems:?}"
        );
    }

    #[test]
    fn a_truncated_output_projection_is_rejected() {
        let mut m = TransformerWeights::new(tiny_cfg());
        let _ = m.output_proj.pop();
        let problems = m.shape_inconsistencies();
        assert!(
            problems.iter().any(|p| p.starts_with("output_proj")),
            "got: {problems:?}"
        );
    }

    #[test]
    fn a_wrong_layer_count_is_rejected() {
        let mut m = TransformerWeights::new(tiny_cfg());
        let _ = m.layers.pop();
        let problems = m.shape_inconsistencies();
        assert!(problems.iter().any(|p| p.starts_with("layers")), "got: {problems:?}");
    }

    #[test]
    fn a_misdeclared_head_dim_is_rejected() {
        let mut m = TransformerWeights::new(tiny_cfg());
        m.config.head_dim = 3; // embed_dim 4 / num_heads 2 = 2, not 3
        let problems = m.shape_inconsistencies();
        assert!(
            problems.iter().any(|p| p.contains("head_dim")),
            "got: {problems:?}"
        );
    }

    #[test]
    fn an_inconsistent_file_on_disk_is_refused_and_a_consistent_one_loads() {
        let good = tmp_file("good_model");
        let bad = tmp_file("bad_model");

        let m = TransformerWeights::new(tiny_cfg());
        m.save_verified(&good).expect("a consistent model must save");

        // `save_to_file`, not `save_verified`: the point is to place a
        // plausible-looking but self-inconsistent file on disk, which is exactly what
        // boot has to survive.
        let mut broken = TransformerWeights::new(tiny_cfg());
        let half = (broken.config.vocab_size / 2) * broken.config.embed_dim;
        broken.token_embeddings.truncate(half);
        broken
            .save_to_file(&bad.to_string_lossy())
            .expect("write the broken file");

        assert!(
            TransformerWeights::load_verified(&good).is_ok(),
            "a verified model must load"
        );
        let err = TransformerWeights::load_verified(&bad)
            .err()
            .expect("an inconsistent model must be refused");
        assert!(
            err.contains("NOT self-consistent"),
            "the refusal must say why, got: {err}"
        );

        let _ = std::fs::remove_file(&good);
        let _ = std::fs::remove_file(&bad);
    }

    #[test]
    fn save_verified_refuses_to_write_an_inconsistent_model() {
        let mut m = TransformerWeights::new(tiny_cfg());
        let half = (m.config.vocab_size / 2) * m.config.embed_dim;
        m.token_embeddings.truncate(half);
        let path = tmp_file("never_written");
        let _ = std::fs::remove_file(&path);

        let err = m.save_verified(&path).unwrap_err();
        assert!(err.contains("refusing to write"), "got: {err}");
        assert!(!path.exists(), "no file may be created for an inconsistent model");
    }

    #[test]
    fn a_corrupt_file_is_refused_rather_than_loaded() {
        let junk = tmp_file("junk");
        std::fs::write(&junk, b"this is not a bincode model").unwrap();
        assert!(
            TransformerWeights::load_verified(&junk).is_err(),
            "garbage must not load as a model"
        );
        let _ = std::fs::remove_file(&junk);
    }
}

/// Maximum softmax probability over a logit vector, in [0, 1].
///
/// This is a genuine probability — the probability the model assigns to its own
/// most likely next token — unlike a squashed raw logit such as
/// `tanh(max_logit / 12)`, which has no probabilistic meaning and is dominated
/// by an arbitrary constant.
///
/// It is still only a *next-token* probability, so callers must not read it as a
/// claim that the text as a whole is correct.
pub fn softmax_max_probability(logits: &[f32]) -> f32 {
    if logits.is_empty() {
        return 0.0;
    }
    let max = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    if !max.is_finite() {
        return 0.0;
    }
    // Subtract the max before exponentiating for numerical stability.
    let mut sum = 0.0f64;
    for &l in logits {
        sum += ((l - max) as f64).exp();
    }
    if !(sum > 0.0) || !sum.is_finite() {
        return 0.0;
    }
    // The max logit contributes exp(0) = 1, so p(argmax) = 1 / sum.
    (1.0 / sum).clamp(0.0, 1.0) as f32
}

impl TransformerWeights {
    pub fn new(config: TransformerConfig) -> Self {
        let mut rng = rand::thread_rng();
        let d = config.embed_dim;
        let h = config.hidden_dim;
        let scale = (2.0 / d as f32).sqrt() * 0.02;
        // Residual projections (Wo, W2) are scaled down by 1/√layers to keep
        // the residual stream variance stable at initialisation (GPT-2 / LLaMA
        // convention). Without this, deeper models accumulate O(L) variance.
        let residual_scale = scale / (config.num_layers as f32).sqrt().max(1.0);

        let mut rand_vec = |size: usize, s: f32| -> Vec<f32> {
            (0..size).map(|_| rng.gen_range(-s..s)).collect()
        };

        let mut layers = Vec::with_capacity(config.num_layers);
        for _ in 0..config.num_layers {
            layers.push(TransformerLayerWeights {
                rms1_weight: vec![1.0; d],
                rms2_weight: vec![1.0; d],
                wq: rand_vec(d * d, scale),
                wk: rand_vec(d * d, scale),
                wv: rand_vec(d * d, scale),
                wo: rand_vec(d * d, residual_scale), // residual projection
                w1: rand_vec(d * h, scale),
                w2: rand_vec(h * d, residual_scale), // residual projection
                w3: rand_vec(d * h, scale),
            });
        }

        Self {
            token_embeddings: rand_vec(config.vocab_size * d, scale),
            layers,
            rms_final_weight: vec![1.0; d],
            output_proj: rand_vec(config.vocab_size * d, scale),
            tokenizer: BpeTokenizer::new(),
            config,
        }
    }

    pub fn load_from_file(path: &str) -> Result<Self, std::io::Error> {
        let mut file = File::open(path)?;
        let mut buf = Vec::new();
        file.read_to_end(&mut buf)?;

        // Prefer bincode of the new format; fall back gracefully
        match bincode::deserialize::<Self>(&buf) {
            Ok(model) => Ok(model),
            Err(_) => {
                // Old magic header path is no longer supported after architecture bump.
                // Fresh init is safer than loading incompatible dimensions.
                Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "Incompatible or old brain_weights.bin — will re-initialize",
                ))
            }
        }
    }

    pub fn save_to_file(&self, path: &str) -> Result<(), std::io::Error> {
        let buffer = bincode::serialize(self)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
        let mut file = File::create(path)?;
        file.write_all(&buffer)?;
        Ok(())
    }

    /// Parameters ACTUALLY present, summed from the tensors themselves.
    ///
    /// Summed rather than derived, because a formula is a second, silently-drifting
    /// source of truth. `ArchitectureFingerprint::of` delegates to this so the
    /// codebase has exactly one summation.
    pub fn measured_parameter_count(&self) -> u64 {
        let mut n = self.token_embeddings.len() as u64
            + self.output_proj.len() as u64
            + self.rms_final_weight.len() as u64;
        for l in &self.layers {
            n += (l.rms1_weight.len()
                + l.rms2_weight.len()
                + l.wq.len()
                + l.wk.len()
                + l.wv.len()
                + l.wo.len()
                + l.w1.len()
                + l.w2.len()
                + l.w3.len()) as u64;
        }
        n
    }

    /// Parameters the `config` IMPLIES.
    ///
    /// A formula, deliberately — but used only as an INDEPENDENT CROSS-CHECK. Two
    /// numbers derived by different routes must agree; neither is trusted alone.
    pub fn declared_parameter_count(&self) -> u64 {
        let c = &self.config;
        let (d, h) = (c.embed_dim as u64, c.hidden_dim as u64);
        let (v, l) = (c.vocab_size as u64, c.num_layers as u64);
        let per_layer = 2 * d + 4 * d * d + 2 * d * h + h * d;
        2 * (v * d) + d + l * per_layer
    }

    /// Every tensor's ACTUAL length versus the length this model's own `config`
    /// implies. EMPTY means self-consistent.
    ///
    /// This is the check that catches the artifact which motivated it: a file whose
    /// `config.vocab_size` read 16,000 while `token_embeddings` held 8,000 rows.
    /// Each tensor in that file had a plausible length on its own — only the
    /// comparison against the config reveals that ids 8000..15999 had no embedding
    /// row, so half the vocabulary could never be looked up at all.
    pub fn shape_inconsistencies(&self) -> Vec<String> {
        fn chk(what: String, got: usize, want: usize, out: &mut Vec<String>) {
            if got != want {
                out.push(format!("{what}: {got} values, config implies {want}"));
            }
        }

        let c = &self.config;
        let mut out = Vec::new();

        if c.embed_dim == 0 {
            out.push("config.embed_dim is 0 — no shape is well-defined".to_string());
            return out;
        }
        if c.num_heads == 0 {
            out.push("config.num_heads is 0".to_string());
        } else {
            if c.embed_dim % c.num_heads != 0 {
                out.push(format!(
                    "config: embed_dim {} is not divisible by num_heads {}",
                    c.embed_dim, c.num_heads
                ));
            }
            if c.head_dim != c.embed_dim / c.num_heads {
                out.push(format!(
                    "config: head_dim {} != embed_dim/num_heads {}",
                    c.head_dim,
                    c.embed_dim / c.num_heads
                ));
            }
        }

        let (d, h) = (c.embed_dim, c.hidden_dim);
        chk("token_embeddings".into(), self.token_embeddings.len(), c.vocab_size * d, &mut out);
        chk("output_proj".into(), self.output_proj.len(), c.vocab_size * d, &mut out);
        chk("rms_final_weight".into(), self.rms_final_weight.len(), d, &mut out);
        chk("layers".into(), self.layers.len(), c.num_layers, &mut out);

        for (i, l) in self.layers.iter().enumerate() {
            chk(format!("layer[{i}].rms1_weight"), l.rms1_weight.len(), d, &mut out);
            chk(format!("layer[{i}].rms2_weight"), l.rms2_weight.len(), d, &mut out);
            chk(format!("layer[{i}].wq"), l.wq.len(), d * d, &mut out);
            chk(format!("layer[{i}].wk"), l.wk.len(), d * d, &mut out);
            chk(format!("layer[{i}].wv"), l.wv.len(), d * d, &mut out);
            chk(format!("layer[{i}].wo"), l.wo.len(), d * d, &mut out);
            chk(format!("layer[{i}].w1"), l.w1.len(), d * h, &mut out);
            chk(format!("layer[{i}].w3"), l.w3.len(), d * h, &mut out);
            chk(format!("layer[{i}].w2"), l.w2.len(), h * d, &mut out);
        }

        // The two independent parameter counts must agree.
        let (measured, declared) = (self.measured_parameter_count(), self.declared_parameter_count());
        if measured != declared {
            out.push(format!(
                "parameter total: {measured} present in the tensors, {declared} implied by the \
                 config (delta {:+})",
                declared as i64 - measured as i64
            ));
        }

        if self.tokenizer.decodable_count(c.vocab_size) == 0 {
            out.push(
                "tokenizer cannot decode ANY id in 0..vocab_size — every generation would be empty"
                    .to_string(),
            );
        }
        out
    }

    /// Load from disk and REFUSE a model that is not self-consistent.
    ///
    /// `load_from_file` answers *"did the bytes deserialize?"*. This answers *"is
    /// what deserialized actually a model?"* — which is the question boot has to ask
    /// before serving anything.
    pub fn load_verified(path: &std::path::Path) -> Result<Self, String> {
        let model = Self::load_from_file(&path.to_string_lossy())
            .map_err(|e| format!("cannot load {}: {e}", path.display()))?;
        let problems = model.shape_inconsistencies();
        if !problems.is_empty() {
            return Err(format!(
                "{} is NOT self-consistent with its own config ({} problem(s)): {}",
                path.display(),
                problems.len(),
                problems.join("; ")
            ));
        }
        Ok(model)
    }

    /// Persist, refusing to write a model that could not be read back. A file that
    /// cannot pass `load_verified` must never become a boot file.
    pub fn save_verified(&self, path: &std::path::Path) -> Result<(), String> {
        let problems = self.shape_inconsistencies();
        if !problems.is_empty() {
            return Err(format!(
                "refusing to write {}: not self-consistent ({} problem(s)): {}",
                path.display(),
                problems.len(),
                problems.join("; ")
            ));
        }
        self.save_to_file(&path.to_string_lossy())
            .map_err(|e| format!("cannot write {}: {e}", path.display()))
    }



    pub fn tokenize(&self, text: &str) -> Vec<usize> {
        self.tokenizer.encode(text)
    }

    pub fn detokenize(&self, ids: &[usize]) -> String {
        self.tokenizer.decode(ids)
    }

    pub fn update_vocabulary(&mut self, _sentences: &[String]) {}

    // ─── RMSNorm ─────────────────────────────────────────────────────────────
    fn rms_norm(x: &[f32], weight: &[f32]) -> Vec<f32> {
        let n = x.len();
        let mut sq_sum = 0.0f32;
        for &v in x {
            sq_sum += v * v;
        }
        let rms = (sq_sum / n as f32 + 1e-6).sqrt();
        let inv = 1.0 / rms;
        x.iter()
            .zip(weight.iter())
            .map(|(&v, &w)| v * inv * w)
            .collect()
    }

    // ─── RoPE ────────────────────────────────────────────────────────────────
    fn apply_rope(q_or_k: &mut [f32], pos: usize, head_dim: usize) {
        let half = head_dim / 2;
        for i in 0..half {
            let freq = 1.0 / 10000f32.powf(2.0 * i as f32 / head_dim as f32);
            let angle = pos as f32 * freq;
            let (sin, cos) = angle.sin_cos();
            let a = q_or_k[i];
            let b = q_or_k[i + half];
            q_or_k[i] = a * cos - b * sin;
            q_or_k[i + half] = a * sin + b * cos;
        }
    }

    fn silu(x: f32) -> f32 {
        x * (1.0 / (1.0 + (-x).exp()))
    }

    /// Full forward pass over a sequence → final logits
    pub fn forward(&self, tokens: &[usize]) -> Vec<f32> {
        let d = self.config.embed_dim;
        let n_heads = self.config.num_heads;
        let head_dim = self.config.head_dim;
        let seq_len = tokens.len().min(self.config.seq_len);

        if seq_len == 0 {
            return vec![0.0; self.config.vocab_size];
        }

        // Token embeddings
        let mut x = vec![0.0f32; seq_len * d];
        for i in 0..seq_len {
            let tok_id = tokens[i].min(self.config.vocab_size - 1);
            let off = tok_id * d;
            for j in 0..d {
                x[i * d + j] = self.token_embeddings[off + j];
            }
        }

        for layer in &self.layers {
            // ── Attention block ──
            let mut normed = vec![0.0f32; seq_len * d];
            for i in 0..seq_len {
                let slice = &x[i * d..(i + 1) * d];
                let ln = Self::rms_norm(slice, &layer.rms1_weight);
                normed[i * d..(i + 1) * d].copy_from_slice(&ln);
            }

            // Q, K, V projections
            let mut q = vec![0.0f32; seq_len * d];
            let mut k = vec![0.0f32; seq_len * d];
            let mut v = vec![0.0f32; seq_len * d];

            for i in 0..seq_len {
                for j in 0..d {
                    let mut sq = 0.0;
                    let mut sk = 0.0;
                    let mut sv = 0.0;
                    for l in 0..d {
                        let val = normed[i * d + l];
                        sq += val * layer.wq[l * d + j];
                        sk += val * layer.wk[l * d + j];
                        sv += val * layer.wv[l * d + j];
                    }
                    q[i * d + j] = sq;
                    k[i * d + j] = sk;
                    v[i * d + j] = sv;
                }
                // Apply RoPE per head
                for h in 0..n_heads {
                    let start = i * d + h * head_dim;
                    Self::apply_rope(&mut q[start..start + head_dim], i, head_dim);
                    Self::apply_rope(&mut k[start..start + head_dim], i, head_dim);
                }
            }

            // Multi-head attention
            let scale = 1.0 / (head_dim as f32).sqrt();
            let mut attn_out = vec![0.0f32; seq_len * d];

            for h in 0..n_heads {
                for i in 0..seq_len {
                    let mut scores = vec![0.0f32; seq_len];
                    let mut max_score = f32::NEG_INFINITY;
                    // Only score the causal window (0..=i). Computing max over
                    // future positions inflates max_score and degrades softmax
                    // precision on the valid past tokens even though those future
                    // weights are zeroed afterwards.
                    for j in 0..=i {
                        let mut s = 0.0f32;
                        let qi = i * d + h * head_dim;
                        let kj = j * d + h * head_dim;
                        for t in 0..head_dim {
                            s += q[qi + t] * k[kj + t];
                        }
                        scores[j] = s * scale;
                        if scores[j] > max_score {
                            max_score = scores[j];
                        }
                    }
                    // causal softmax — future positions stay 0.0 (vec init)
                    let mut exp_sum = 0.0f32;
                    for j in 0..=i {
                        scores[j] = (scores[j] - max_score).exp();
                        exp_sum += scores[j];
                    }
                    for j in 0..=i {
                        scores[j] /= exp_sum;
                    }

                    let oi = i * d + h * head_dim;
                    for t in 0..head_dim {
                        let mut sum = 0.0f32;
                        for j in 0..=i {
                            sum += scores[j] * v[j * d + h * head_dim + t];
                        }
                        attn_out[oi + t] = sum;
                    }
                }
            }

            // Output projection + residual
            for i in 0..seq_len {
                for j in 0..d {
                    let mut sum = 0.0f32;
                    for l in 0..d {
                        sum += attn_out[i * d + l] * layer.wo[l * d + j];
                    }
                    x[i * d + j] += sum;
                }
            }

            // ── FFN (SwiGLU) ──
            let mut normed2 = vec![0.0f32; seq_len * d];
            for i in 0..seq_len {
                let slice = &x[i * d..(i + 1) * d];
                let ln = Self::rms_norm(slice, &layer.rms2_weight);
                normed2[i * d..(i + 1) * d].copy_from_slice(&ln);
            }

            let hdim = self.config.hidden_dim;
            for i in 0..seq_len {
                let mut gate = vec![0.0f32; hdim];
                for j in 0..hdim {
                    let mut g = 0.0f32;
                    let mut u = 0.0f32;
                    for l in 0..d {
                        let val = normed2[i * d + l];
                        g += val * layer.w1[l * hdim + j];
                        u += val * layer.w3[l * hdim + j];
                    }
                    gate[j] = Self::silu(g) * u; // SwiGLU: silu(gate) * up
                }
                for j in 0..d {
                    let mut sum = 0.0f32;
                    for l in 0..hdim {
                        sum += gate[l] * layer.w2[l * d + j];
                    }
                    x[i * d + j] += sum;
                }
            }
        }

        // Final norm + logits (last position)
        let last = (seq_len - 1) * d;
        let final_norm = Self::rms_norm(&x[last..last + d], &self.rms_final_weight);

        let mut logits = vec![0.0f32; self.config.vocab_size];
        for i in 0..self.config.vocab_size {
            let mut dot = 0.0f32;
            let off = i * d;
            for j in 0..d {
                dot += final_norm[j] * self.output_proj[off + j];
            }
            logits[i] = dot;
        }
        logits
    }

    /// Temperature + top-p (nucleus) sampling — unrestricted
    pub fn sample_next_token_id(&self, logits: &[f32], temperature: f32) -> usize {
        self.sample_top_p(logits, temperature, 0.9)
    }

    pub fn sample_top_p(&self, logits: &[f32], temperature: f32, top_p: f32) -> usize {
        let temp = temperature.max(1e-5);
        let mut max_logit = f32::NEG_INFINITY;
        for &v in logits {
            if v > max_logit {
                max_logit = v;
            }
        }

        let mut scored: Vec<(usize, f32)> = logits
            .iter()
            .enumerate()
            .map(|(i, &l)| (i, ((l - max_logit) / temp).exp()))
            .collect();

        let sum: f32 = scored.iter().map(|(_, p)| p).sum();
        for s in scored.iter_mut() {
            s.1 /= sum;
        }

        // Sort descending for nucleus
        scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

        let mut cum = 0.0f32;
        let mut cutoff = scored.len();
        for (i, &(_, p)) in scored.iter().enumerate() {
            cum += p;
            if cum >= top_p {
                cutoff = i + 1;
                break;
            }
        }
        scored.truncate(cutoff);

        // Re-normalize
        let sum2: f32 = scored.iter().map(|(_, p)| p).sum();
        let mut rng = rand::thread_rng();
        let r: f32 = rng.gen::<f32>() * sum2;
        let mut c = 0.0f32;
        for &(idx, p) in &scored {
            c += p;
            if r <= c {
                return idx;
            }
        }
        scored.last().map(|(i, _)| *i).unwrap_or(0)
    }

    /// Nucleus sampling restricted to the ids the tokenizer can render.
    ///
    /// WHY THIS EXISTS
    /// ----------------
    /// `sample_top_p` spreads its probability over every row of the output
    /// projection, but `decode` renders only the ids present in
    /// `tokenizer.vocab` and emits NOTHING for the rest. On the shipped model
    /// (`merges = 0`) that is 256 of 16,000 rows, so ~98.4% of sampled tokens
    /// decode to zero bytes and vanish: a 132-token generation surfaced as two
    /// characters. Those ids are also unreachable in training — `encode` cannot
    /// emit them — so their output rows are still initialisation noise and win
    /// the softmax by sheer count, not by having learned anything.
    ///
    /// Masking first makes every generated token a token that can be spoken, and
    /// puts the whole probability mass on rows that training can actually shape.
    /// This changes no weights and invents no vocabulary: it stops asking the
    /// model for output it structurally cannot produce.
    ///
    /// `allowed` shorter than `logits` is read as "the remainder is disallowed".
    /// If nothing at all is allowed the mask is ignored rather than producing no
    /// token — a broken mask must not look like a silent model.
    pub fn sample_top_p_masked(
        &self,
        logits: &[f32],
        temperature: f32,
        top_p: f32,
        allowed: &[bool],
    ) -> usize {
        if !allowed.iter().any(|&a| a) {
            return self.sample_top_p(logits, temperature, top_p);
        }
        // exp((NEG_INFINITY - max) / temp) == 0.0, so a masked row gets exactly
        // zero probability and can never be drawn by the nucleus walk.
        let masked: Vec<f32> = logits
            .iter()
            .enumerate()
            .map(|(i, &l)| {
                if allowed.get(i).copied().unwrap_or(false) {
                    l
                } else {
                    f32::NEG_INFINITY
                }
            })
            .collect();
        self.sample_top_p(&masked, temperature, top_p)
    }

    pub fn sample_next_word(&self, logits: &[f32], temperature: f32) -> String {
        let id = self.sample_next_token_id(logits, temperature);
        self.tokenizer.decode(&[id])
    }

    /// Single-step gradient update — **DEPRECATED, use `train_batch` instead.**
    ///
    /// This method creates a **brand-new, stateless AdamW** on every call, so
    /// first-moment (momentum) and second-moment accumulators are reset to zero
    /// each time. Calling this in a loop silently degrades to scaled gradient
    /// descent with no adaptive-rate benefit. Use `train_batch` with a
    /// persistent `AdamW` for any real training loop.
    ///
    /// Returns the cross-entropy loss measured BEFORE the update.
    #[deprecated(note = "creates a fresh stateless optimizer each call; use train_batch with a persistent AdamW instead")]
    pub fn train_step(&mut self, tokens: &[usize], learning_rate: f32) -> f32 {
        if tokens.len() < 2 {
            return 0.0;
        }
        let context = &tokens[..tokens.len() - 1];
        let target = tokens[tokens.len() - 1].min(self.config.vocab_size - 1);
        let (loss, mut grads) =
            crate::train::backprop::forward_loss_grads(self, context, target);
        if !loss.is_finite() {
            return loss;
        }
        grads.clip_global_norm(1.0);
        let mut opt = crate::train::optimizer::AdamW::new(learning_rate).with_weight_decay(0.0);
        let params = crate::train::backprop::param_tensors_mut(self);
        let gts = grads.tensors();
        opt.step(params, gts, learning_rate);
        loss
    }

    /// Batched gradient step with a PERSISTENT optimizer (momentum preserved
    /// across calls). This is the entry point used by the training loop.
    pub fn train_batch(
        &mut self,
        batch: &[(Vec<usize>, usize)],
        optimizer: &mut crate::train::optimizer::AdamW,
        learning_rate: f32,
        max_grad_norm: f32,
    ) -> crate::train::TrainStepResult {
        crate::train::train_on_batch(self, optimizer, batch, learning_rate, max_grad_norm)
    }

    /// Incremental forward for ONE token using a KV cache.
    ///
    /// Feed consecutive tokens; each call appends this token's K/V to the cache
    /// and returns the full next-token logits. Produces the same logits as
    /// `forward(prefix + [token])` at the final position, but with O(1) attention
    /// work per layer instead of recomputing the whole sequence.
    pub fn forward_cached(&self, token: usize, cache: &mut KvCache) -> Vec<f32> {
        let d = self.config.embed_dim;
        let nh = self.config.num_heads;
        let hd = self.config.head_dim;
        let hdd = self.config.hidden_dim;
        let v = self.config.vocab_size;

        if cache.keys.len() != self.layers.len() {
            cache.keys = vec![Vec::new(); self.layers.len()];
            cache.values = vec![Vec::new(); self.layers.len()];
            cache.len = 0;
        }
        let pos = cache.len;
        let inv_sqrt_hd = 1.0 / (hd as f32).sqrt();

        let mut x = vec![0.0f32; d];
        let tok = token.min(v - 1);
        x.copy_from_slice(&self.token_embeddings[tok * d..(tok + 1) * d]);

        for (li, layer) in self.layers.iter().enumerate() {
            let n1 = Self::rms_norm(&x, &layer.rms1_weight);
            let mut q = vec![0.0f32; d];
            let mut k = vec![0.0f32; d];
            let mut vv = vec![0.0f32; d];
            for j in 0..d {
                let mut aq = 0.0f32;
                let mut ak = 0.0f32;
                let mut av = 0.0f32;
                for l in 0..d {
                    let val = n1[l];
                    aq += val * layer.wq[l * d + j];
                    ak += val * layer.wk[l * d + j];
                    av += val * layer.wv[l * d + j];
                }
                q[j] = aq;
                k[j] = ak;
                vv[j] = av;
            }
            for h in 0..nh {
                let st = h * hd;
                Self::apply_rope(&mut q[st..st + hd], pos, hd);
                Self::apply_rope(&mut k[st..st + hd], pos, hd);
            }
            cache.keys[li].extend_from_slice(&k);
            cache.values[li].extend_from_slice(&vv);
            let n_tok = pos + 1;

            let mut attn = vec![0.0f32; d];
            for h in 0..nh {
                let base = h * hd;
                let mut sc = vec![0.0f32; n_tok];
                let mut mx = f32::NEG_INFINITY;
                for j in 0..n_tok {
                    let mut dot = 0.0f32;
                    let kj = j * d + base;
                    for t2 in 0..hd {
                        dot += q[base + t2] * cache.keys[li][kj + t2];
                    }
                    sc[j] = dot * inv_sqrt_hd;
                    if sc[j] > mx {
                        mx = sc[j];
                    }
                }
                let mut sum = 0.0f32;
                for s in sc.iter_mut() {
                    *s = (*s - mx).exp();
                    sum += *s;
                }
                for s in sc.iter_mut() {
                    *s /= sum;
                }
                for t2 in 0..hd {
                    let mut acc = 0.0f32;
                    for j in 0..n_tok {
                        acc += sc[j] * cache.values[li][j * d + base + t2];
                    }
                    attn[base + t2] = acc;
                }
            }
            // output projection + residual
            for j in 0..d {
                let mut acc = 0.0f32;
                for l in 0..d {
                    acc += attn[l] * layer.wo[l * d + j];
                }
                x[j] += acc;
            }
            // SwiGLU FFN + residual
            let n2 = Self::rms_norm(&x, &layer.rms2_weight);
            let mut gate = vec![0.0f32; hdd];
            for j in 0..hdd {
                let mut gg = 0.0f32;
                let mut uu = 0.0f32;
                for l in 0..d {
                    gg += n2[l] * layer.w1[l * hdd + j];
                    uu += n2[l] * layer.w3[l * hdd + j];
                }
                gate[j] = Self::silu(gg) * uu;
            }
            for j in 0..d {
                let mut acc = 0.0f32;
                for l in 0..hdd {
                    acc += gate[l] * layer.w2[l * d + j];
                }
                x[j] += acc;
            }
        }

        cache.len += 1;

        let fnorm = Self::rms_norm(&x, &self.rms_final_weight);
        let mut logits = vec![0.0f32; v];
        for i in 0..v {
            let mut dot = 0.0f32;
            let off = i * d;
            for j in 0..d {
                dot += fnorm[j] * self.output_proj[off + j];
            }
            logits[i] = dot;
        }
        logits
    }

    /// Generation through the KV cache — O(1) attention per new token.
    /// This is what makes long generations tractable.
    pub fn generate_cached(
        &self,
        prompt_tokens: &[usize],
        max_new: usize,
        temperature: f32,
    ) -> Vec<usize> {
        let mut out = prompt_tokens.to_vec();
        if prompt_tokens.is_empty() {
            return out;
        }
        let mut cache = KvCache::new(self.layers.len());
        let mut logits = vec![0.0f32; self.config.vocab_size];
        // Built ONCE per generation, not per token. Sampling outside this mask is
        // a wasted forward pass whose result `decode` throws away — see
        // `sample_top_p_masked` for the measurement behind this.
        let decodable = self.tokenizer.decode_mask(self.config.vocab_size);
        for &t in prompt_tokens {
            if cache.len >= self.config.seq_len {
                break;
            }
            logits = self.forward_cached(t, &mut cache);
        }
        for _ in 0..max_new {
            if cache.len >= self.config.seq_len {
                break;
            }
            let next = self.sample_top_p_masked(&logits, temperature, 0.92, &decodable);
            out.push(next);
            logits = self.forward_cached(next, &mut cache);
        }
        out
    }

    /// Convenience: generate up to `max_new` tokens (unrestricted).
    /// Delegates to the KV-cached path.
    pub fn generate(&self, prompt_tokens: &[usize], max_new: usize, temperature: f32) -> Vec<usize> {
        self.generate_cached(prompt_tokens, max_new, temperature)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn small() -> TransformerWeights {
        TransformerWeights::new(TransformerConfig {
            vocab_size: 40,
            embed_dim: 8,
            hidden_dim: 16,
            seq_len: 32,
            num_layers: 2,
            num_heads: 2,
            head_dim: 4,
        })
    }

    /// The KV cache must reproduce the batched forward pass EXACTLY at the last
    /// position — otherwise cached generation would diverge from what training
    /// optimised for.
    #[test]
    fn kv_cache_matches_full_forward() {
        let w = small();
        let tokens = vec![3usize, 7, 1, 9, 4, 12];
        let full = w.forward(&tokens);
        let mut cache = KvCache::new(w.layers.len());
        let mut last = Vec::new();
        for &t in &tokens {
            last = w.forward_cached(t, &mut cache);
        }
        assert_eq!(last.len(), full.len());
        let mut max_diff = 0.0f32;
        for (a, b) in full.iter().zip(last.iter()) {
            max_diff = max_diff.max((a - b).abs());
        }
        assert!(max_diff < 1e-3, "kv cache diverged: max diff {max_diff}");
        assert_eq!(cache.len, tokens.len());
    }

    #[test]
    fn kv_cache_resets_cleanly() {
        let w = small();
        let mut cache = KvCache::new(w.layers.len());
        for &t in &[1usize, 2, 3] {
            w.forward_cached(t, &mut cache);
        }
        assert_eq!(cache.len, 3);
        cache.reset();
        assert_eq!(cache.len, 0);
        assert!(cache.keys.iter().all(|k| k.is_empty()));
    }

    #[test]
    fn cached_generation_extends_prompt_within_seq_len() {
        let w = small();
        let prompt = vec![1usize, 2, 3];
        let out = w.generate_cached(&prompt, 10, 0.9);
        assert_eq!(&out[..3], &prompt[..]);
        assert!(out.len() > prompt.len());
        assert!(out.len() <= w.config.seq_len);
    }

    #[test]
    fn softmax_max_probability_is_a_real_probability() {
        // Uniform logits over 4 classes → each class p = 0.25.
        let p = softmax_max_probability(&[0.0, 0.0, 0.0, 0.0]);
        assert!((p - 0.25).abs() < 1e-6, "got {}", p);

        // A dominant logit must yield a high probability and stay <= 1.
        let p = softmax_max_probability(&[10.0, 0.0, 0.0, 0.0]);
        assert!(p > 0.99 && p <= 1.0, "got {}", p);

        // Shift-invariance: softmax is unchanged by adding a constant.
        let a = softmax_max_probability(&[1.0, 2.0, 3.0]);
        let b = softmax_max_probability(&[101.0, 102.0, 103.0]);
        assert!((a - b).abs() < 1e-6, "{} vs {}", a, b);

        // Degenerate inputs must not panic or produce NaN.
        assert_eq!(softmax_max_probability(&[]), 0.0);
        assert_eq!(softmax_max_probability(&[f32::NEG_INFINITY, f32::NEG_INFINITY]), 0.0);
    }

    #[test]
    fn forward_is_stable_for_a_single_token() {
        let w = small();
        let logits = w.forward(&[5usize]);
        assert_eq!(logits.len(), w.config.vocab_size);
        assert!(logits.iter().all(|x| x.is_finite()));
    }

    // ── Dead-vocabulary sampling ───────────────────────────────────────────────
    //
    // The bug these pin down: `decode` renders only ids present in
    // `tokenizer.vocab` and emits NOTHING for the rest, while `sample_top_p`
    // drew from every row of the output projection. On the shipped model
    // (`merges = 0`) 256 of 16,000 rows are renderable, so ~98.4% of generated
    // tokens produced zero bytes and a 132-step generation surfaced as two
    // characters.

    /// The mechanism: an id the tokenizer does not know decodes to NOTHING, with
    /// no error and no placeholder. This is why the loss was invisible.
    #[test]
    fn decode_silently_drops_ids_outside_the_vocabulary() {
        let t = BpeTokenizer::new();
        assert_eq!(t.decode(&[72, 105]), "Hi", "byte ids must render");
        assert_eq!(t.decode(&[1000]), "", "an unknown id must vanish");
        assert_eq!(
            t.decode(&[72, 1000, 105]),
            "Hi",
            "an unknown id in the middle must vanish without a trace"
        );
        assert_eq!(t.undecodable_ids(&[72, 1000, 105]), vec![1000]);
    }

    /// With no learned merges the renderable set is exactly the byte alphabet —
    /// 1.6% of the production vocabulary.
    #[test]
    fn decode_mask_marks_exactly_the_renderable_ids() {
        let t = BpeTokenizer::new();
        assert_eq!(t.merges.len(), 0, "a fresh tokenizer has no merges");
        assert_eq!(t.decodable_count(16000), 256);

        let mask = t.decode_mask(16000);
        assert_eq!(mask.len(), 16000);
        assert!(mask[..256].iter().all(|&m| m), "bytes must be renderable");
        assert!(mask[256..].iter().all(|&m| !m), "merges were never learned");
        assert_eq!(mask.iter().filter(|&&m| m).count(), 256);
    }

    /// The mask must track learned merges, or it would forbid real vocabulary.
    ///
    /// The corpus learns exactly three merges: (b,c)->bc, (a,bc)->abc,
    /// (abc,abc)->abcabc. The fourth candidate pair occurs once, below the
    /// "at least twice" floor, so training stops there.
    #[test]
    fn decode_mask_follows_learned_merges() {
        let mut t = BpeTokenizer::new();
        let corpus: Vec<String> = vec!["abcabc".into(), "abcabc".into(), "abcd".into()];
        let report = t.train(&corpus, 260);
        assert_eq!(report.merges_learned, 3, "{}", report.stopped_reason);
        assert_eq!(t.merges.len(), 3);

        let mask = t.decode_mask(16000);
        for &id in t.merges.values() {
            assert!(id >= 256, "merge ids start at 256, got {id}");
            assert!(mask[id], "learned merge id {id} must be renderable");
        }
        assert_eq!(
            mask.iter().filter(|&&m| m).count(),
            256 + t.merges.len(),
            "bytes plus learned merges, nothing else"
        );
        assert_eq!(t.decodable_count(16000), 259);
        // A learned merge must actually compress: "abcabc" is one token, not six.
        assert_eq!(t.encode("abcabc"), vec![258]);
    }

    /// The fix: masked sampling never draws an id the tokenizer cannot render.
    #[test]
    fn masked_sampling_never_draws_an_undecodable_id() {
        let w = small(); // vocab_size = 40
        let logits = w.forward(&[1usize, 2, 3]);

        // Narrow the renderable set so 32 of the 40 rows are undecodable.
        let mut allowed = vec![false; 40];
        for id in 0..8 {
            allowed[id] = true;
        }

        // Unmasked sampling reaches outside that set. (0.2)^200 is the chance
        // this assertion fails by luck.
        let escaped = (0..200)
            .filter(|_| w.sample_top_p(&logits, 0.9, 0.92) >= 8)
            .count();
        assert!(escaped > 0, "unmasked sampling should escape the mask");

        // Masked sampling must not, ever.
        for _ in 0..500 {
            let id = w.sample_top_p_masked(&logits, 0.9, 0.92, &allowed);
            assert!(id < 8, "masked sampling drew undecodable id {id}");
        }
    }

    /// Masking must not distort the distribution over what IS allowed — and a
    /// louder logit outside the mask must not win. That is the whole point.
    #[test]
    fn masked_sampling_still_respects_the_logits() {
        let w = small();
        let mut logits = vec![0.0f32; 40];
        logits[3] = 30.0;
        logits[39] = 60.0;

        let mut allowed = vec![false; 40];
        for id in 0..8 {
            allowed[id] = true;
        }
        for _ in 0..200 {
            assert_eq!(w.sample_top_p_masked(&logits, 0.9, 0.92, &allowed), 3);
        }
    }

    /// A broken (all-false) mask must degrade to unmasked sampling rather than
    /// producing no token — a broken mask must not look like a silent model.
    /// A SHORT mask forbids the unlisted remainder.
    #[test]
    fn masked_sampling_falls_back_when_nothing_is_allowed() {
        let w = small();
        let logits = w.forward(&[1usize, 2, 3]);
        let none = vec![false; 40];
        for _ in 0..50 {
            assert!(w.sample_top_p_masked(&logits, 0.9, 0.92, &none) < 40);
        }
        let short = vec![true; 8];
        for _ in 0..200 {
            assert!(w.sample_top_p_masked(&logits, 0.9, 0.92, &short) < 8);
        }
    }

    /// End to end: every token `generate_cached` adds must be one the tokenizer
    /// can render, so reply length tracks generation length instead of
    /// collapsing to near zero.
    #[test]
    fn cached_generation_emits_only_decodable_ids() {
        let mut w = small(); // vocab_size = 40
        // Make 32 of the 40 rows undecodable, as the shipped model does at 16,000.
        w.tokenizer.vocab.retain(|&id, _| id < 8);
        assert_eq!(w.tokenizer.decodable_count(w.config.vocab_size), 8);

        let prompt = vec![1usize, 2, 3];
        let out = w.generate_cached(&prompt, 20, 0.9);
        let new = &out[prompt.len()..];
        assert!(!new.is_empty(), "generation should still produce tokens");
        for &id in new {
            assert!(id < 8, "generated undecodable id {id}");
        }
        assert!(
            w.tokenizer.undecodable_ids(new).is_empty(),
            "nothing generated may be dropped by decode"
        );
        // Every generated token now survives detokenisation: one byte each.
        assert_eq!(w.detokenize(new).len(), new.len());
    }

}
