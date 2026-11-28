// src/learning/lifecycle.rs
// THE PRODUCTION MODEL LIFECYCLE.
//
// THE GAP THIS CLOSES
// -------------------
// Until now ATLAS had checkpoint *persistence* but not production-model
// *promotion*. Those are two different accomplishments:
//
//   * persistence — a candidate's weights are written to disk, re-readable and
//                   verifiable.                        (DONE, learning/checkpoint.rs)
//   * promotion   — a promoted checkpoint actually becomes the model the runtime
//                   thinks with, and survives a restart.        (THIS MODULE)
//
// Without this, "promotion" was bookkeeping: the registry said production had
// changed while the running Transformer carried on unchanged.
//
// THE CENTRAL RULE
// ----------------
// A checkpoint can only become production if its ARCHITECTURE FINGERPRINT
// matches the production model's. This is checked BEFORE evaluation, because a
// shape mismatch is not a quality question — it is a correctness question. A
// 260-vocab / 64-dim / 3-layer candidate must never be loaded into a
// 16000-vocab / 512-dim / 10-layer runtime: at best it fails inside a matmul, at
// worst it produces confident garbage. Mismatches are refused BY NAME, with both
// shapes reported, so the reason is never a mystery.
//
// Order of operations on install (every step is load-bearing):
//   1. FINGERPRINT GATE — refuse incompatible candidates, naming both shapes.
//   2. PERSIST          — write weights + fingerprint BEFORE touching memory, so a
//                         crash cannot leave the running model ahead of anything
//                         recoverable.
//   3. ATOMIC SWAP      — one assignment behind the model mutex; no request can
//                         observe a half-updated model.
//   4. PERSIST BOOT FILE— update `brain_weights.bin`, which is what a cold boot
//                         reads, so restart recovery converges on the same model.

use serde::{Deserialize, Serialize};

use crate::neural_network::TransformerWeights;

/// Model family identifier. Bumping this refuses every existing checkpoint, by
/// design: a family change means the tensors are no longer interchangeable.
pub const MODEL_FAMILY: &str = "rust-transformer-v1";

/// Stable tokenizer identity.
///
/// WHY THIS CANNOT JUST BE `bincode::serialize(&tokenizer)`
/// ------------------------------------------------------
/// `BpeTokenizer` holds two `HashMap`s, and HashMap iteration order is NOT stable
/// across processes (it depends on the hasher seed). Serializing them directly
/// would therefore produce a DIFFERENT hash on every boot for an unchanged
/// tokenizer — and the architecture gate would refuse every checkpoint after a
/// restart for no reason. So the entries are sorted into a canonical order first.
pub fn tokenizer_fingerprint(t: &crate::neural_network::BpeTokenizer) -> String {
    let mut vocab: Vec<(usize, &Vec<u8>)> = t.vocab.iter().map(|(k, v)| (*k, v)).collect();
    vocab.sort_by_key(|(k, _)| *k);
    let mut merges: Vec<((usize, usize), usize)> =
        t.merges.iter().map(|(k, v)| (*k, *v)).collect();
    merges.sort_by_key(|(k, _)| *k);

    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut mix = |bytes: &[u8]| {
        for &b in bytes {
            h ^= b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    };
    for (k, v) in &vocab {
        mix(&k.to_le_bytes());
        mix(v);
    }
    // Separator so vocab and merges cannot be confused by concatenation.
    mix(b"|merges|");
    for (k, v) in &merges {
        mix(&k.0.to_le_bytes());
        mix(&k.1.to_le_bytes());
        mix(&v.to_le_bytes());
    }
    format!("{h:016x}")
}

/// The identity of a model's ARCHITECTURE — everything that must match before one
/// set of weights may replace another.
///
/// Weights are deliberately excluded; `weights_hash` lives in `CheckpointMeta`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArchitectureFingerprint {
    pub model_family: String,
    pub vocab_size: usize,
    pub embed_dim: usize,
    pub hidden_dim: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    /// Training/generation context window (`seq_len`).
    pub context_length: usize,
    /// Total scalar parameters, counted from the REAL tensors.
    pub parameter_count: u64,
    /// Hash of the tokenizer.
    ///
    /// Two models with identical shapes but different tokenizers are NOT
    /// interchangeable: the same id would decode to a different string, so every
    /// learned token embedding would mean something else. Shape equality alone is
    /// therefore not sufficient.
    pub tokenizer_hash: String,
}

impl ArchitectureFingerprint {
    /// Fingerprint of a set of real weights.
    ///
    /// `parameter_count` is SUMMED FROM THE ACTUAL TENSORS rather than derived from
    /// a formula. A formula would be a second, silently-drifting source of truth:
    /// if the layer implementation ever changed, the count would keep reporting the
    /// old shape and the gate would pass models that no longer match.
    pub fn of(w: &TransformerWeights) -> Self {
        let c = &w.config;
        // ONE summation in the codebase: `measured_parameter_count` sums the real
        // tensors, and this delegates rather than repeating the arithmetic. A second
        // copy here is exactly how the fingerprint and the model could drift apart.
        let parameters = w.measured_parameter_count();
        let tokenizer_hash = tokenizer_fingerprint(&w.tokenizer);
        Self {
            model_family: MODEL_FAMILY.to_string(),
            vocab_size: c.vocab_size,
            embed_dim: c.embed_dim,
            hidden_dim: c.hidden_dim,
            num_layers: c.num_layers,
            num_heads: c.num_heads,
            head_dim: c.head_dim,
            context_length: c.seq_len,
            parameter_count: parameters,
            tokenizer_hash,
        }
    }

    /// Every field that must match, as `(name, value)` pairs.
    fn fields(&self) -> Vec<(&'static str, String)> {
        vec![
            ("model_family", self.model_family.clone()),
            ("vocab_size", self.vocab_size.to_string()),
            ("embed_dim", self.embed_dim.to_string()),
            ("hidden_dim", self.hidden_dim.to_string()),
            ("num_layers", self.num_layers.to_string()),
            ("num_heads", self.num_heads.to_string()),
            ("head_dim", self.head_dim.to_string()),
            ("context_length", self.context_length.to_string()),
            ("parameter_count", self.parameter_count.to_string()),
            ("tokenizer_hash", self.tokenizer_hash.clone()),
        ]
    }

    /// Compare against the production architecture.
    ///
    /// Returns EVERY mismatched field, not just the first. An operator debugging a
    /// refused promotion needs the whole diff; reporting one field at a time would
    /// mean repeated attempts to discover the rest.
    pub fn mismatch(&self, production: &Self) -> Vec<String> {
        let mut out = Vec::new();
        let prod = production.fields();
        if prod.len() != self.fields().len() {
            out.push("fingerprint schema differs in length".to_string());
        }
        for (name, cand) in self.fields() {
            match prod.iter().find(|(n, _)| *n == name) {
                Some((_, p)) if p != &cand => {
                    out.push(format!("{name}: candidate={cand} production={p}"));
                }
                None => out.push(format!("{name}: candidate={cand} production=<missing>")),
                _ => {}
            }
        }
        out
    }

    pub fn is_compatible_with(&self, production: &Self) -> bool {
        self.mismatch(production).is_empty()
    }

    /// Reconstruct the `TransformerConfig` this fingerprint describes.
    ///
    /// Lets the training path be told "train the production architecture" instead of
    /// hardcoding a shape — which is precisely how the 260/64/3 pipeline model came
    /// to be structurally unable to feed production.
    pub fn to_config(&self) -> crate::neural_network::TransformerConfig {
        crate::neural_network::TransformerConfig {
            vocab_size: self.vocab_size,
            embed_dim: self.embed_dim,
            hidden_dim: self.hidden_dim,
            seq_len: self.context_length,
            num_layers: self.num_layers,
            num_heads: self.num_heads,
            head_dim: self.head_dim,
        }
    }

    /// Stable hash of the architecture, for embedding in checkpoint metadata.
    pub fn hash(&self) -> String {
        let joined = self
            .fields()
            .into_iter()
            .map(|(n, v)| format!("{n}={v}"))
            .collect::<Vec<_>>()
            .join("|");
        super::checkpoint::hash_str(&joined)
    }

    /// One-line human summary, for `/model/production` and logs.
    pub fn describe(&self) -> String {
        let t = &self.tokenizer_hash;
        format!(
            "{} vocab={} embed={} hidden={} layers={} heads={} head_dim={} ctx={} params={} tokenizer={}",
            self.model_family,
            self.vocab_size,
            self.embed_dim,
            self.hidden_dim,
            self.num_layers,
            self.num_heads,
            self.head_dim,
            self.context_length,
            self.parameter_count,
            &t[..8.min(t.len())],
        )
    }
}

/// The result of the architecture gate.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArchitectureVerdict {
    pub compatible: bool,
    /// The mismatched fields, named. Empty when compatible.
    pub mismatches: Vec<String>,
    /// Always populated, so a refusal is never a bare boolean.
    pub reason: String,
}

// ── Persisted artifacts ──────────────────────────────────────────────────────

/// A persisted model on disk: weights (named by content hash) plus the
/// architecture fingerprint beside them.
///
/// The fingerprint is stored SEPARATELY as JSON so compatibility can be answered
/// WITHOUT deserializing the model. Loading a 50M-parameter model merely to ask
/// "is this the right shape?" would make the gate prohibitive — and the gate must
/// stay cheap, because it runs before every evaluation.
pub struct ModelArtifact;

impl ModelArtifact {
    /// `<dir>/<weights_hash>.fp.json`
    pub fn fingerprint_path_in(dir: &str, weights_hash: &str) -> String {
        format!("{dir}/{weights_hash}.fp.json")
    }

    /// `<weights_hash>.fp.json` inside the default checkpoint directory.
    pub fn fingerprint_path(weights_hash: &str) -> String {
        Self::fingerprint_path_in(super::checkpoint::CHECKPOINT_DIR, weights_hash)
    }

    fn serialize(weights: &TransformerWeights) -> Result<Vec<u8>, String> {
        bincode::serialize(weights).map_err(|e| format!("weights not serializable: {e}"))
    }

    /// Persist weights and their fingerprint together. Returns the weights path.
    ///
    /// Weights go through the shared content-verified writer, so the file name and
    /// the recorded hash cannot drift apart.
    pub fn save_in(
        dir: &str,
        weights: &TransformerWeights,
        weights_hash: &str,
    ) -> Result<String, String> {
        std::fs::create_dir_all(dir).map_err(|e| format!("{dir} not creatable: {e}"))?;
        let fp = ArchitectureFingerprint::of(weights);
        let fp_path = Self::fingerprint_path_in(dir, weights_hash);
        let json = serde_json::to_string_pretty(&fp)
            .map_err(|e| format!("fingerprint not serializable: {e}"))?;
        std::fs::write(&fp_path, json).map_err(|e| format!("{fp_path} not writable: {e}"))?;
        let bytes = Self::serialize(weights)?;
        super::checkpoint::save_weights_in(dir, weights_hash, &bytes)
            .map_err(|e| format!("weights not writable: {e}"))
    }

    /// Persist into the default checkpoint directory.
    pub fn save(weights: &TransformerWeights, weights_hash: &str) -> Result<String, String> {
        Self::save_in(super::checkpoint::CHECKPOINT_DIR, weights, weights_hash)
    }

    /// Read the fingerprint from the default checkpoint directory — cheap, no model
    /// deserialization, which is what keeps the gate affordable.
    pub fn load_fingerprint(weights_hash: &str) -> Result<ArchitectureFingerprint, String> {
        Self::load_fingerprint_in(super::checkpoint::CHECKPOINT_DIR, weights_hash)
    }

    /// Read the fingerprint only — cheap, no model deserialization.
    pub fn load_fingerprint_in(
        dir: &str,
        weights_hash: &str,
    ) -> Result<ArchitectureFingerprint, String> {
        let p = Self::fingerprint_path_in(dir, weights_hash);
        let t = std::fs::read_to_string(&p)
            .map_err(|e| format!("fingerprint not readable at {p}: {e}"))?;
        serde_json::from_str(&t).map_err(|e| format!("fingerprint at {p} is malformed: {e}"))
    }

    /// Load weights, verified against their content hash.
    pub fn load_weights_in(dir: &str, weights_hash: &str) -> Result<TransformerWeights, String> {
        let bytes = super::checkpoint::load_weights_in(dir, weights_hash)?;
        bincode::deserialize(&bytes).map_err(|e| {
            format!("checkpoint {weights_hash} did not deserialize into this model shape: {e}")
        })
    }

    /// Load weights AND confirm the stored fingerprint still describes them.
    ///
    /// One check beyond `load_weights_in`: the fingerprint file could be stale or
    /// hand-edited. Recomputing it from the loaded weights closes that gap, so a
    /// mismatched pair can never be installed.
    pub fn load_verified_in(
        dir: &str,
        weights_hash: &str,
    ) -> Result<(TransformerWeights, ArchitectureFingerprint), String> {
        let w = Self::load_weights_in(dir, weights_hash)?;
        let stored = Self::load_fingerprint_in(dir, weights_hash)?;
        let actual = ArchitectureFingerprint::of(&w);
        if actual != stored {
            return Err(format!(
                "checkpoint {weights_hash}: the stored fingerprint does not describe the stored \
                 weights (stored: {}; actual: {})",
                stored.describe(),
                actual.describe()
            ));
        }
        Ok((w, actual))
    }

    /// Load from the default checkpoint directory, verified.
    pub fn load_verified(
        weights_hash: &str,
    ) -> Result<(TransformerWeights, ArchitectureFingerprint), String> {
        Self::load_verified_in(super::checkpoint::CHECKPOINT_DIR, weights_hash)
    }
}

/// THE GATE. Nothing reaches evaluation without passing this first.
pub fn check_architecture(
    candidate: &ArchitectureFingerprint,
    production: &ArchitectureFingerprint,
) -> ArchitectureVerdict {
    let mismatches = candidate.mismatch(production);
    if mismatches.is_empty() {
        ArchitectureVerdict {
            compatible: true,
            mismatches,
            reason: "architecture matches the production model".to_string(),
        }
    } else {
        ArchitectureVerdict {
            compatible: false,
            reason: format!(
                "REFUSED: candidate architecture does not match production \
                 ({} field(s) differ). A checkpoint is only installable into a model \
                 of the same shape.",
                mismatches.len()
            ),
            mismatches,
        }
    }
}

// ── The live production model ────────────────────────────────────────────────

/// What an install actually did.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InstallReport {
    pub weights_hash: String,
    /// Path of the verified artifact, if persistence succeeded.
    pub artifact_path: Option<String>,
    /// Whether `brain_weights.bin` was updated — what a cold boot reads.
    pub boot_file_updated: bool,
    /// Whether the in-memory swap happened.
    pub swapped: bool,
    /// Parameters of the model now serving.
    pub parameter_count: u64,
    pub architecture: ArchitectureFingerprint,
}

/// Either the install happened, or it was refused with a reason. No third state,
/// and no silent success.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum InstallOutcome {
    Installed(InstallReport),
    Refused(ArchitectureVerdict),
}

impl InstallOutcome {
    pub fn installed(&self) -> bool {
        matches!(self, InstallOutcome::Installed(_))
    }
}

/// The live production model: one handle, one architecture, one boot file.
///
/// `fingerprint` is captured ONCE at boot and is constant for the process lifetime
/// — every install must match it, so it can never legitimately change. That is
/// what makes it a usable invariant rather than a moving target.
pub struct ProductionModel {
    handle: std::sync::Arc<tokio::sync::Mutex<TransformerWeights>>,
    fingerprint: ArchitectureFingerprint,
    /// The file a cold boot reads (normally `brain_weights.bin`).
    boot_file: String,
}

impl ProductionModel {
    /// Capture the canonical production architecture from the running model.
    pub async fn discover(
        handle: std::sync::Arc<tokio::sync::Mutex<TransformerWeights>>,
        boot_file: impl Into<String>,
    ) -> Self {
        let fingerprint = ArchitectureFingerprint::of(&*handle.lock().await);
        Self {
            handle,
            fingerprint,
            boot_file: boot_file.into(),
        }
    }

    pub fn fingerprint(&self) -> &ArchitectureFingerprint {
        &self.fingerprint
    }

    pub fn boot_file(&self) -> &str {
        &self.boot_file
    }

    /// The architecture of the model actually serving right now.
    pub async fn current_fingerprint(&self) -> ArchitectureFingerprint {
        ArchitectureFingerprint::of(&*self.handle.lock().await)
    }

    /// A detached copy of the weights currently serving.
    ///
    /// `TransformerWeights` is not `Clone`, and silently deep-copying 50M parameters
    /// would be a hidden cost. This round-trips through the same serialization the
    /// checkpoint path uses, so the copy is provably identical to what a restart
    /// would load — which is what a training run needs as its base.
    pub async fn snapshot(&self) -> Result<TransformerWeights, String> {
        let bytes = {
            let live = self.handle.lock().await;
            bincode::serialize(&*live)
                .map_err(|e| format!("live weights not serializable: {e}"))?
        };
        bincode::deserialize(&bytes)
            .map_err(|e| format!("live weights did not round-trip: {e}"))
    }

    /// Gate, then persist, then swap, then update the boot file.
    ///
    /// The order IS the contract: disk is written BEFORE memory changes, so a crash
    /// at any point leaves a recoverable model rather than a runtime whose memory
    /// and disk disagree.
    pub async fn install(&self, weights: TransformerWeights) -> InstallOutcome {
        self.install_to(super::checkpoint::CHECKPOINT_DIR, weights)
            .await
    }

    /// `install`, writing the artifact into an explicit directory.
    ///
    /// Exists so tests run hermetically rather than writing into the repo's real
    /// checkpoint directory.
    pub async fn install_to(&self, dir: &str, weights: TransformerWeights) -> InstallOutcome {
        // 1. THE GATE — before anything else, and before any cost is paid.
        let candidate = ArchitectureFingerprint::of(&weights);
        let verdict = check_architecture(&candidate, &self.fingerprint);
        if !verdict.compatible {
            return InstallOutcome::Refused(verdict);
        }

        // Serialize ONCE, so hash, artifact bytes and boot file are provably the
        // same model.
        let bytes = match bincode::serialize(&weights) {
            Ok(b) => b,
            Err(e) => {
                return InstallOutcome::Refused(ArchitectureVerdict {
                    compatible: false,
                    mismatches: Vec::new(),
                    reason: format!("REFUSED: weights not serializable: {e}"),
                })
            }
        };
        let weights_hash = super::checkpoint::content_hash(&bytes);

        // 2. PERSIST FIRST.
        let artifact_path = match ModelArtifact::save_in(dir, &weights, &weights_hash) {
            Ok(p) => Some(p),
            Err(e) => {
                return InstallOutcome::Refused(ArchitectureVerdict {
                    compatible: false,
                    mismatches: Vec::new(),
                    reason: format!(
                        "REFUSED: could not persist the checkpoint before installing ({e}). \
                         Refusing to put memory ahead of disk."
                    ),
                })
            }
        };

        // 3. ATOMIC SWAP — one assignment behind the model mutex.
        {
            let mut live = self.handle.lock().await;
            *live = weights;
        }

        // 4. BOOT FILE — the same bytes, so restart recovery converges here.
        let boot_file_updated = std::fs::write(&self.boot_file, &bytes).is_ok();

        InstallOutcome::Installed(InstallReport {
            weights_hash,
            artifact_path,
            boot_file_updated,
            swapped: true,
            parameter_count: candidate.parameter_count,
            architecture: candidate,
        })
    }

    /// Load an on-disk checkpoint for installation, re-verifying at every step.
    ///
    /// Used by restart recovery and rollback. The cheap fingerprint gate runs
    /// FIRST (no model deserialization); only a compatible checkpoint is then fully
    /// loaded and hash-verified.
    pub fn load_for_install(
        weights_hash: &str,
        production: &ArchitectureFingerprint,
    ) -> Result<TransformerWeights, ArchitectureVerdict> {
        Self::load_for_install_in(super::checkpoint::CHECKPOINT_DIR, weights_hash, production)
    }

    /// `load_for_install` against an explicit artifact directory.
    pub fn load_for_install_in(
        dir: &str,
        weights_hash: &str,
        production: &ArchitectureFingerprint,
    ) -> Result<TransformerWeights, ArchitectureVerdict> {
        let stored = match ModelArtifact::load_fingerprint_in(dir, weights_hash) {
            Ok(f) => f,
            Err(e) => {
                return Err(ArchitectureVerdict {
                    compatible: false,
                    mismatches: Vec::new(),
                    reason: format!("REFUSED: {e}"),
                })
            }
        };
        let verdict = check_architecture(&stored, production);
        if !verdict.compatible {
            return Err(verdict);
        }
        match ModelArtifact::load_verified_in(dir, weights_hash) {
            Ok((w, _fp)) => Ok(w),
            Err(e) => Err(ArchitectureVerdict {
                compatible: false,
                mismatches: Vec::new(),
                reason: format!("REFUSED: {e}"),
            }),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::neural_network::TransformerConfig;

    fn cfg(vocab: usize, embed: usize, layers: usize) -> TransformerConfig {
        TransformerConfig {
            vocab_size: vocab,
            embed_dim: embed,
            hidden_dim: embed * 2,
            seq_len: 8,
            num_layers: layers,
            num_heads: 2,
            head_dim: embed / 2,
        }
    }

    /// Small enough to build in a test, structurally a real Transformer.
    fn production_like() -> TransformerWeights {
        TransformerWeights::new(cfg(260, 16, 1))
    }

    /// A DIFFERENT architecture — the case that must be refused.
    fn a_different_architecture() -> TransformerWeights {
        TransformerWeights::new(cfg(64, 8, 2))
    }

    fn tmp_dir(tag: &str) -> String {
        let d = std::env::temp_dir().join(format!("atlas_lc_{}_{}", tag, std::process::id()));
        let s = d.to_string_lossy().to_string();
        let _ = std::fs::remove_dir_all(&s);
        s
    }

    // ── The fingerprint ──────────────────────────────────────────────────────

    #[test]
    fn a_fingerprint_is_stable_for_the_same_architecture() {
        let a = ArchitectureFingerprint::of(&production_like());
        let b = ArchitectureFingerprint::of(&production_like());
        assert_eq!(a, b);
        assert_eq!(a.hash(), b.hash());
        assert!(
            a.parameter_count > 0,
            "parameters must be counted from real tensors"
        );
        assert_eq!(a.model_family, MODEL_FAMILY);
    }

    #[test]
    fn a_different_shape_yields_a_different_fingerprint() {
        let a = ArchitectureFingerprint::of(&production_like());
        let b = ArchitectureFingerprint::of(&a_different_architecture());
        assert_ne!(a, b);
        assert_ne!(a.hash(), b.hash());
        assert_ne!(a.parameter_count, b.parameter_count);
    }

    /// Regression guard for a real bug: `BpeTokenizer` holds HashMaps, whose
    /// iteration order is not stable across processes. Hashing them directly would
    /// make the fingerprint change on every restart.
    #[test]
    fn the_tokenizer_hash_does_not_depend_on_map_iteration_order() {
        let a = production_like();
        let mut b = production_like();
        let entries: Vec<(usize, Vec<u8>)> = b
            .tokenizer
            .vocab
            .iter()
            .map(|(k, v)| (*k, v.clone()))
            .collect();
        b.tokenizer.vocab.clear();
        for (k, v) in entries.into_iter().rev() {
            b.tokenizer.vocab.insert(k, v);
        }
        assert_eq!(
            tokenizer_fingerprint(&a.tokenizer),
            tokenizer_fingerprint(&b.tokenizer),
            "the tokenizer hash must not depend on map iteration order"
        );
    }

    // ── The gate ─────────────────────────────────────────────────────────────

    /// THE RULE: a shape mismatch is refused, and EVERY differing field is named.
    #[test]
    fn the_gate_refuses_a_shape_mismatch_and_names_every_field() {
        let production = ArchitectureFingerprint::of(&production_like());
        let candidate = ArchitectureFingerprint::of(&a_different_architecture());
        let v = check_architecture(&candidate, &production);
        assert!(!v.compatible);
        assert!(!v.mismatches.is_empty(), "a refusal must name what differs");
        for field in ["vocab_size", "num_layers", "parameter_count"] {
            assert!(
                v.mismatches.iter().any(|m| m.starts_with(field)),
                "expected `{field}` in {:?}",
                v.mismatches
            );
        }
        assert!(v.reason.contains("REFUSED"), "{}", v.reason);
    }

    #[test]
    fn the_gate_accepts_an_identical_architecture() {
        let production = ArchitectureFingerprint::of(&production_like());
        let candidate = ArchitectureFingerprint::of(&production_like());
        let v = check_architecture(&candidate, &production);
        assert!(v.compatible);
        assert!(v.mismatches.is_empty());
    }

    /// Same SHAPE, different TOKENIZER ⇒ not interchangeable.
    #[test]
    fn a_tokenizer_change_alone_is_refused() {
        let production = ArchitectureFingerprint::of(&production_like());
        let mut other = production_like();
        other.tokenizer.vocab.insert(9_999, vec![b'x']);
        let candidate = ArchitectureFingerprint::of(&other);
        assert_eq!(
            candidate.vocab_size, production.vocab_size,
            "the shape must be identical for this test to mean anything"
        );
        let v = check_architecture(&candidate, &production);
        assert!(!v.compatible, "a different tokenizer must be refused");
        assert!(v.mismatches.iter().any(|m| m.starts_with("tokenizer_hash")));
    }

    // ── The artifact ─────────────────────────────────────────────────────────

    #[test]
    fn an_artifact_round_trips_with_its_fingerprint() {
        let dir = tmp_dir("artifact");
        let w = production_like();
        let bytes = bincode::serialize(&w).unwrap();
        let hash = crate::learning::checkpoint::content_hash(&bytes);
        let path = ModelArtifact::save_in(&dir, &w, &hash).expect("save must succeed");
        assert!(std::path::Path::new(&path).exists());
        let (loaded, fp) = ModelArtifact::load_verified_in(&dir, &hash).expect("load + verify");
        assert_eq!(fp, ArchitectureFingerprint::of(&w));
        assert_eq!(loaded.config.vocab_size, w.config.vocab_size);
        let _ = std::fs::remove_dir_all(&dir);
    }

    // ── The behaviour that was missing: promotion reaching the runtime ───────

    #[tokio::test]
    async fn install_refuses_a_mismatched_model_and_leaves_production_untouched() {
        let dir = tmp_dir("refuse");
        let boot = format!("{dir}/boot.bin");
        let handle = std::sync::Arc::new(tokio::sync::Mutex::new(production_like()));
        let pm = ProductionModel::discover(handle.clone(), boot.clone()).await;
        let before = pm.current_fingerprint().await;

        let out = pm.install_to(&dir, a_different_architecture()).await;
        match out {
            InstallOutcome::Refused(v) => {
                assert!(v.reason.contains("REFUSED"), "{}", v.reason);
                assert!(!v.mismatches.is_empty());
            }
            other => panic!("a mismatched model must be refused, got {other:?}"),
        }

        // Production is unchanged in memory, and nothing was written to disk.
        assert_eq!(
            pm.current_fingerprint().await,
            before,
            "the live model must not have changed"
        );
        assert!(
            !std::path::Path::new(&boot).exists(),
            "the boot file must NOT be written on a refusal"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn install_swaps_the_model_and_updates_the_boot_file() {
        let dir = tmp_dir("install");
        let boot = format!("{dir}/boot.bin");
        let handle = std::sync::Arc::new(tokio::sync::Mutex::new(production_like()));
        let pm = ProductionModel::discover(handle.clone(), boot.clone()).await;

        // A DIFFERENT set of weights with the SAME architecture is a legal promotion.
        let initial = handle.lock().await.token_embeddings[0];
        let mut promoted = production_like();
        promoted.token_embeddings[0] = initial + 1.0;

        let report = match pm.install_to(&dir, promoted).await {
            InstallOutcome::Installed(r) => r,
            other => panic!("a matching model must install, got {other:?}"),
        };
        assert!(report.swapped);
        assert!(report.boot_file_updated, "the boot file is what a restart reads");
        assert!(report.parameter_count > 0);
        assert!(report.artifact_path.is_some());

        // The LIVE model behind the handle is now the promoted one.
        assert!(
            (handle.lock().await.token_embeddings[0] - (initial + 1.0)).abs() < 1e-6,
            "the running model must be the promoted one"
        );
        assert!(std::path::Path::new(&boot).exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The restart path: a checkpoint written by a previous process installs.
    #[tokio::test]
    async fn a_persisted_checkpoint_can_be_reloaded_and_installed_after_restart() {
        let dir = tmp_dir("restart");

        // ── "first process": persist a trained candidate ──
        let mut trained = production_like();
        let marker = trained.token_embeddings[1];
        trained.token_embeddings[1] = marker + 2.0;
        let bytes = bincode::serialize(&trained).unwrap();
        let hash = crate::learning::checkpoint::content_hash(&bytes);
        ModelArtifact::save_in(&dir, &trained, &hash).unwrap();

        // ── "second process": a fresh model, then recovery ──
        let handle = std::sync::Arc::new(tokio::sync::Mutex::new(production_like()));
        let pm = ProductionModel::discover(handle.clone(), format!("{dir}/boot.bin")).await;

        // The cheap fingerprint gate runs BEFORE the model is deserialized.
        let stored_fp = ModelArtifact::load_fingerprint_in(&dir, &hash).unwrap();
        assert!(check_architecture(&stored_fp, pm.fingerprint()).compatible);

        let recovered = ProductionModel::load_for_install_in(&dir, &hash, pm.fingerprint())
            .expect("a compatible checkpoint must load");
        assert!((recovered.token_embeddings[1] - (marker + 2.0)).abs() < 1e-6);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
