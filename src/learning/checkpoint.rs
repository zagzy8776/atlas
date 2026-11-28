// src/learning/checkpoint.rs
// Training jobs, checkpoints, evaluation comparison, and evidence-gated promotion.
//
// THE CENTRAL RULE
// ----------------
// A checkpoint is NEVER promoted because training loss went down. Promotion
// requires that the candidate has been evaluated on held-out data it never
// trained on, that no existing capability regressed, and that at least one
// metric actually improved. A failed run cannot replace production, and a worse
// checkpoint cannot be promoted.
//
// A checkpoint without reproducibility metadata is INCOMPLETE — `is_complete()`
// enforces that, so "why did this checkpoint change?" is always answerable.

use serde::{Deserialize, Serialize};

use super::record::fnv1a_bytes;

/// Hash arbitrary bytes/serialized weights into a stable content hash.
pub fn content_hash(bytes: &[u8]) -> String {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in bytes {
        h ^= *b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    format!("{h:016x}")
}

/// Convenience: hash a string.
pub fn hash_str(s: &str) -> String {
    format!("{:016x}", fnv1a_bytes(s))
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct HyperParams {
    pub lr: f32,
    pub steps: usize,
    pub batch_size: usize,
    pub seq_len: usize,
}

impl Default for HyperParams {
    fn default() -> Self {
        Self { lr: 0.03, steps: 200, batch_size: 4, seq_len: 32 }
    }
}

impl HyperParams {
    pub fn hash(&self) -> String {
        hash_str(&format!(
            "{}|{}|{}|{}",
            self.lr, self.steps, self.batch_size, self.seq_len
        ))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum JobStatus {
    Created,
    Running,
    Completed,
    Failed,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct JobMetrics {
    pub loss_start: f32,
    pub loss_end: f32,
    pub steps: usize,
    pub tokens: usize,
    pub tokens_per_sec: f32,
    pub mean_grad_norm: f32,
    pub wall_seconds: f32,
}

/// A training run, with everything needed to reproduce it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrainingJob {
    pub job_id: String,
    pub dataset_version: String,
    pub dataset_hash: String,
    pub tokenizer_hash: String,
    pub base_checkpoint_hash: String,
    pub hyperparameters: HyperParams,
    pub seed: u64,
    pub start_time: u64,
    pub end_time: Option<u64>,
    pub status: JobStatus,
    pub metrics: Option<JobMetrics>,
    /// Present only when the run failed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

impl TrainingJob {
    pub fn new(
        job_id: impl Into<String>,
        dataset_version: impl Into<String>,
        dataset_hash: impl Into<String>,
        tokenizer_hash: impl Into<String>,
        base_checkpoint_hash: impl Into<String>,
        hyperparameters: HyperParams,
        seed: u64,
        start_time: u64,
    ) -> Self {
        Self {
            job_id: job_id.into(),
            dataset_version: dataset_version.into(),
            dataset_hash: dataset_hash.into(),
            tokenizer_hash: tokenizer_hash.into(),
            base_checkpoint_hash: base_checkpoint_hash.into(),
            hyperparameters,
            seed,
            start_time,
            end_time: None,
            status: JobStatus::Created,
            metrics: None,
            error: None,
        }
    }

    pub fn finish(mut self, metrics: JobMetrics, end_time: u64) -> Self {
        self.status = JobStatus::Completed;
        self.metrics = Some(metrics);
        self.end_time = Some(end_time);
        self
    }

    pub fn fail(mut self, err: impl Into<String>, end_time: u64) -> Self {
        self.status = JobStatus::Failed;
        self.error = Some(err.into());
        self.end_time = Some(end_time);
        self
    }
}

/// A checkpoint together with the metadata that makes it reproducible.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CheckpointMeta {
    pub checkpoint_id: String,
    /// Hash of the model content itself.
    pub content_hash: String,
    pub dataset_hash: String,
    pub tokenizer_hash: String,
    pub base_checkpoint_hash: String,
    pub config_hash: String,
    pub created_at: u64,
    /// The job that produced it.
    pub job_id: String,
    /// THE ARCHITECTURE this checkpoint was trained on.
    ///
    /// `Option` for backward compatibility with checkpoints written before the
    /// production model lifecycle existed. Such a checkpoint has no recorded
    /// architecture, so it can never be *verified as installable* — it may still be
    /// evaluated, but the gate refuses to let it reach production rather than
    /// guessing that its shape happens to match.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fingerprint: Option<super::lifecycle::ArchitectureFingerprint>,
}

impl CheckpointMeta {
    /// A checkpoint is COMPLETE only when every reproducibility field is present.
    /// An incomplete checkpoint may be produced experimentally but never promoted.
    pub fn is_complete(&self) -> bool {
        !self.content_hash.is_empty()
            && !self.dataset_hash.is_empty()
            && !self.tokenizer_hash.is_empty()
            && !self.base_checkpoint_hash.is_empty()
            && !self.config_hash.is_empty()
            && !self.job_id.is_empty()
    }

    /// One-line explanation, for "why did this checkpoint change?".
    pub fn provenance(&self) -> String {
        format!(
            "checkpoint {} produced by job {}: model={} dataset={} tokenizer={} base={} config={}",
            self.checkpoint_id,
            self.job_id,
            self.content_hash,
            self.dataset_hash,
            self.tokenizer_hash,
            self.base_checkpoint_hash,
            self.config_hash
        )
    }
}


/// Held-out evaluation of one checkpoint. All rates are in [0, 1].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EvaluationSummary {
    pub validation_loss: f32,
    pub test_loss: f32,
    pub perplexity: f32,
    pub code_compile_success: f32,
    pub unit_test_success: f32,
    pub instruction_following: f32,
    /// Result of the existing capability suite (regression check).
    pub regression_suite_passed: bool,
}

impl Default for EvaluationSummary {
    fn default() -> Self {
        Self {
            validation_loss: f32::NAN,
            test_loss: f32::NAN,
            perplexity: f32::NAN,
            code_compile_success: 0.0,
            unit_test_success: 0.0,
            instruction_following: 0.0,
            regression_suite_passed: false,
        }
    }
}

impl EvaluationSummary {
    fn lower_is_better(&self) -> [(&'static str, f32); 3] {
        [
            ("validation_loss", self.validation_loss),
            ("test_loss", self.test_loss),
            ("perplexity", self.perplexity),
        ]
    }
    fn higher_is_better(&self) -> [(&'static str, f32); 3] {
        [
            ("code_compile_success", self.code_compile_success),
            ("unit_test_success", self.unit_test_success),
            ("instruction_following", self.instruction_following),
        ]
    }
}

/// Relative change below this counts as "no meaningful change".
pub const PROMOTION_TOLERANCE: f32 = 0.01;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PromotionDecision {
    /// No regression and at least one improvement — safe to promote.
    Promote,
    /// A regression was found, or the capability suite failed.
    Reject,
    /// No regression, but no measurable improvement either. Keep it aside.
    Experimental,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RegressionReport {
    pub previous_checkpoint: String,
    pub candidate_checkpoint: String,
    pub improvements: Vec<String>,
    pub regressions: Vec<String>,
    pub decision: PromotionDecision,
    pub reason: String,
}

/// Compare two evaluations. This is where "did ATLAS actually improve?" is decided.
pub fn compare(
    previous: &str,
    candidate: &str,
    before: &EvaluationSummary,
    after: &EvaluationSummary,
) -> RegressionReport {
    let mut improvements = Vec::new();
    let mut regressions = Vec::new();

    // Refuse to reason about unmeasured data.
    if !after.validation_loss.is_finite() || !after.test_loss.is_finite() {
        return RegressionReport {
            previous_checkpoint: previous.to_string(),
            candidate_checkpoint: candidate.to_string(),
            improvements,
            regressions,
            decision: PromotionDecision::Reject,
            reason: "candidate evaluation is not finite; refusing to promote unmeasured data"
                .to_string(),
        };
    }

    for (name, b) in before.lower_is_better() {
        let a = match after.lower_is_better().iter().find(|(n, _)| *n == name) {
            Some((_, v)) => *v,
            None => continue,
        };
        let rel = (b - a).abs() / b.abs().max(1e-6);
        if rel > PROMOTION_TOLERANCE {
            if a < b {
                improvements.push(format!("{name}: {b:.4} -> {a:.4}"));
            } else {
                regressions.push(format!("{name}: {b:.4} -> {a:.4}"));
            }
        }
    }
    for (name, b) in before.higher_is_better() {
        let a = match after.higher_is_better().iter().find(|(n, _)| *n == name) {
            Some((_, v)) => *v,
            None => continue,
        };
        if (a - b).abs() > PROMOTION_TOLERANCE {
            if a > b {
                improvements.push(format!("{name}: {b:.4} -> {a:.4}"));
            } else {
                regressions.push(format!("{name}: {b:.4} -> {a:.4}"));
            }
        }
    }

    let (decision, reason) = if !after.regression_suite_passed {
        (
            PromotionDecision::Reject,
            "capability regression suite failed".to_string(),
        )
    } else if !regressions.is_empty() {
        (
            PromotionDecision::Reject,
            format!("{} metric(s) regressed", regressions.len()),
        )
    } else if improvements.is_empty() {
        (
            PromotionDecision::Experimental,
            "no measurable improvement over the current checkpoint".to_string(),
        )
    } else {
        (
            PromotionDecision::Promote,
            format!("{} metric(s) improved with no regression", improvements.len()),
        )
    };

    RegressionReport {
        previous_checkpoint: previous.to_string(),
        candidate_checkpoint: candidate.to_string(),
        improvements,
        regressions,
        decision,
        reason,
    }
}

/// Tracks which checkpoint is trusted, which is a candidate, and the rollback chain.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ModelRegistry {
    pub production: Option<CheckpointMeta>,
    pub candidate: Option<CheckpointMeta>,
    /// Previous production checkpoints, newest last — the rollback chain.
    pub history: Vec<CheckpointMeta>,
}

impl ModelRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn set_candidate(&mut self, c: CheckpointMeta) -> Result<(), String> {
        if !c.is_complete() {
            return Err(format!(
                "candidate checkpoint {} lacks reproducibility metadata",
                c.checkpoint_id
            ));
        }
        // ARCHITECTURE GATE. Checking HERE, not only at install time, means a
        // candidate that could never be installed never enters the registry at all —
        // so it cannot be evaluated, promoted, or mistaken for progress.
        self.check_architecture_gate(&c)?;
        self.candidate = Some(c);
        Ok(())
    }

    /// Refuse a candidate that could never be installed into production.
    ///
    /// Rules:
    ///   * a candidate recording NO architecture is refused — it can never be
    ///     verified later, because there is nothing to compare;
    ///   * if production exists and records an architecture, the candidate must
    ///     match it, and every differing field is reported;
    ///   * if no production checkpoint is recorded yet, a fingerprinted candidate
    ///     is accepted, since there is nothing to match against.
    pub fn check_architecture_gate(&self, c: &CheckpointMeta) -> Result<(), String> {
        let candidate_fp = match &c.fingerprint {
            Some(fp) => fp,
            None => {
                return Err(format!(
                    "candidate {} records no architecture fingerprint, so it can never be \
                     verified as installable; refusing it as a candidate",
                    c.checkpoint_id
                ))
            }
        };
        let production_fp = match &self.production {
            None => return Ok(()),
            Some(p) => match &p.fingerprint {
                Some(fp) => fp,
                None => {
                    return Err(format!(
                        "production checkpoint {} records no architecture fingerprint, so \
                         compatibility with candidate {} cannot be verified",
                        p.checkpoint_id, c.checkpoint_id
                    ))
                }
            },
        };
        let verdict = super::lifecycle::check_architecture(candidate_fp, production_fp);
        if verdict.compatible {
            Ok(())
        } else {
            Err(format!(
                "{} Differing fields: {}",
                verdict.reason,
                verdict.mismatches.join("; ")
            ))
        }
    }

    /// Promote the candidate — ONLY on an explicit `Promote` decision.
    ///
    /// Refuses on `Reject` and `Experimental`, refuses when there is no candidate,
    /// and refuses an incomplete checkpoint. The previous production checkpoint is
    /// retained in `history` so rollback is always possible.
    pub fn promote(&mut self, report: &RegressionReport) -> Result<String, String> {
        if report.decision != PromotionDecision::Promote {
            return Err(format!(
                "promotion refused ({:?}): {}",
                report.decision, report.reason
            ));
        }
        let cand = self
            .candidate
            .clone()
            .ok_or_else(|| "no candidate checkpoint to promote".to_string())?;
        if !cand.is_complete() {
            return Err(format!(
                "candidate {} lacks reproducibility metadata",
                cand.checkpoint_id
            ));
        }
        // Re-check the architecture at the RELEASE point, not only when the
        // candidate was registered: `candidate` can also arrive from a deserialized
        // registry, which never passed through `set_candidate`.
        self.check_architecture_gate(&cand)
            .map_err(|e| format!("promotion refused: {e}"))?;
        if let Some(prev) = self.production.take() {
            self.history.push(prev);
        }
        let id = cand.checkpoint_id.clone();
        self.production = Some(cand);
        self.candidate = None;
        Ok(id)
    }

    /// Restore the most recent previous production checkpoint.
    pub fn rollback(&mut self) -> Result<String, String> {
        let prev = self
            .history
            .pop()
            .ok_or_else(|| "no previous checkpoint to roll back to".to_string())?;
        if let Some(cur) = self.production.take() {
            self.history.push(cur);
        }
        let id = prev.checkpoint_id.clone();
        self.production = Some(prev);
        Ok(id)
    }

    pub fn can_rollback(&self) -> bool {
        !self.history.is_empty()
    }
}

// ── Persisted checkpoint weights (Step 6) ────────────────────────────────────
//
// WHY THIS EXISTS
// ---------------
// `CheckpointMeta` used to record only HASHES. Nothing ever serialized the
// weights, so a "promoted" checkpoint was a bookkeeping event: the next boot and
// the next training run both started from a fresh initialisation and the learning
// was discarded. Promotion is only real if ATLAS actually boots on the checkpoint.
//
// The file name IS the content hash, which makes the hash self-verifying on load:
// a truncated or swapped file cannot masquerade as the checkpoint it claims to be.

/// Directory holding serialized checkpoint weights.
pub const CHECKPOINT_DIR: &str = "checkpoints";

/// Path of the weights file for a content hash, inside an explicit directory.
pub fn weights_path_in(dir: &str, content_hash: &str) -> String {
    format!("{dir}/{content_hash}.bin")
}

/// Path of the weights file for a content hash, in the default directory.
pub fn weights_path(content_hash: &str) -> String {
    weights_path_in(CHECKPOINT_DIR, content_hash)
}

/// Persist serialized weights. Returns the path written.
///
/// Writes to a temp file and renames, so an interrupted write cannot leave a
/// half-written checkpoint that would fail verification confusingly later.
pub fn save_weights_in(dir: &str, content_hash: &str, bytes: &[u8]) -> std::io::Result<String> {
    std::fs::create_dir_all(dir)?;
    let path = weights_path_in(dir, content_hash);
    let tmp = format!("{path}.tmp");
    std::fs::write(&tmp, bytes)?;
    std::fs::rename(&tmp, &path)?;
    Ok(path)
}

/// Persist serialized weights in the default directory.
pub fn save_weights(content_hash: &str, bytes: &[u8]) -> std::io::Result<String> {
    save_weights_in(CHECKPOINT_DIR, content_hash, bytes)
}

/// Load and VERIFY serialized weights for a checkpoint, from an explicit directory.
///
/// Returns `Err` when the file is missing or its re-hash does not match
/// `content_hash`. Failing loudly is the point: silently falling back to a fresh
/// model would hide exactly the bug this function exists to fix.
pub fn load_weights_in(dir: &str, expected_hash: &str) -> Result<Vec<u8>, String> {
    let path = weights_path_in(dir, expected_hash);
    let bytes = std::fs::read(&path)
        .map_err(|e| format!("checkpoint weights not readable at {path}: {e}"))?;
    // Re-hash the bytes actually read, rather than trusting the file name.
    let actual = content_hash(&bytes);
    if actual != expected_hash {
        return Err(format!(
            "checkpoint weights at {path} FAIL the integrity check: \
             metadata says {expected_hash}, the file hashes to {actual}"
        ));
    }
    Ok(bytes)
}

/// Load and verify from the default directory.
pub fn load_weights(expected_hash: &str) -> Result<Vec<u8>, String> {
    load_weights_in(CHECKPOINT_DIR, expected_hash)
}

/// Is a checkpoint's weight file present AND verifiable right now?
pub fn weights_loadable(expected_hash: &str) -> bool {
    load_weights(expected_hash).is_ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A representative architecture fingerprint.
    ///
    /// Built as a literal rather than by constructing a Transformer, so the fixture
    /// stays fast — but EVERY field the gate compares is populated, so a
    /// fingerprint-less checkpoint is never accidentally what a test asserts on.
    fn fp(vocab: usize, layers: usize) -> crate::learning::lifecycle::ArchitectureFingerprint {
        crate::learning::lifecycle::ArchitectureFingerprint {
            model_family: "test-family".into(),
            vocab_size: vocab,
            embed_dim: 16,
            hidden_dim: 32,
            num_layers: layers,
            num_heads: 2,
            head_dim: 8,
            context_length: 8,
            parameter_count: 1_000 * layers as u64,
            tokenizer_hash: "t0k3n".into(),
        }
    }

    fn meta(id: &str) -> CheckpointMeta {
        CheckpointMeta {
            checkpoint_id: id.to_string(),
            content_hash: "c0ffee".into(),
            dataset_hash: "d00d".into(),
            tokenizer_hash: "t0k".into(),
            base_checkpoint_hash: "ba5e".into(),
            config_hash: "c0nf".into(),
            created_at: 1,
            job_id: "job1".into(),
            fingerprint: Some(fp(260, 1)),
        }
    }

    fn eval(v: f32, t: f32, ppl: f32, suite: bool) -> EvaluationSummary {
        EvaluationSummary {
            validation_loss: v,
            test_loss: t,
            perplexity: ppl,
            code_compile_success: 0.5,
            unit_test_success: 0.5,
            instruction_following: 0.5,
            regression_suite_passed: suite,
        }
    }

    #[test]
    fn a_checkpoint_without_metadata_is_incomplete() {
        let mut m = meta("ck1");
        assert!(m.is_complete());
        m.dataset_hash = String::new();
        assert!(!m.is_complete(), "missing dataset hash must be incomplete");
    }

    #[test]
    fn an_incomplete_checkpoint_cannot_become_a_candidate() {
        let mut reg = ModelRegistry::new();
        let mut m = meta("ck1");
        m.config_hash = String::new();
        assert!(reg.set_candidate(m).is_err());
        assert!(reg.candidate.is_none());
    }

    #[test]
    fn genuine_improvement_promotes() {
        let r = compare(
            "prev",
            "cand",
            &eval(5.0, 5.1, 150.0, true),
            &eval(4.0, 4.2, 120.0, true),
        );
        assert_eq!(r.decision, PromotionDecision::Promote);
        assert_eq!(r.improvements.len(), 3);
        assert!(r.regressions.is_empty());
    }

    /// THE CRITICAL RULE: improved loss but a broken capability ⇒ REJECT.
    #[test]
    fn improvement_with_a_regression_is_rejected() {
        let before = EvaluationSummary {
            code_compile_success: 0.9,
            ..eval(5.0, 5.1, 150.0, true)
        };
        let after = EvaluationSummary {
            code_compile_success: 0.2,
            ..eval(3.0, 3.1, 60.0, true)
        };
        let r = compare("prev", "cand", &before, &after);
        assert_eq!(r.decision, PromotionDecision::Reject);
        assert!(!r.regressions.is_empty(), "the regression must be named");
    }

    #[test]
    fn a_failed_capability_suite_is_always_rejected() {
        let r = compare(
            "prev",
            "cand",
            &eval(5.0, 5.1, 150.0, true),
            &eval(1.0, 1.0, 10.0, false),
        );
        assert_eq!(r.decision, PromotionDecision::Reject);
        assert!(r.reason.contains("regression suite"));
    }

    #[test]
    fn no_measurable_change_is_experimental_not_promoted() {
        let r = compare(
            "prev",
            "cand",
            &eval(5.0, 5.1, 150.0, true),
            &eval(5.0, 5.1, 150.0, true),
        );
        assert_eq!(r.decision, PromotionDecision::Experimental);
    }

    /// FAILURE INJECTION: unmeasured data must not be promoted.
    #[test]
    fn a_non_finite_evaluation_cannot_be_promoted() {
        let after = EvaluationSummary {
            validation_loss: f32::NAN,
            ..eval(1.0, 1.0, 10.0, true)
        };
        let r = compare("prev", "cand", &eval(5.0, 5.1, 150.0, true), &after);
        assert_eq!(r.decision, PromotionDecision::Reject);
        assert!(r.reason.contains("not finite"));
    }

    #[test]
    fn promotion_only_happens_on_an_explicit_promote_decision() {
        let mut reg = ModelRegistry::new();
        reg.set_candidate(meta("ck1")).unwrap();
        let worse = compare("p", "c", &eval(5.0, 5.0, 100.0, true), &eval(9.0, 9.0, 900.0, true));
        assert!(reg.promote(&worse).is_err(), "a worse checkpoint must not be promoted");
        assert!(reg.production.is_none());

        let better = compare("p", "c", &eval(5.0, 5.0, 100.0, true), &eval(3.0, 3.0, 40.0, true));
        assert_eq!(reg.promote(&better).unwrap(), "ck1");
        assert_eq!(reg.production.as_ref().unwrap().checkpoint_id, "ck1");
    }

    /// FAILURE INJECTION: a failed run cannot replace production.
    #[test]
    fn a_failed_training_run_does_not_touch_production() {
        let mut reg = ModelRegistry::new();
        reg.production = Some(meta("trusted"));
        let job = TrainingJob::new(
            "job2",
            "ds-v1",
            "dh",
            "th",
            "trusted-hash",
            HyperParams::default(),
            7,
            100,
        )
        .fail("OOM after 3 steps", 200);
        assert_eq!(job.status, JobStatus::Failed);
        assert!(job.error.is_some());
        assert!(reg.candidate.is_none(), "a failed job produces no candidate");
        assert_eq!(reg.production.as_ref().unwrap().checkpoint_id, "trusted");
    }

    #[test]
    fn rollback_restores_the_previous_checkpoint() {
        let mut reg = ModelRegistry::new();
        reg.production = Some(meta("v1"));
        reg.set_candidate(meta("v2")).unwrap();
        let better = compare("v1", "v2", &eval(5.0, 5.0, 100.0, true), &eval(3.0, 3.0, 40.0, true));
        reg.promote(&better).unwrap();
        assert_eq!(reg.production.as_ref().unwrap().checkpoint_id, "v2");
        assert!(reg.can_rollback());
        assert_eq!(reg.rollback().unwrap(), "v1");
        assert_eq!(reg.production.as_ref().unwrap().checkpoint_id, "v1");
    }

    /// "Why did this checkpoint change?" must be answerable.
    #[test]
    fn provenance_answers_why_a_checkpoint_changed() {
        let p = meta("ck1").provenance();
        for needle in ["job1", "c0ffee", "d00d", "t0k", "ba5e", "c0nf"] {
            assert!(p.contains(needle), "provenance must name {needle}: {p}");
        }
    }

    #[test]
    fn training_job_records_hyperparameters_and_hashes() {
        let hp = HyperParams { lr: 0.01, steps: 10, batch_size: 2, seq_len: 8 };
        let job = TrainingJob::new("j", "ds", "dh", "th", "bh", hp, 42, 1).finish(
            JobMetrics { steps: 10, tokens: 160, ..Default::default() },
            2,
        );
        assert_eq!(job.status, JobStatus::Completed);
        assert_eq!(job.seed, 42);
        assert_eq!(job.hyperparameters.steps, 10);
        assert!(!job.hyperparameters.hash().is_empty());
        assert_eq!(job.end_time, Some(2));
    }

    #[test]
    fn content_hash_is_stable_and_collision_sensitive() {
        assert_eq!(content_hash(b"abc"), content_hash(b"abc"));
        assert_ne!(content_hash(b"abc"), content_hash(b"abd"));
    }

    // ── Step 6: a promoted checkpoint must be loadable after a restart ────────

    /// Unique temp directory per test, so parallel test threads cannot collide.
    fn tmp_dir(tag: &str) -> String {
        let d = std::env::temp_dir().join(format!("atlas_ck_{}_{}", tag, std::process::id()));
        let s = d.to_string_lossy().to_string();
        let _ = std::fs::remove_dir_all(&s);
        s
    }

    #[test]
    fn persisted_weights_round_trip_and_verify() {
        let dir = tmp_dir("roundtrip");
        let bytes = vec![9u8, 8, 7, 6, 5];
        let h = content_hash(&bytes);
        let path = save_weights_in(&dir, &h, &bytes).expect("save must succeed");
        assert!(std::path::Path::new(&path).exists(), "weights file must exist");
        assert_eq!(
            load_weights_in(&dir, &h).expect("load must verify"),
            bytes,
            "the loaded bytes must be exactly what was written"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn tampered_weights_are_rejected_not_silently_loaded() {
        let dir = tmp_dir("tamper");
        let bytes = vec![1u8, 2, 3, 4];
        let h = content_hash(&bytes);
        let path = save_weights_in(&dir, &h, &bytes).unwrap();
        // Corrupt the file WITHOUT renaming it, so it still claims to be `h`.
        std::fs::write(&path, [1u8, 2, 3, 9]).unwrap();
        let err = load_weights_in(&dir, &h).expect_err("a corrupted checkpoint must not load");
        assert!(
            err.contains("integrity check"),
            "the error must name the failure: {err}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_missing_checkpoint_errors_instead_of_falling_back_to_a_fresh_model() {
        let dir = tmp_dir("missing");
        let err = load_weights_in(&dir, "deadbeefdeadbeef")
            .expect_err("a missing checkpoint must be an error, never a silent fresh init");
        assert!(err.contains("not readable"), "the error must explain why: {err}");
        assert!(!weights_loadable("deadbeefdeadbeef"));
    }

    #[test]
    fn a_saved_checkpoint_reports_itself_loadable() {
        let dir = tmp_dir("loadable");
        let bytes = vec![4u8; 32];
        let h = content_hash(&bytes);
        save_weights_in(&dir, &h, &bytes).unwrap();
        assert!(load_weights_in(&dir, &h).is_ok());
        let _ = std::fs::remove_dir_all(&dir);
    }

    // ── Phase A: the architecture gate at the registry level ─────────────────

    #[test]
    fn a_candidate_for_a_different_architecture_is_refused() {
        let mut reg = ModelRegistry::new();
        reg.production = Some(meta("prod")); // fp(260, 1)
        let mut cand = meta("cand");
        cand.fingerprint = Some(fp(64, 2)); // a genuinely different shape
        let err = reg
            .set_candidate(cand)
            .expect_err("a shape mismatch must be refused");
        assert!(err.contains("REFUSED"), "{err}");
        assert!(
            err.contains("vocab_size"),
            "the differing field must be named: {err}"
        );
        assert!(reg.candidate.is_none(), "no candidate may be registered");
    }

    #[test]
    fn a_candidate_with_the_matching_architecture_is_accepted() {
        let mut reg = ModelRegistry::new();
        reg.production = Some(meta("prod"));
        assert!(reg.set_candidate(meta("cand")).is_ok());
        assert!(reg.candidate.is_some());
    }

    #[test]
    fn a_fingerprintless_candidate_cannot_be_registered() {
        let mut reg = ModelRegistry::new();
        let mut cand = meta("cand");
        cand.fingerprint = None;
        let err = reg
            .set_candidate(cand)
            .expect_err("an unverifiable candidate must be refused");
        assert!(err.contains("no architecture fingerprint"), "{err}");
    }

    /// The release point re-checks, because a candidate can arrive by
    /// deserialization and never pass through `set_candidate`.
    #[test]
    fn promotion_refuses_a_shape_mismatched_candidate() {
        let mut reg = ModelRegistry::new();
        reg.production = Some(meta("prod"));
        // Bypass `set_candidate` to simulate a candidate restored from disk.
        let mut cand = meta("cand");
        cand.fingerprint = Some(fp(64, 2));
        reg.candidate = Some(cand);
        let before = reg.production.clone();

        let report = RegressionReport {
            previous_checkpoint: "prod".into(),
            candidate_checkpoint: "cand".into(),
            improvements: vec!["validation_loss: 5.0 -> 1.0".into()],
            regressions: Vec::new(),
            decision: PromotionDecision::Promote,
            reason: "looks great".into(),
        };
        let err = reg
            .promote(&report)
            .expect_err("an installable-architecture failure must block promotion");
        assert!(err.contains("architecture"), "{err}");
        assert_eq!(reg.production, before, "production must be untouched");
    }
}
