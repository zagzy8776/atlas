// src/learning/pipeline.rs
// The connected experience → learning pipeline.
//
// This is the INTEGRATION layer. Everything it uses was already built and tested
// in isolation (`record`, `replay`, `checkpoint`); this module wires them into one
// object the cognitive loop can feed and an operator can inspect.
//
// It is deliberately the ONLY place that evaluates eligibility, appends to the
// replay buffer, or promotes a checkpoint — so there is exactly one auditable path.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use super::checkpoint::{
    compare, CheckpointMeta, EvaluationSummary, ModelRegistry, PromotionDecision, RegressionReport,
    TrainingJob,
};
use super::record::{Eligibility, ExperienceRecord};
use super::replay::{ReplayBuffer, ReplayStats, SampleRejection, Split};

/// One experience plus what happened to it. Kept separately from the record so the
/// negative path is auditable: an UNREVIEWED record must be visibly "collected but
/// never used".
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExperienceTrace {
    pub experience_id: String,
    pub kind: String,
    pub source: String,
    pub eligibility: Eligibility,
    pub use_as: String,
    pub quality: f32,
    pub eligibility_reason: String,
    /// True ONLY when it actually entered the replay buffer.
    pub entered_replay: bool,
}

/// The connected pipeline.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LearningPipeline {
    pub dataset_version: String,
    /// Every experience observed, eligible or not, in order.
    pub experiences: Vec<ExperienceTrace>,
    /// Full records for eligible experiences only, so replay can be rebuilt.
    pub eligible_records: Vec<ExperienceRecord>,
    pub replay: ReplayBuffer,
    pub registry: ModelRegistry,
    pub jobs: Vec<TrainingJob>,
    /// Promotion decisions, newest last, with the full report.
    pub decisions: Vec<RegressionReport>,
    /// Filesystem path for persistence, if any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,
}

/// What happened when an experience was observed.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ObserveOutcome {
    pub experience_id: String,
    pub eligibility: Eligibility,
    pub use_as: String,
    pub entered_replay: bool,
    pub reason: String,
}

fn use_as_str(u: super::record::UseAsTraining) -> String {
    match u {
        super::record::UseAsTraining::PositiveTarget => "positive_target",
        super::record::UseAsTraining::CorrectionPair => "correction_pair",
        super::record::UseAsTraining::None => "none",
    }
    .to_string()
}

/// Hash an EXPLICIT training corpus, order-independently and deduplicated.
///
/// WHY THIS IS NOT `LearningPipeline::dataset_hash`
/// ----------------------------------------------
/// `dataset_hash` hashes the REPLAY train split. `/learning/train` can instead be
/// driven by an explicit `documents` array — and in that case the replay hash
/// described a corpus the run never trained on, so the job published provenance
/// for the wrong data. This function hashes what was ACTUALLY used, so a
/// checkpoint's `dataset_hash` always answers "what was this trained on?".
pub fn hash_corpus(docs: &[(String, String)]) -> String {
    let mut items: Vec<String> = docs
        .iter()
        .map(|(text, source)| format!("{source}|{text}"))
        .collect();
    // Order- and duplicate-independent: the same corpus reordered, or with
    // repeats, is the same dataset.
    items.sort();
    items.dedup();
    super::checkpoint::content_hash(items.join("\n").as_bytes())
}

impl LearningPipeline {
    pub fn new(dataset_version: impl Into<String>) -> Self {
        let v = dataset_version.into();
        Self {
            replay: ReplayBuffer::new(v.clone()),
            experiences: Vec::new(),
            eligible_records: Vec::new(),
            registry: ModelRegistry::new(),
            jobs: Vec::new(),
            decisions: Vec::new(),
            path: None,
            dataset_version: v,
        }
    }

    pub fn with_path(mut self, p: impl Into<String>) -> Self {
        self.path = Some(p.into());
        self
    }

    /// The single entry point for the cognitive loop.
    ///
    /// Evaluates the record, records the trace, and appends to replay ONLY if it
    /// is eligible. Ineligible records are kept as evidence but never used.
    pub fn observe(&mut self, mut rec: ExperienceRecord, now: u64) -> ObserveOutcome {
        rec.evaluate();
        let mut entered = false;
        if rec.eligibility == Eligibility::Eligible && self.replay.append(&rec, now).is_some() {
            entered = true;
            self.eligible_records.push(rec.clone());
        }
        let use_as = use_as_str(rec.use_as);
        self.experiences.push(ExperienceTrace {
            experience_id: rec.experience_id.clone(),
            kind: rec.kind.as_str().to_string(),
            source: rec.source.as_str().to_string(),
            eligibility: rec.eligibility,
            use_as: use_as.clone(),
            quality: rec.quality.score,
            eligibility_reason: rec.eligibility_reason.clone(),
            entered_replay: entered,
        });
        let _ = self.save();
        ObserveOutcome {
            experience_id: rec.experience_id,
            eligibility: rec.eligibility,
            use_as,
            entered_replay: entered,
            reason: rec.eligibility_reason,
        }
    }
}

impl LearningPipeline {
    /// Eligibility counts, for `/learning/status`.
    pub fn eligibility_counts(&self) -> BTreeMap<String, usize> {
        let mut m: BTreeMap<String, usize> = BTreeMap::new();
        for e in &self.experiences {
            let k = match e.eligibility {
                Eligibility::Unreviewed => "unreviewed",
                Eligibility::Eligible => "eligible",
                Eligibility::Rejected => "rejected",
                Eligibility::Quarantined => "quarantined",
                Eligibility::UsedForTraining => "used_for_training",
            };
            *m.entry(k.to_string()).or_insert(0) += 1;
        }
        m
    }

    pub fn replay_stats(&self) -> ReplayStats {
        self.replay.stats()
    }

    /// Register a candidate checkpoint (refuses incomplete metadata).
    pub fn set_candidate(&mut self, c: CheckpointMeta) -> Result<(), String> {
        let r = self.registry.set_candidate(c);
        let _ = self.save();
        r
    }

    /// Evaluate a candidate against production and promote ONLY if it passes.
    ///
    /// Returns the report either way — a REJECT is a result, not an error.
    pub fn evaluate_and_maybe_promote(
        &mut self,
        before: &EvaluationSummary,
        after: &EvaluationSummary,
    ) -> Result<RegressionReport, String> {
        let cand = self
            .registry
            .candidate
            .clone()
            .ok_or_else(|| "no candidate checkpoint".to_string())?;
        let prod_id = self
            .registry
            .production
            .as_ref()
            .map(|p| p.checkpoint_id.clone())
            .unwrap_or_else(|| "(none)".to_string());
        let report = compare(&prod_id, &cand.checkpoint_id, before, after);
        if report.decision == PromotionDecision::Promote {
            self.registry.promote(&report)?;
        }
        self.decisions.push(report.clone());
        let _ = self.save();
        Ok(report)
    }

    pub fn rollback(&mut self) -> Result<String, String> {
        let r = self.registry.rollback();
        let _ = self.save();
        r
    }

    pub fn add_job(&mut self, job: TrainingJob) {
        self.jobs.push(job);
        let _ = self.save();
    }

    /// Sample a training batch, propagating the anti-collapse refusal.
    pub fn sample(&self, n: usize, seed: u64) -> Result<usize, SampleRejection> {
        self.replay.sample_train(n, seed).map(|v| v.len())
    }

    /// Deterministic dataset hash over the TRAIN split — goes into checkpoint metadata.
    pub fn dataset_hash(&self) -> String {
        let mut train: Vec<&super::replay::StoredExample> = self.replay.in_split(Split::Train);
        train.sort_by(|a, b| a.content_hash.cmp(&b.content_hash));
        let acc: String = train.iter().map(|e| e.content_hash.clone()).collect();
        super::checkpoint::hash_str(&format!("{}|{}", self.dataset_version, acc))
    }

    pub fn save(&self) -> std::io::Result<()> {
        let Some(p) = &self.path else {
            return Ok(());
        };
        let json = serde_json::to_string_pretty(self)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
        std::fs::write(p, json)
    }

    pub fn load(path: &str) -> std::io::Result<Self> {
        let t = std::fs::read_to_string(path)?;
        let mut me: Self = serde_json::from_str(&t)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
        me.path = Some(path.to_string());
        Ok(me)
    }

    pub fn load_or_new(path: &str, version: &str) -> Self {
        Self::load(path).unwrap_or_else(|_| Self::new(version).with_path(path))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::learning::checkpoint::HyperParams;
    use crate::learning::record::{
        ExperienceKind, ObservedOutcome, SourceCategory, VerificationResult,
    };

    fn verified(n: usize) -> ExperienceRecord {
        let mut e = ExperienceRecord::new(
            n as u64,
            "s",
            ExperienceKind::ToolUse,
            format!("task {n}"),
            format!("tool result {n}"),
            SourceCategory::VerifiedToolResult,
            "ds-v1",
        )
        .with_verification(VerificationResult::ToolSucceeded);
        e.observed = ObservedOutcome {
            tool_succeeded: Some(true),
            ..Default::default()
        };
        e
    }

    fn unverified(n: usize) -> ExperienceRecord {
        ExperienceRecord::new(
            n as u64,
            "s",
            ExperienceKind::Conversation,
            format!("q{n}"),
            format!("an unverified answer {n}"),
            SourceCategory::ModelGenerated,
            "ds-v1",
        )
    }

    fn meta(id: &str) -> CheckpointMeta {
        CheckpointMeta {
            checkpoint_id: id.into(),
            content_hash: "c".into(),
            dataset_hash: "d".into(),
            tokenizer_hash: "t".into(),
            base_checkpoint_hash: "b".into(),
            config_hash: "k".into(),
            created_at: 1,
            job_id: "job1".into(),
            // A real architecture, so promotion exercises the gate rather than
            // sidestepping it.
            fingerprint: Some(crate::learning::lifecycle::ArchitectureFingerprint {
                model_family: "test-family".into(),
                vocab_size: 260,
                embed_dim: 16,
                hidden_dim: 32,
                num_layers: 1,
                num_heads: 2,
                head_dim: 8,
                context_length: 8,
                parameter_count: 1_000,
                tokenizer_hash: "t0k3n".into(),
            }),
        }
    }

    fn baseline() -> EvaluationSummary {
        EvaluationSummary {
            validation_loss: 5.0,
            test_loss: 5.1,
            perplexity: 150.0,
            code_compile_success: 0.9,
            unit_test_success: 0.9,
            instruction_following: 0.9,
            regression_suite_passed: true,
        }
    }

    /// NEGATIVE PATH A: a bad experience is collected but never used.
    #[test]
    fn unverified_experiences_are_collected_but_never_enter_replay() {
        let mut p = LearningPipeline::new("ds-v1");
        let out = p.observe(unverified(1), 1);
        assert_eq!(out.eligibility, Eligibility::Unreviewed);
        assert!(!out.entered_replay, "an unverified answer must not enter training");
        assert_eq!(p.replay.len(), 0);
        assert_eq!(p.experiences.len(), 1, "it is still visible as evidence");
        assert!(!p.experiences[0].entered_replay);
        assert_eq!(p.eligibility_counts().get("unreviewed"), Some(&1));
    }

    /// POSITIVE PATH: a verified experience is eligible and DOES enter replay.
    #[test]
    fn verified_experiences_become_replay_examples() {
        let mut p = LearningPipeline::new("ds-v1");
        let out = p.observe(verified(1), 1);
        assert_eq!(out.eligibility, Eligibility::Eligible);
        assert!(out.entered_replay);
        assert_eq!(p.replay.len(), 1);
        assert_eq!(p.eligible_records.len(), 1);
    }

    #[test]
    fn dataset_hash_reflects_the_train_split() {
        let mut p = LearningPipeline::new("ds-v1");
        let h0 = p.dataset_hash();
        for n in 0..40 {
            p.observe(verified(n), 1);
        }
        assert_ne!(h0, p.dataset_hash(), "dataset hash must reflect the data");
    }

    // ── D10: the recorded dataset_hash must describe the corpus actually used ──

    #[test]
    fn corpus_hash_is_order_and_duplicate_independent() {
        let a = vec![
            ("one".to_string(), "s".to_string()),
            ("two".to_string(), "s".to_string()),
        ];
        let b = vec![
            ("two".to_string(), "s".to_string()),
            ("one".to_string(), "s".to_string()),
            ("one".to_string(), "s".to_string()),
        ];
        assert_eq!(
            hash_corpus(&a),
            hash_corpus(&b),
            "reordering or repeating a corpus must not change its identity"
        );
        let c = vec![("three".to_string(), "s".to_string())];
        assert_ne!(hash_corpus(&a), hash_corpus(&c), "different corpora must differ");
        assert!(!hash_corpus(&[]).is_empty(), "an empty corpus still hashes");
    }

    /// The explicit-corpus hash and the replay hash are DIFFERENT quantities, which
    /// is exactly why recording one in place of the other was a provenance defect.
    #[test]
    fn the_corpus_hash_is_not_the_replay_hash() {
        let p = LearningPipeline::new("ds-v1");
        let docs = vec![("hello".to_string(), "request".to_string())];
        assert_ne!(hash_corpus(&docs), p.dataset_hash());
    }

    /// NEGATIVE PATH B: loss improves, coding collapses ⇒ REJECT, production intact.
    #[test]
    fn a_regressing_candidate_is_rejected_and_production_survives() {
        let mut p = LearningPipeline::new("ds-v1");
        p.registry.production = Some(meta("v1"));

        let before = baseline();
        let after = EvaluationSummary {
            validation_loss: 3.0,
            test_loss: 3.1,
            perplexity: 60.0,
            code_compile_success: 0.1, // capability collapsed
            ..before.clone()
        };

        p.set_candidate(meta("v2")).unwrap();
        let report = p.evaluate_and_maybe_promote(&before, &after).unwrap();
        assert_eq!(report.decision, PromotionDecision::Reject);
        assert!(!report.regressions.is_empty());
        assert_eq!(
            p.registry.production.as_ref().unwrap().checkpoint_id,
            "v1",
            "production must be unchanged after a rejection"
        );
        assert!(
            p.registry.candidate.is_some(),
            "candidate preserved for inspection"
        );
    }

    #[test]
    fn a_clean_improvement_promotes() {
        let mut p = LearningPipeline::new("ds-v1");
        p.registry.production = Some(meta("v1"));
        let before = baseline();
        let after = EvaluationSummary {
            validation_loss: 3.0,
            test_loss: 3.1,
            perplexity: 60.0,
            ..before.clone()
        };
        p.set_candidate(meta("v2")).unwrap();
        let report = p.evaluate_and_maybe_promote(&before, &after).unwrap();
        assert_eq!(report.decision, PromotionDecision::Promote);
        assert_eq!(p.registry.production.as_ref().unwrap().checkpoint_id, "v2");
        assert!(p.registry.can_rollback());
    }

    #[test]
    fn jobs_are_recorded_with_their_status() {
        let mut p = LearningPipeline::new("ds-v1");
        let job = TrainingJob::new("job1", "ds-v1", "dh", "th", "bh", HyperParams::default(), 7, 1)
            .fail("synthetic failure", 2);
        p.add_job(job);
        assert_eq!(p.jobs.len(), 1);
        assert!(p.jobs[0].error.is_some());
    }

    /// RESTART: the pipeline survives a round trip with history intact.
    #[test]
    fn pipeline_survives_a_round_trip() {
        let path = std::env::temp_dir().join("atlas_pipeline_test.json");
        let ps = path.to_string_lossy().to_string();
        let _ = std::fs::remove_file(&ps);

        {
            let mut p = LearningPipeline::new("ds-v1").with_path(&ps);
            for n in 0..20 {
                p.observe(verified(n), 1);
            }
            p.observe(unverified(99), 1);
            p.save().unwrap();
        }
        let back = LearningPipeline::load(&ps).unwrap();
        assert_eq!(back.replay.len(), 20);
        assert_eq!(back.experiences.len(), 21);
        assert_eq!(back.eligibility_counts().get("unreviewed"), Some(&1));
        assert_eq!(back.dataset_version, "ds-v1");
        let _ = std::fs::remove_file(&ps);
    }
}
