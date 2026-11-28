// src/learning/record.rs
// Experience records for the learning pipeline.
//
// WHY THIS IS NOT `experience.rs`
// -------------------------------
// `experience.rs` holds the small in-memory record the cognitive loop already
// uses. This module is the durable, *auditable* record the LEARNING pipeline
// needs, and it enforces the distinction the pipeline depends on:
//
//   OBSERVED OUTCOME  (what actually happened: compiler, tests, tool, user)
//   INFERRED QUALITY  (what we conclude from it — always labelled as inference)
//
// An experience never becomes training data merely because a model emitted text.
// Silence is not approval. A remote model's answer is not ground truth.

use serde::{Deserialize, Serialize};

/// What kind of cognitive episode this was. Experiences are NOT collapsed into
/// one generic blob, because different kinds become different training material.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExperienceKind {
    Conversation,
    ToolUse,
    CodeGeneration,
    CodeExecution,
    CodeRepair,
    Planning,
    Reasoning,
    Retrieval,
    WebResearch,
    Failure,
    Recovery,
    UserCorrection,
}

impl ExperienceKind {
    pub fn as_str(self) -> &'static str {
        match self {
            ExperienceKind::Conversation => "conversation",
            ExperienceKind::ToolUse => "tool_use",
            ExperienceKind::CodeGeneration => "code_generation",
            ExperienceKind::CodeExecution => "code_execution",
            ExperienceKind::CodeRepair => "code_repair",
            ExperienceKind::Planning => "planning",
            ExperienceKind::Reasoning => "reasoning",
            ExperienceKind::Retrieval => "retrieval",
            ExperienceKind::WebResearch => "web_research",
            ExperienceKind::Failure => "failure",
            ExperienceKind::Recovery => "recovery",
            ExperienceKind::UserCorrection => "user_correction",
        }
    }
}

/// Provenance. Tracked so the trainer can report proportions and refuse to train
/// on nothing but ATLAS's own output (model collapse).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SourceCategory {
    HumanAuthored,
    VerifiedExternalCorpus,
    UserProvided,
    VerifiedToolResult,
    ModelGenerated,
    Synthetic,
    CorrectedGenerated,
}

impl SourceCategory {
    pub fn as_str(self) -> &'static str {
        match self {
            SourceCategory::HumanAuthored => "human_authored",
            SourceCategory::VerifiedExternalCorpus => "verified_external_corpus",
            SourceCategory::UserProvided => "user_provided",
            SourceCategory::VerifiedToolResult => "verified_tool_result",
            SourceCategory::ModelGenerated => "model_generated",
            SourceCategory::Synthetic => "synthetic",
            SourceCategory::CorrectedGenerated => "corrected_generated",
        }
    }

    /// Is this source independent of ATLAS's own generation? Used to detect
    /// self-training collapse.
    pub fn is_external(self) -> bool {
        !matches!(
            self,
            SourceCategory::ModelGenerated | SourceCategory::Synthetic
        )
    }
}

/// Explicit user feedback. Absence of feedback is NOT approval.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum UserFeedback {
    #[default]
    None,
    Positive,
    Negative,
    Correction,
    PreferredAnswer,
}

/// Eligibility states of an experience.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Eligibility {
    /// Not yet judged — the default for anything unverified.
    Unreviewed,
    /// May enter training.
    Eligible,
    /// Must not enter training.
    Rejected,
    /// Held aside: possibly useful, but unsafe or contaminated.
    Quarantined,
    /// Already consumed by a training run.
    UsedForTraining,
}

/// How an experience may be used as training material.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UseAsTraining {
    /// A verified-correct target. Safe to learn as an answer.
    PositiveTarget,
    /// ONLY usable as a correction pair: (problem, bad attempt, evidence, fix).
    /// The bad attempt must never be trained as the answer.
    CorrectionPair,
    /// Not usable.
    None,
}

/// Result of attempting to verify an episode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum VerificationResult {
    #[default]
    Unverified,
    CompilerPassed,
    CompilerFailed,
    TestsPassed,
    TestsFailed,
    ToolSucceeded,
    ToolFailed,
    UserApproved,
    UserCorrected,
}

impl VerificationResult {
    pub fn as_str(self) -> &'static str {
        match self {
            VerificationResult::Unverified => "unverified",
            VerificationResult::CompilerPassed => "compiler_passed",
            VerificationResult::CompilerFailed => "compiler_failed",
            VerificationResult::TestsPassed => "tests_passed",
            VerificationResult::TestsFailed => "tests_failed",
            VerificationResult::ToolSucceeded => "tool_succeeded",
            VerificationResult::ToolFailed => "tool_failed",
            VerificationResult::UserApproved => "user_approved",
            VerificationResult::UserCorrected => "user_corrected",
        }
    }

    /// Verification that constitutes real evidence of correctness.
    pub fn is_positive_evidence(self) -> bool {
        matches!(
            self,
            VerificationResult::TestsPassed
                | VerificationResult::UserApproved
                | VerificationResult::ToolSucceeded
        )
    }

    pub fn is_negative_evidence(self) -> bool {
        matches!(
            self,
            VerificationResult::CompilerFailed
                | VerificationResult::TestsFailed
                | VerificationResult::ToolFailed
                | VerificationResult::UserCorrected
        )
    }
}

/// What was OBSERVED to happen. Every field is `Option` because "we did not
/// observe this" is different from "this was false".
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct ObservedOutcome {
    pub tool_succeeded: Option<bool>,
    pub compiler_passed: Option<bool>,
    pub tests_passed: Option<bool>,
    pub task_completed: Option<bool>,
    pub user_feedback: UserFeedback,
}

/// Quality INFERRED from observations. Always labelled as inference, and it
/// always records what it was inferred FROM.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QualityAssessment {
    /// Inferred score in [0, 1].
    pub score: f32,
    /// The observed signals this was derived from. Never empty.
    pub basis: Vec<String>,
    /// Always `true` — documents that this number is inferred, not measured.
    pub inferred: bool,
}

impl Default for QualityAssessment {
    fn default() -> Self {
        Self { score: 0.0, basis: vec!["unevaluated".to_string()], inferred: true }
    }
}

/// Deterministic 64-bit FNV-1a, used for content hashes and ids.
pub fn fnv1a_bytes(s: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in s.as_bytes() {
        h ^= *b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// Replace anything that looks like a credential. Returns true if anything was
/// replaced, so the caller can QUARANTINE the record rather than train on it.
pub fn redact(s: &str) -> (String, bool) {
    let mut hit = false;
    let mut out = String::with_capacity(s.len());
    for token in s.split_inclusive(|c: char| c.is_whitespace()) {
        let lower = token.to_ascii_lowercase();
        let looks_secret = lower.contains("authorization:")
            || lower.contains("bearer ")
            || lower.contains("api_key")
            || lower.contains("apikey")
            || lower.contains("sk-")
            || lower.contains("xpl_");
        if looks_secret {
            hit = true;
            out.push_str("[REDACTED]");
            // preserve trailing whitespace so formatting survives
            for c in token.chars() {
                if c.is_whitespace() {
                    out.push(c);
                }
            }
        } else {
            out.push_str(token);
        }
    }
    (out, hit)
}

/// A durable, auditable record of one cognitive episode.
///
/// Contains no secrets: every string field is passed through `redact` on
/// construction, and a record that HAD to be redacted is quarantined rather than
/// trained on.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExperienceRecord {
    /// Deterministic content-based id.
    pub experience_id: String,
    pub timestamp: u64,
    pub session_id: String,
    pub kind: ExperienceKind,
    pub user_input: String,
    pub context: String,
    /// Memory ids supplied to the model (bounded; never the full text dump).
    pub relevant_memory: Vec<String>,
    /// Which backend answered ("memory", "model+memory", "model", ...).
    pub selected_model: String,
    /// The answer-source decision taken by the relevance policy.
    pub decision: String,
    pub tools_called: Vec<String>,
    pub tool_arguments: Vec<String>,
    pub tool_results: Vec<String>,
    pub response: String,
    pub observed: ObservedOutcome,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub failure_reason: Option<String>,
    pub verification: VerificationResult,
    /// INFERRED quality — kept visibly separate from the observed outcome.
    pub quality: QualityAssessment,
    pub eligibility: Eligibility,
    /// How this record may be used as training material.
    pub use_as: UseAsTraining,
    pub source: SourceCategory,
    /// Why the eligibility decision was made.
    pub eligibility_reason: String,
    /// True if credentials were found and stripped. Forces quarantine.
    pub contained_secrets: bool,
    /// PHASE C0 — this record's memory row is quarantined, or its quarantine state could
    /// not be determined. Either way it must not become training material.
    ///
    /// Defaults to `Clear`, so records built before this field existed are unaffected.
    #[serde(default)]
    pub quarantine: crate::memory::quarantine::QuarantineState,
    /// PHASE C0 — how this record was acquired, and whether anything verified it.
    ///
    /// `None` means "not recorded", not "trusted". An absent provenance does not grant
    /// eligibility and does not revoke it; the pre-existing verification rules continue to
    /// govern. Only a RECORDED, insufficient trust level rejects a record.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provenance: Option<crate::memory::provenance::Provenance>,
    pub dataset_version: String,
}

impl ExperienceRecord {
    /// Build a record, redacting secrets on the way in.
    ///
    /// `session_id` groups a conversation; `dataset_version` ties the record to
    /// the dataset it may later join.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        timestamp: u64,
        session_id: impl Into<String>,
        kind: ExperienceKind,
        user_input: impl Into<String>,
        response: impl Into<String>,
        source: SourceCategory,
        dataset_version: impl Into<String>,
    ) -> Self {
        let (mut secrets, mut hit) = (false, false);
        let scrub = |s: String| {
            let (r, h) = redact(&s);
            (r, h)
        };
        let (user_input, h1) = scrub(user_input.into());
        let (response, h2) = scrub(response.into());
        secrets |= h1 || h2;
        hit |= h1 || h2;

        let session_id = session_id.into();
        let dataset_version = dataset_version.into();
        // Content-addressed id: the same episode always yields the same id, so
        // duplicates cannot cross splits.
        let id_src = format!(
            "{}|{}|{}|{}|{}",
            timestamp,
            kind.as_str(),
            user_input,
            response,
            session_id
        );
        let experience_id = format!("exp_{:016x}", fnv1a_bytes(&id_src));

        Self {
            experience_id,
            timestamp,
            session_id,
            kind,
            user_input,
            context: String::new(),
            relevant_memory: Vec::new(),
            selected_model: String::new(),
            decision: String::new(),
            tools_called: Vec::new(),
            tool_arguments: Vec::new(),
            tool_results: Vec::new(),
            response,
            observed: ObservedOutcome::default(),
            failure_reason: None,
            verification: VerificationResult::Unverified,
            quality: QualityAssessment::default(),
            eligibility: Eligibility::Unreviewed,
            use_as: UseAsTraining::None,
            source,
            eligibility_reason: "unevaluated".to_string(),
            contained_secrets: secrets || hit,
            quarantine: crate::memory::quarantine::QuarantineState::Clear,
            provenance: None,
            dataset_version,
        }
    }

    /// Builder helpers (kept terse so callers read cleanly).
    pub fn with_decision(mut self, d: impl Into<String>) -> Self {
        self.decision = d.into();
        self
    }

    /// PHASE C0 — attach the quarantine state of the memory row this record came from.
    pub fn with_quarantine(mut self, q: crate::memory::quarantine::QuarantineState) -> Self {
        self.quarantine = q;
        self
    }

    /// PHASE C0 — attach how this record was acquired and whether anything verified it.
    ///
    /// A record can only be gated on trust if its provenance was recorded. Recording it is
    /// therefore the caller's responsibility, and the absence of it is visible as `None`
    /// rather than being indistinguishable from "trusted".
    pub fn with_provenance(mut self, p: crate::memory::provenance::Provenance) -> Self {
        self.provenance = Some(p);
        self
    }
    pub fn with_model(mut self, m: impl Into<String>) -> Self {
        self.selected_model = m.into();
        self
    }
    pub fn with_memory(mut self, ids: Vec<String>) -> Self {
        self.relevant_memory = ids;
        self
    }
    pub fn with_observed(mut self, o: ObservedOutcome) -> Self {
        self.observed = o;
        self
    }
    pub fn with_verification(mut self, v: VerificationResult) -> Self {
        self.verification = v;
        self
    }
    pub fn with_tools(mut self, called: Vec<String>, args: Vec<String>, results: Vec<String>) -> Self {
        self.tools_called = called;
        // tool arguments and results are also redacted
        self.tool_arguments = args.into_iter().map(|a| redact(&a).0).collect();
        self.tool_results = results.into_iter().map(|a| redact(&a).0).collect();
        self
    }
    pub fn with_failure(mut self, r: impl Into<String>) -> Self {
        self.failure_reason = Some(r.into());
        self
    }

    /// Turn OBSERVATIONS into an inferred quality and an eligibility state.
    ///
    /// Rules, in order:
    ///   1. credentials were redacted          -> Quarantined (never trained on)
    ///   2. empty response                     -> Rejected
    ///   3. negative evidence, code/tool kind  -> Eligible, but ONLY as a CorrectionPair
    ///   4. explicit user correction           -> Eligible as a CorrectionPair
    ///   5. positive verification evidence     -> Eligible as a PositiveTarget
    ///   6. otherwise                          -> Unreviewed (NOT eligible)
    ///
    /// Rule 6 is the important one: an unverified answer — including one produced
    /// by a remote frontier model — is **not ground truth** and does not become
    /// training data. Silence is not approval.
    pub fn evaluate(&mut self) {
        // ── PHASE C0 GATE 1 — QUARANTINE ─────────────────────────────────────
        //
        // Checked FIRST, before any quality scoring. A quarantined row must not be able to
        // earn eligibility through a high score: the score is derived from the same
        // untrusted content the quarantine exists to exclude.
        //
        // `is_eligible()` is true only for a POSITIVELY CLEAR row, so `Unknown` — an
        // unreadable column, an unreachable shard — also lands here. Uncertainty must not
        // become trust.
        if !self.quarantine.is_eligible() {
            self.eligibility = Eligibility::Quarantined;
            self.use_as = UseAsTraining::None;
            self.eligibility_reason = format!(
                "quarantine state `{}` — provenance for this memory is not established, so \
                 it cannot participate in learning",
                self.quarantine.label()
            );
            return;
        }

        // ── PHASE C0 GATE 2 — ACQUISITION TRUST ──────────────────────────────
        //
        // Fires only when provenance was RECORDED. An absent provenance is not evidence of
        // trust and not evidence of distrust; the verification rules below still govern.
        // Only a recorded, insufficient trust level rejects a record.
        //
        // This is where "unverified external assertions cannot enter training" is actually
        // enforced rather than merely asserted in a doc comment.
        if let Some(p) = &self.provenance {
            let trust = p.trust();
            if !trust.may_train_on() {
                self.eligibility = Eligibility::Rejected;
                self.use_as = UseAsTraining::None;
                self.eligibility_reason = format!(
                    "acquisition trust is `{}`, below the training floor `{}`: {} via {}. \
                     Merely asserted data is not ground truth.",
                    trust.as_str(),
                    crate::memory::provenance::TrustLevel::TRAINING_TRUST_FLOOR.as_str(),
                    p.acquisition.principal.label(),
                    p.acquisition.mechanism.as_str(),
                );
                return;
            }
        }

        let mut basis: Vec<String> = Vec::new();
        let mut score = 0.0f32;

        match self.verification {
            VerificationResult::TestsPassed => {
                basis.push("verification=tests_passed".into());
                score += 0.70;
            }
            VerificationResult::CompilerPassed => {
                basis.push("verification=compiler_passed".into());
                score += 0.25;
            }
            VerificationResult::UserApproved => {
                basis.push("verification=user_approved".into());
                score += 0.55;
            }
            VerificationResult::ToolSucceeded => {
                basis.push("verification=tool_succeeded".into());
                score += 0.40;
            }
            VerificationResult::CompilerFailed => {
                basis.push("verification=compiler_failed".into());
                score -= 0.30;
            }
            VerificationResult::TestsFailed => {
                basis.push("verification=tests_failed".into());
                score -= 0.30;
            }
            VerificationResult::ToolFailed => {
                basis.push("verification=tool_failed".into());
                score -= 0.30;
            }
            VerificationResult::UserCorrected => {
                basis.push("verification=user_corrected".into());
                score -= 0.25;
            }
            VerificationResult::Unverified => basis.push("verification=unverified".into()),
        }
        if let Some(t) = self.observed.task_completed {
            basis.push(format!("task_completed={t}"));
            if t {
                score += 0.10;
            }
        }
        match self.observed.user_feedback {
            UserFeedback::Positive => {
                basis.push("user=positive".into());
                score += 0.15;
            }
            UserFeedback::PreferredAnswer => {
                basis.push("user=preferred_answer".into());
                score += 0.20;
            }
            UserFeedback::Negative => {
                basis.push("user=negative".into());
                score -= 0.20;
            }
            UserFeedback::Correction => {
                basis.push("user=correction".into());
                score -= 0.25;
            }
            UserFeedback::None => basis.push("user=silence (NOT approval)".into()),
        }
        if !self.source.is_external() {
            basis.push(format!("source={} is not authoritative", self.source.as_str()));
            score -= 0.10;
        }

        self.quality = QualityAssessment {
            score: score.clamp(0.0, 1.0),
            basis,
            inferred: true,
        };

        if self.contained_secrets {
            self.eligibility = Eligibility::Quarantined;
            self.use_as = UseAsTraining::None;
            self.eligibility_reason = "credentials detected and redacted".into();
            return;
        }
        if self.response.trim().is_empty() {
            self.eligibility = Eligibility::Rejected;
            self.use_as = UseAsTraining::None;
            self.eligibility_reason = "empty response".into();
            return;
        }

        let repairable = matches!(
            self.kind,
            ExperienceKind::CodeGeneration
                | ExperienceKind::CodeExecution
                | ExperienceKind::CodeRepair
                | ExperienceKind::ToolUse
        );
        self.use_as = if self.verification.is_negative_evidence() && repairable {
            UseAsTraining::CorrectionPair
        } else if self.observed.user_feedback == UserFeedback::Correction {
            UseAsTraining::CorrectionPair
        } else if self.verification.is_positive_evidence() {
            UseAsTraining::PositiveTarget
        } else {
            UseAsTraining::None
        };

        match self.use_as {
            UseAsTraining::None => {
                self.eligibility = Eligibility::Unreviewed;
                self.eligibility_reason =
                    "no verification evidence; not ground truth".to_string();
            }
            UseAsTraining::PositiveTarget => {
                self.eligibility = Eligibility::Eligible;
                self.eligibility_reason =
                    format!("positive evidence ({})", self.verification.as_str());
            }
            UseAsTraining::CorrectionPair => {
                self.eligibility = Eligibility::Eligible;
                self.eligibility_reason = "negative evidence: usable ONLY as a correction pair"
                    .to_string();
            }
        }
    }

    /// Mark as consumed by a training run.
    pub fn mark_used(&mut self) {
        if self.eligibility == Eligibility::Eligible {
            self.eligibility = Eligibility::UsedForTraining;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rec(
        kind: ExperienceKind,
        input: &str,
        response: &str,
        src: SourceCategory,
    ) -> ExperienceRecord {
        ExperienceRecord::new(1, "s1", kind, input, response, src, "ds-v1")
    }

    /// THE CENTRAL RULE: an unverified answer is NOT training data.
    #[test]
    fn unverified_answer_is_not_eligible() {
        let mut e = rec(
            ExperienceKind::Conversation,
            "who won the match?",
            "I believe it was the home side.",
            SourceCategory::ModelGenerated,
        );
        e.evaluate();
        assert_eq!(e.eligibility, Eligibility::Unreviewed);
        assert_eq!(e.use_as, UseAsTraining::None);
        assert!(e.eligibility_reason.contains("not ground truth"));
    }

    /// A model's own answer is candidate material, never authoritative.
    ///
    /// Named for the property rather than for a provider: with the remote backend
    /// removed, the rule that matters is that NO model's output is self-certifying,
    /// including ATLAS's own.
    #[test]
    fn model_output_is_not_automatically_ground_truth() {
        let mut e = rec(
            ExperienceKind::Conversation,
            "explain quicksort",
            "Quicksort partitions around a pivot...",
            SourceCategory::ModelGenerated,
        )
        .with_model("rust-transformer-v1")
        .with_decision("ask_model")
        .with_verification(VerificationResult::Unverified);
        e.evaluate();
        assert_ne!(e.eligibility, Eligibility::Eligible);
        assert!(
            e.quality.basis.iter().any(|b| b.contains("not authoritative")),
            "basis must state the source is not authoritative: {:?}",
            e.quality.basis
        );
    }

    /// Verified code that passes its tests is a positive target.
    #[test]
    fn tests_passed_code_is_eligible_as_a_positive_target() {
        let mut e = rec(
            ExperienceKind::CodeGeneration,
            "write a reverse function",
            "pub fn reverse(s: &str) -> String { s.chars().rev().collect() }",
            SourceCategory::ModelGenerated,
        )
        .with_verification(VerificationResult::TestsPassed)
        .with_observed(ObservedOutcome {
            tests_passed: Some(true),
            compiler_passed: Some(true),
            task_completed: Some(true),
            ..Default::default()
        });
        e.evaluate();
        assert_eq!(e.eligibility, Eligibility::Eligible);
        assert_eq!(e.use_as, UseAsTraining::PositiveTarget);
        // 0.70 (tests) + 0.10 (task completed) - 0.10 (model-generated source).
        assert!(e.quality.score > 0.6, "score was {}", e.quality.score);
    }

    /// Failed code is useful, but ONLY as a correction pair — never as an answer.
    #[test]
    fn failed_code_is_eligible_only_as_a_correction_pair() {
        let mut e = rec(
            ExperienceKind::CodeGeneration,
            "write a reverse function",
            "pub fn reverse(s: &str) -> String { s }",
            SourceCategory::ModelGenerated,
        )
        .with_verification(VerificationResult::TestsFailed)
        .with_observed(ObservedOutcome {
            tests_passed: Some(false),
            ..Default::default()
        });
        e.evaluate();
        assert_eq!(e.eligibility, Eligibility::Eligible);
        assert_eq!(
            e.use_as,
            UseAsTraining::CorrectionPair,
            "a failed attempt must never be a positive target"
        );
    }

    /// Credentials force quarantine, whatever else is true.
    #[test]
    fn credentials_are_redacted_and_quarantined() {
        let mut e = rec(
            ExperienceKind::Conversation,
            "here is my key",
            "Use Authorization: Bearer sk-abc123 to call the API",
            SourceCategory::UserProvided,
        );
        assert!(e.contained_secrets, "the secret must be detected");
        assert!(!e.response.contains("sk-abc123"), "the secret must be removed");
        assert!(e.response.contains("[REDACTED]"));
        e.evaluate();
        assert_eq!(e.eligibility, Eligibility::Quarantined);
        assert_eq!(e.use_as, UseAsTraining::None);
    }

    #[test]
    fn empty_response_is_rejected() {
        let mut e = rec(
            ExperienceKind::Conversation,
            "hello",
            "   ",
            SourceCategory::UserProvided,
        );
        e.evaluate();
        assert_eq!(e.eligibility, Eligibility::Rejected);
    }

    /// SILENCE IS NOT APPROVAL.
    #[test]
    fn absent_feedback_does_not_raise_quality() {
        let mut e = rec(
            ExperienceKind::Conversation,
            "q",
            "a substantive answer here",
            SourceCategory::UserProvided,
        );
        e.evaluate();
        assert!(
            e.quality.basis.iter().any(|b| b.contains("NOT approval")),
            "silence must be recorded as non-approval: {:?}",
            e.quality.basis
        );
        assert_eq!(e.eligibility, Eligibility::Unreviewed);
    }

    // ── PHASE C0: the enforcement gates ──────────────────────────────────────

    use crate::memory::provenance::{
        Acquisition, Mechanism, Principal, Provenance, Verification, VerificationStatus,
    };
    use crate::memory::quarantine::QuarantineState;

    fn acq(mechanism: Mechanism) -> Acquisition {
        Acquisition::internal("test", mechanism, 1_000)
    }

    fn with_trust(mechanism: Mechanism, status: VerificationStatus) -> Provenance {
        Provenance {
            acquisition: acq(mechanism),
            verification: Verification {
                status,
                verifier: None,
                verified_at: None,
                evidence: String::new(),
            },
            learning_signal: Default::default(),
        }
    }

    /// A record that WOULD be eligible on verification evidence alone.
    fn eligible_by_verification() -> ExperienceRecord {
        rec(
            ExperienceKind::CodeGeneration,
            "write a function",
            "pub fn f() {}",
            SourceCategory::HumanAuthored,
        )
        .with_verification(VerificationResult::TestsPassed)
    }

    #[test]
    fn the_baseline_record_still_becomes_eligible_without_provenance() {
        // The gate must not break records that carry no recorded provenance — that is the
        // honest state of everything written before this field existed.
        let mut e = eligible_by_verification();
        assert!(e.provenance.is_none());
        e.evaluate();
        assert_eq!(e.eligibility, Eligibility::Eligible);
    }

    /// GATE 1: a quarantined row cannot become eligible, whatever its score.
    #[test]
    fn a_quarantined_row_cannot_become_eligible() {
        let mut e = eligible_by_verification().with_quarantine(QuarantineState::Quarantined {
            reason: crate::memory::quarantine::REASON_PENDING_PROVENANCE.into(),
            at: 5,
            batch: "incident-2026-10".into(),
        });
        e.evaluate();
        assert_eq!(e.eligibility, Eligibility::Quarantined);
        assert_eq!(e.use_as, UseAsTraining::None, "never a positive target");
        assert!(e.eligibility_reason.contains("quarantined"));
        assert!(e.eligibility_reason.contains("not established"));
    }

    /// GATE 1, fail-safe half: an UNKNOWN quarantine state is not trust.
    #[test]
    fn an_unknown_quarantine_state_is_not_treated_as_clear() {
        let mut e = eligible_by_verification()
            .with_quarantine(QuarantineState::unknown("the shard was unreachable"));
        e.evaluate();
        assert_eq!(
            e.eligibility,
            Eligibility::Quarantined,
            "uncertainty must never become eligibility"
        );
    }

    /// GATE 2: unverified external assertion cannot enter training.
    #[test]
    fn an_unverified_external_assertion_cannot_enter_training() {
        let mut e = eligible_by_verification().with_provenance(with_trust(
            Mechanism::ExternalIngest,
            VerificationStatus::Unverified,
        ));
        e.evaluate();
        assert_eq!(e.eligibility, Eligibility::Rejected);
        assert_eq!(e.use_as, UseAsTraining::None);
        assert!(
            e.eligibility_reason.contains("below the training floor"),
            "the reason must state why: {}",
            e.eligibility_reason
        );
    }

    /// GATE 2: even a human vouch on external text does not make it a measurement.
    #[test]
    fn a_vouched_external_assertion_still_cannot_enter_training() {
        let mut e = eligible_by_verification().with_provenance(with_trust(
            Mechanism::ExternalIngest,
            VerificationStatus::HumanApproved,
        ));
        e.evaluate();
        assert_eq!(e.eligibility, Eligibility::Rejected);
    }

    /// GATE 2, the other direction: ATLAS's own observation IS training material.
    #[test]
    fn atlas_own_observation_remains_eligible() {
        for m in [Mechanism::OwnObservation, Mechanism::OwnConsequence] {
            let mut e = eligible_by_verification().with_provenance(with_trust(
                m,
                VerificationStatus::Unverified,
            ));
            e.evaluate();
            assert_eq!(
                e.eligibility,
                Eligibility::Eligible,
                "{m:?} is ATLAS's own measurement and must remain trainable"
            );
        }
    }

    #[test]
    fn an_unauthenticated_write_cannot_enter_training() {
        let mut e = eligible_by_verification().with_provenance(with_trust(
            Mechanism::AnonymousHttp,
            VerificationStatus::Unverified,
        ));
        e.evaluate();
        assert_eq!(e.eligibility, Eligibility::Rejected);
    }

    /// The trust gate is decided by acquisition and verification ONLY.
    ///
    /// A forged reward must not be able to buy its way into training, which is the
    /// incident's central lever.
    #[test]
    fn a_forged_reward_cannot_buy_eligibility_through_the_gate() {
        let mut e = eligible_by_verification().with_provenance(Provenance {
            acquisition: Acquisition::http(
                "/human-brain/teach",
                Principal::Anonymous,
                "human_brain",
                "req-1",
                1_000,
            ),
            verification: Verification {
                status: VerificationStatus::Unverified,
                verifier: None,
                verified_at: None,
                evidence: String::new(),
            },
            learning_signal: crate::memory::provenance::LearningSignal {
                observed_reward: Some(1.2),
                frequency: 1_000_000,
                outcome: "forged".into(),
            },
        });
        e.evaluate();
        assert_eq!(
            e.eligibility,
            Eligibility::Rejected,
            "a reward is an outcome signal, never a trust signal"
        );
    }
}
