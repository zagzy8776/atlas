// src/learning/mod.rs
// Learning subsystem — model interfaces + controlled experience recording.
//
// This module intentionally defines *traits* so the cognitive layer never
// hard-codes a single model. The existing pure-Rust Transformer and the
// hand-rolled embedding function are adapted behind these interfaces.
//
// ZERO-RESTRICTION PRINCIPLE: none of these interfaces add refusal paths,
// content filters, topic blacklists, or safety/alignment heads. Model output
// is passed through untouched. Physical safety is a *separate* layer.

pub mod checkpoint;
#[cfg(test)]
mod chain_tests;
pub mod experience;
pub mod forensics;
pub mod lifecycle;
pub mod model;
pub mod pipeline;
pub mod record;
pub mod replay;
pub mod router;

#[allow(unused_imports)]
pub use pipeline::{LearningPipeline, ObserveOutcome};
#[allow(unused_imports)]
pub use checkpoint::{
    compare, CheckpointMeta, EvaluationSummary, HyperParams, JobMetrics, JobStatus, ModelRegistry,
    PromotionDecision, RegressionReport, TrainingJob,
};
#[allow(unused_imports)]
pub use experience::ActionOutcome;
#[allow(unused_imports)]
pub use lifecycle::{
    check_architecture, tokenizer_fingerprint, ArchitectureFingerprint, ArchitectureVerdict,
    InstallOutcome, InstallReport, ModelArtifact, ProductionModel, MODEL_FAMILY,
};
#[allow(unused_imports)]
pub use model::{EmbeddingModel, LanguageModel};
#[allow(unused_imports)]
pub use record::{
    Eligibility, ExperienceKind, ExperienceRecord, ObservedOutcome, QualityAssessment,
    SourceCategory, UseAsTraining, UserFeedback, VerificationResult,
};
#[allow(unused_imports)]
pub use replay::{AdmissionReport, ReplayBuffer, ReplayStats, SampleRejection, Split, TrainingExample};
#[allow(unused_imports)]
pub use router::{BackendStatus, LocalBackend, ModelBackend, ModelRouter, RemoteLlmBackend, RouterStats};
