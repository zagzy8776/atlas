// src/learning/replay.rs
// Persistent replay buffer: experiences → training examples.
//
// Three guarantees this module exists to provide:
//
//  1. SPLIT INTEGRITY. An example's split (train/validation/test) is derived
//     from a hash of its content, so the same example can never appear in two
//     splits and a re-import cannot move it. Evaluation data cannot leak.
//
//  2. DEDUPLICATION. Content-hashed, so duplicate experiences collapse.
//
//  3. ANTI-COLLAPSE. Source proportions are tracked and reported, and the buffer
//     can refuse a batch that would train the model only on its own output.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use super::record::{
    fnv1a_bytes, Eligibility, ExperienceRecord, SourceCategory, UseAsTraining, VerificationResult,
};

/// Which split an example belongs to. Derived from content, never hand-assigned.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Split {
    Train,
    Validation,
    Test,
}

/// An explicit training example, converted from an experience.
///
/// `role` is load-bearing: a `CorrectionPair` is presented as
/// (problem, bad attempt, evidence) → fix, and MUST NOT be trained with the bad
/// attempt as the answer.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrainingExample {
    pub input: String,
    pub target: String,
    pub source_experience_id: String,
    pub source_category: SourceCategory,
    pub quality: f32,
    pub verification: VerificationResult,
    pub role: UseAsTraining,
    pub dataset_version: String,
    pub created_at: u64,
}

impl TrainingExample {
    pub fn role_as_str(&self) -> &'static str {
        match self.role {
            UseAsTraining::PositiveTarget => "positive",
            UseAsTraining::CorrectionPair => "correction",
            UseAsTraining::None => "none",
        }
    }
}

/// A stored example plus its bookkeeping.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StoredExample {
    pub example: TrainingExample,
    /// Content hash — the dedup key and the split selector.
    pub content_hash: String,
    pub split: Split,
    /// How many training runs have consumed it. Sampling avoids repeats.
    pub used_count: u32,
}

/// Aggregate view for reporting. Nothing here is estimated.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct ReplayStats {
    pub total: usize,
    pub train: usize,
    pub validation: usize,
    pub test: usize,
    pub unused: usize,
    pub positive_targets: usize,
    pub correction_pairs: usize,
    /// Count per source category — the anti-collapse report.
    pub by_source: BTreeMap<String, usize>,
    /// Fraction of examples that are NOT ATLAS's own generation.
    pub external_fraction: f32,
}

/// Why a sampling request was refused.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum SampleRejection {
    /// Fewer eligible examples than requested.
    NotEnoughExamples { have: usize, want: usize },
    /// The batch would be too dominated by ATLAS's own output (model collapse).
    TooLittleExternalData { external_fraction: f32, required: f32 },
}

impl SampleRejection {
    /// A stable machine-readable code, for a client that wants to branch rather than parse.
    pub fn code(&self) -> &'static str {
        match self {
            SampleRejection::NotEnoughExamples { .. } => "not_enough_examples",
            SampleRejection::TooLittleExternalData { .. } => "too_little_external_data",
        }
    }

    /// Why the request was refused, in full.
    ///
    /// This is a DIAGNOSTIC, not an error string to be swallowed. The distinction matters:
    /// `TooLittleExternalData` is not a malfunction, it is the anti-collapse guard doing its
    /// job. Training on a corpus dominated by ATLAS's own output is how a model degrades by
    /// reinforcing its own mistakes, so a refusal here is the system declining to damage
    /// itself — and the numbers are what let an operator tell "the guard fired" apart from
    /// "the data is broken".
    pub fn reason(&self) -> String {
        match self {
            SampleRejection::NotEnoughExamples { have, want } => format!(
                "only {have} eligible TRAIN example(s) are available but {want} were requested. \
                 This is a data-VOLUME shortfall, not a safety refusal: collect more eligible \
                 experiences, or request a smaller batch."
            ),
            SampleRejection::TooLittleExternalData {
                external_fraction,
                required,
            } => format!(
                "the dataset is {:.1}% external but at least {:.1}% is required. This is the \
                 ANTI-COLLAPSE GUARD, not a data error: training on a corpus this dominated by \
                 ATLAS's own generated output makes the model reinforce its own mistakes. Add \
                 experience originating outside ATLAS before training.",
                external_fraction * 100.0,
                required * 100.0
            ),
        }
    }
}

/// Whether the TRAIN split may currently be turned into a dataset, and the numbers behind it.
///
/// WHY THIS EXISTS
/// ---------------
/// `MIN_EXTERNAL_FRACTION` was enforced only inside `sample_train`, which had no production
/// caller, while `/learning/train` read the TRAIN split directly. The rule therefore existed
/// and never ran. **A guard no path executes is not a guard, it is a comment.** This type
/// makes the decision inspectable before it is acted on, so `/learning/status` reports the
/// same refusal the training path will produce — rather than an operator discovering it only
/// by attempting a run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AdmissionReport {
    pub total: usize,
    pub train: usize,
    pub external_fraction: f32,
    pub required_external_fraction: f32,
    /// True when the TRAIN split can be used for training right now.
    pub admissible: bool,
    /// `None` exactly when `admissible` is true.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rejection: Option<SampleRejection>,
    /// Why — always populated, so the decision is never a bare boolean.
    pub reason: String,
    /// Per-source counts, so an operator can see WHICH sources the fraction is made of.
    pub by_source: BTreeMap<String, usize>,
}

/// The persistent replay buffer.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReplayBuffer {
    pub dataset_version: String,
    pub examples: Vec<StoredExample>,
}

/// Fraction of the dataset that must come from sources independent of ATLAS's own
/// generation. Below this the buffer refuses to hand out a batch.
pub const MIN_EXTERNAL_FRACTION: f32 = 0.10;

impl ReplayBuffer {
    pub fn new(dataset_version: impl Into<String>) -> Self {
        Self {
            dataset_version: dataset_version.into(),
            examples: Vec::new(),
        }
    }

    /// Deterministic split from content. 80 / 10 / 10 by hash bucket.
    ///
    /// Deriving the split from the content hash makes leakage structurally
    /// impossible: re-importing the same example lands it in the same split.
    pub fn split_for(content_hash: &str) -> Split {
        let bucket = fnv1a_bytes(content_hash) % 100;
        if bucket < 80 {
            Split::Train
        } else if bucket < 90 {
            Split::Validation
        } else {
            Split::Test
        }
    }

    /// Content hash of an example — the dedup key AND the split selector.
    pub fn content_hash(ex: &TrainingExample) -> String {
        format!(
            "{:016x}",
            fnv1a_bytes(&format!("{}|{}|{}", ex.input, ex.target, ex.role_as_str()))
        )
    }

    /// Convert an experience into an example, if it is eligible.
    ///
    /// Returns `None` for anything that is not `Eligible`. This is the ONLY path
    /// from experience to training data, so ineligible records cannot sneak in.
    pub fn convert(rec: &ExperienceRecord, now: u64) -> Option<TrainingExample> {
        if rec.eligibility != Eligibility::Eligible {
            return None;
        }
        let (input, target) = match rec.use_as {
            UseAsTraining::PositiveTarget => (rec.user_input.clone(), rec.response.clone()),
            UseAsTraining::CorrectionPair => {
                // (problem, bad attempt, evidence) -> corrected target.
                // The bad attempt is EVIDENCE, never the answer.
                let mut input = format!("{}\n[previous attempt]\n{}", rec.user_input, rec.response);
                if let Some(r) = &rec.failure_reason {
                    input.push_str(&format!("\n[failure]\n{r}"));
                }
                let target = rec
                    .failure_reason
                    .clone()
                    .unwrap_or_else(|| format!("correct the above ({})", rec.verification.as_str()));
                (input, target)
            }
            UseAsTraining::None => return None,
        };
        Some(TrainingExample {
            input,
            target,
            source_experience_id: rec.experience_id.clone(),
            source_category: rec.source,
            quality: rec.quality.score,
            verification: rec.verification,
            role: rec.use_as,
            dataset_version: rec.dataset_version.clone(),
            created_at: now,
        })
    }

    /// Append an experience. Returns the stored example, or `None` if the
    /// experience was ineligible or a duplicate.
    pub fn append(&mut self, rec: &ExperienceRecord, now: u64) -> Option<StoredExample> {
        let ex = Self::convert(rec, now)?;
        let content_hash = Self::content_hash(&ex);
        if self.examples.iter().any(|s| s.content_hash == content_hash) {
            return None; // duplicate collapsed
        }
        let split = Self::split_for(&content_hash);
        let stored = StoredExample {
            example: ex,
            content_hash,
            split,
            used_count: 0,
        };
        self.examples.push(stored.clone());
        Some(stored)
    }

    pub fn len(&self) -> usize {
        self.examples.len()
    }

    pub fn is_empty(&self) -> bool {
        self.examples.is_empty()
    }

    pub fn in_split(&self, s: Split) -> Vec<&StoredExample> {
        self.examples.iter().filter(|e| e.split == s).collect()
    }

    /// THE external-fraction rule, in exactly one place.
    ///
    /// Both `sample_train` and `training_dataset` call this, so the rule cannot drift between
    /// the sampling path and the dataset path. Two copies of a guard is how one of them ends
    /// up weaker than the other — which is precisely how this guard came to be enforced on a
    /// path nothing called while the real path went unchecked.
    ///
    /// `total > 0` guards the empty case. An empty buffer reports `external_fraction == 0.0`,
    /// which would otherwise read as a collapse; but an empty buffer is not colluding with
    /// itself, it is simply empty, and `NotEnoughExamples` says so more usefully.
    fn check_external_fraction(&self, stats: &ReplayStats) -> Result<(), SampleRejection> {
        if stats.total > 0 && stats.external_fraction < MIN_EXTERNAL_FRACTION {
            return Err(SampleRejection::TooLittleExternalData {
                external_fraction: stats.external_fraction,
                required: MIN_EXTERNAL_FRACTION,
            });
        }
        Ok(())
    }

    /// The TRAIN split as a training dataset, subject to the anti-collapse rule.
    ///
    /// This is the GUARDED replacement for calling `in_split(Split::Train)` directly at a
    /// dataset-construction site. `/learning/train` used to do exactly that, which meant the
    /// production training path never consulted `MIN_EXTERNAL_FRACTION` at all.
    pub fn training_dataset(&self) -> Result<Vec<&StoredExample>, SampleRejection> {
        let stats = self.stats();
        self.check_external_fraction(&stats)?;
        Ok(self.in_split(Split::Train))
    }

    /// The admission decision, for reporting. Never fails.
    ///
    /// Answers the question the training path actually asks: "can a dataset be built from
    /// the TRAIN split?" That requires BOTH the anti-collapse rule to pass AND the split to
    /// contain something. Reporting `admissible: true` for an empty buffer would be
    /// technically true of the external-fraction rule and useless — or worse, misleading —
    /// to an operator reading `/learning/status`, so the emptiness is folded in here.
    ///
    /// `NotEnoughExamples { want: 1 }` in that case is not a batch size: `want = 1` states
    /// the requirement being tested, which is "at least one example exists".
    pub fn admission(&self) -> AdmissionReport {
        let stats = self.stats();
        let rejection = match self.check_external_fraction(&stats) {
            Err(r) => Some(r),
            Ok(()) if stats.train == 0 => Some(SampleRejection::NotEnoughExamples {
                have: 0,
                want: 1,
            }),
            Ok(()) => None,
        };
        let reason = match &rejection {
            Some(r) => r.reason(),
            None => format!(
                "the TRAIN split is admissible: {} train example(s), {:.1}% of {} example(s) \
                 originate outside ATLAS's own generation, at or above the {:.1}% anti-collapse \
                 floor",
                stats.train,
                stats.external_fraction * 100.0,
                stats.total,
                MIN_EXTERNAL_FRACTION * 100.0
            ),
        };
        AdmissionReport {
            total: stats.total,
            train: stats.train,
            external_fraction: stats.external_fraction,
            required_external_fraction: MIN_EXTERNAL_FRACTION,
            admissible: rejection.is_none(),
            rejection,
            reason,
            by_source: stats.by_source,
        }
    }
}

impl ReplayBuffer {
    /// Statistics, including the anti-collapse source proportions.
    pub fn stats(&self) -> ReplayStats {
        let mut by_source: BTreeMap<String, usize> = BTreeMap::new();
        let (mut external, mut positive, mut correction) = (0usize, 0usize, 0usize);
        for s in &self.examples {
            *by_source
                .entry(s.example.source_category.as_str().to_string())
                .or_insert(0) += 1;
            if s.example.source_category.is_external() {
                external += 1;
            }
            match s.example.role {
                UseAsTraining::PositiveTarget => positive += 1,
                UseAsTraining::CorrectionPair => correction += 1,
                UseAsTraining::None => {}
            }
        }
        let total = self.examples.len();
        ReplayStats {
            total,
            train: self.examples.iter().filter(|e| e.split == Split::Train).count(),
            validation: self
                .examples
                .iter()
                .filter(|e| e.split == Split::Validation)
                .count(),
            test: self.examples.iter().filter(|e| e.split == Split::Test).count(),
            unused: self.examples.iter().filter(|e| e.used_count == 0).count(),
            positive_targets: positive,
            correction_pairs: correction,
            by_source,
            external_fraction: if total == 0 {
                0.0
            } else {
                external as f32 / total as f32
            },
        }
    }

    /// Sample `n` TRAIN examples.
    ///
    /// Deterministic for a given seed (same seed ⇒ same batch) and biased toward
    /// the least-used examples so runs do not keep re-consuming the same data.
    /// Refuses outright when the dataset is too dominated by ATLAS's own output —
    /// that is precisely how a model collapses by training on its own mistakes.
    pub fn sample_train(
        &self,
        n: usize,
        seed: u64,
    ) -> Result<Vec<StoredExample>, SampleRejection> {
        let stats = self.stats();
        self.check_external_fraction(&stats)?;
        let pool = self.in_split(Split::Train);
        if pool.len() < n {
            return Err(SampleRejection::NotEnoughExamples {
                have: pool.len(),
                want: n,
            });
        }
        // Least-used first, tie-broken by hash for determinism, then truncated.
        let mut idx: Vec<usize> = (0..pool.len()).collect();
        idx.sort_by(|&a, &b| {
            pool[a]
                .used_count
                .cmp(&pool[b].used_count)
                .then_with(|| pool[a].content_hash.cmp(&pool[b].content_hash))
        });
        idx.truncate(n);
        // Deterministic shuffle of the chosen slice.
        let mut state = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        for i in (1..idx.len()).rev() {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let j = ((state >> 33) as usize) % (i + 1);
            idx.swap(i, j);
        }
        Ok(idx.into_iter().map(|i| pool[i].clone()).collect())
    }

    /// Mark examples as consumed by a training run.
    pub fn mark_used(&mut self, hashes: &[String]) {
        for s in self.examples.iter_mut() {
            if hashes.iter().any(|h| h == &s.content_hash) {
                s.used_count += 1;
            }
        }
    }

    pub fn save(&self, path: &str) -> std::io::Result<()> {
        let json = serde_json::to_string_pretty(self)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
        std::fs::write(path, json)
    }

    pub fn load(path: &str) -> std::io::Result<Self> {
        let t = std::fs::read_to_string(path)?;
        serde_json::from_str(&t)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::learning::record::{ExperienceKind, ObservedOutcome};

    /// An eligible, verified example with distinct content per `n`.
    fn verified(n: usize) -> ExperienceRecord {
        let mut e = ExperienceRecord::new(
            n as u64,
            "s",
            ExperienceKind::CodeGeneration,
            format!("task {n}"),
            format!("pub fn f{n}() {{}}"),
            SourceCategory::ModelGenerated,
            "ds-v1",
        )
        .with_verification(VerificationResult::TestsPassed);
        e.evaluate();
        e
    }

    fn ineligible(n: usize) -> ExperienceRecord {
        let mut e = ExperienceRecord::new(
            n as u64,
            "s",
            ExperienceKind::Conversation,
            format!("q{n}"),
            format!("unverified answer {n}"),
            SourceCategory::ModelGenerated,
            "ds-v1",
        );
        e.evaluate(); // Unreviewed
        e
    }

    #[test]
    fn ineligible_experiences_cannot_become_training_data() {
        let mut buf = ReplayBuffer::new("ds-v1");
        assert!(buf.append(&ineligible(1), 1).is_none());
        assert!(buf.append(&ineligible(2), 1).is_none());
        assert_eq!(buf.len(), 0, "nothing ineligible may enter the buffer");
    }

    #[test]
    fn duplicates_are_collapsed() {
        let mut buf = ReplayBuffer::new("ds-v1");
        assert!(buf.append(&verified(1), 1).is_some());
        assert!(buf.append(&verified(1), 2).is_none(), "duplicate must collapse");
        assert_eq!(buf.len(), 1);
    }

    /// SPLIT INTEGRITY: the split is a pure function of content, so the same
    /// example cannot move between splits on re-import.
    #[test]
    fn split_is_deterministic_and_content_addressed() {
        let mut buf = ReplayBuffer::new("ds-v1");
        let stored = buf.append(&verified(1), 1).unwrap();
        let expected = ReplayBuffer::split_for(&stored.content_hash);
        assert_eq!(stored.split, expected);

        let mut buf2 = ReplayBuffer::new("ds-v1");
        let again = buf2.append(&verified(1), 999).unwrap();
        assert_eq!(
            again.split, stored.split,
            "split must not depend on time or input order"
        );
    }

    #[test]
    fn splits_are_disjoint_and_sum_to_total() {
        let mut buf = ReplayBuffer::new("ds-v1");
        for n in 0..200 {
            buf.append(&verified(n), n as u64);
        }
        let s = buf.stats();
        assert_eq!(s.train + s.validation + s.test, s.total);
        assert_eq!(s.total, buf.len());
        for e in &buf.examples {
            let count = [Split::Train, Split::Validation, Split::Test]
                .iter()
                .filter(|sp| **sp == e.split)
                .count();
            assert_eq!(count, 1, "each example belongs to exactly one split");
        }
    }

    #[test]
    fn source_proportions_are_reported_for_anti_collapse() {
        let mut buf = ReplayBuffer::new("ds-v1");
        for n in 0..5 {
            buf.append(&verified(n), 1);
        }
        let s = buf.stats();
        assert_eq!(s.by_source.get("model_generated"), Some(&5));
        assert!(
            (s.external_fraction - 0.0).abs() < 1e-6,
            "all-model-generated means zero external data"
        );
    }

    /// FAILURE INJECTION: a dataset made only of ATLAS's own output is refused.
    #[test]
    fn sampling_refuses_a_self_generated_only_dataset() {
        let mut buf = ReplayBuffer::new("ds-v1");
        for n in 0..50 {
            buf.append(&verified(n), 1);
        }
        match buf.sample_train(4, 7) {
            Err(SampleRejection::TooLittleExternalData { .. }) => {}
            other => panic!("expected refusal to prevent model collapse, got {other:?}"),
        }
    }

    #[test]
    fn sampling_is_deterministic() {
        let mut buf = ReplayBuffer::new("ds-v1");
        for n in 0..100 {
            let mut e = verified(n);
            e.source = SourceCategory::HumanAuthored; // keep external fraction high
            e.evaluate();
            buf.append(&e, 1);
        }
        let a = buf.sample_train(5, 42).unwrap();
        let b = buf.sample_train(5, 42).unwrap();
        assert_eq!(
            a.iter().map(|e| e.content_hash.clone()).collect::<Vec<_>>(),
            b.iter().map(|e| e.content_hash.clone()).collect::<Vec<_>>(),
            "same seed must give the same batch"
        );
        // Different seed ⇒ different order.
        let c = buf.sample_train(5, 43).unwrap();
        assert_ne!(
            a.iter().map(|e| e.content_hash.clone()).collect::<Vec<_>>(),
            c.iter().map(|e| e.content_hash.clone()).collect::<Vec<_>>()
        );
    }

    #[test]
    fn marking_used_moves_sampling_away_from_consumed_examples() {
        let mut buf = ReplayBuffer::new("ds-v1");
        for n in 0..100 {
            let mut e = verified(n);
            e.source = SourceCategory::HumanAuthored;
            e.evaluate();
            buf.append(&e, 1);
        }
        let first = buf.sample_train(10, 7).unwrap();
        let hashes: Vec<String> = first.iter().map(|e| e.content_hash.clone()).collect();
        buf.mark_used(&hashes);
        let s = buf.stats();
        assert_eq!(s.unused, buf.len() - 10, "consumed examples must be tracked");

        let second = buf.sample_train(10, 7).unwrap();
        let overlap = second
            .iter()
            .filter(|e| hashes.contains(&e.content_hash))
            .count();
        assert_eq!(overlap, 0, "the next batch must prefer unused examples");
    }

    #[test]
    fn correction_pairs_keep_the_bad_attempt_as_evidence_not_as_the_answer() {
        let mut e = ExperienceRecord::new(
            1,
            "s",
            ExperienceKind::CodeGeneration,
            "reverse a string",
            "pub fn reverse(s: &str) -> String { s }",
            SourceCategory::ModelGenerated,
            "ds-v1",
        )
        .with_verification(VerificationResult::TestsFailed)
        .with_failure("assertion failed: expected olleh");
        e.observed = ObservedOutcome {
            tests_passed: Some(false),
            ..Default::default()
        };
        e.evaluate();
        let ex = ReplayBuffer::convert(&e, 1).unwrap();
        assert_eq!(ex.role, UseAsTraining::CorrectionPair);
        assert!(
            ex.input.contains("previous attempt"),
            "the bad attempt must be EVIDENCE in the input"
        );
        assert_ne!(
            ex.target, e.response,
            "the failed attempt must NEVER be the target"
        );
    }

    #[test]
    fn save_and_load_round_trip() {
        let mut buf = ReplayBuffer::new("ds-v1");
        for n in 0..10 {
            buf.append(&verified(n), 1);
        }
        let p = std::env::temp_dir().join("atlas_replay_test.json");
        let ps = p.to_string_lossy().to_string();
        buf.save(&ps).unwrap();
        let back = ReplayBuffer::load(&ps).unwrap();
        assert_eq!(back.len(), buf.len());
        assert_eq!(back.dataset_version, "ds-v1");
        let _ = std::fs::remove_file(&ps);
    }
}
