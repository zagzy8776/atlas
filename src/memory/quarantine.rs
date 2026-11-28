// src/memory/quarantine.rs
// PHASE B.8 — REVERSIBLE, ADDITIVE QUARANTINE.
//
//     quarantined ≠ malicious
//
// WHY THIS FILE EXISTS
// --------------------
// `human_learning_vectors` holds 1,066,500 rows written by an unidentified ingestion
// mechanism, carrying a caller-supplied reward of 1.2 (see `docs/MEMORY_INCIDENT.md`).
// Those rows must stop participating in retrieval, training and review.
//
// They must NOT be deleted, and their content must not be touched. The investigation
// does not know who produced them; it knows only that their provenance is not
// established. Deleting would destroy evidence, and "malicious" would be a claim the
// evidence does not support.
//
// So the operation is METADATA ONLY: three additive columns, and an exclusion rule.
//
// THE PRINCIPLE ATLAS SHOULD INHERIT
// ----------------------------------
//     quarantined ≠ malicious
//     quarantined == "this memory currently lacks sufficient trustworthy provenance to
//                     participate in learning"
//
// That is why the reason string is `historical_ingestion_anomaly_pending_provenance` and
// not `malicious_data`. If ATLAS ever learns from its own history, it should learn that
// distinction too.
//
// FAIL-SAFE EXCLUSION
// -------------------
// A row is eligible only when its quarantine state was POSITIVELY read as clear. If the
// state cannot be determined — a missing column, an unreadable shard — the row is treated
// as NOT eligible. Uncertainty must never silently become trust.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

/// The reason recorded on every row this batch quarantines.
///
/// Deliberately describes the EVIDENCE, not a verdict about intent.
pub const REASON_PENDING_PROVENANCE: &str = "historical_ingestion_anomaly_pending_provenance";

/// The environment variable that re-enables unquarantine. Unset means disabled.
pub const ALLOW_UNQUARANTINE_ENV: &str = "ATLAS_ALLOW_UNQUARANTINE";

/// The three additive columns. All nullable, all default NULL, no rewrite of existing data.
///
/// `NULL` means "not quarantined", which is the state every existing row already has, so
/// the migration is a pure schema addition with no data movement.
pub const QUARANTINE_COLUMNS: [(&str, &str); 3] = [
    ("quarantine_reason", "TEXT"),
    ("quarantined_at", "BIGINT"),
    ("quarantine_batch", "TEXT"),
];

/// Whether a row's quarantine state could be determined, and what it is.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case", tag = "state")]
pub enum QuarantineState {
    /// Positively read as not quarantined. The only eligible state.
    #[default]
    Clear,
    /// Positively read as quarantined.
    Quarantined {
        reason: String,
        at: u64,
        batch: String,
    },
    /// Could NOT be determined: the column was missing, the read failed, the shard was
    /// unreachable. Treated as NOT eligible — see the module header.
    Unknown { why: String },
}

impl QuarantineState {
    /// THE fail-safe. Only a positively-read `Clear` row may participate in anything.
    pub fn is_eligible(&self) -> bool {
        matches!(self, QuarantineState::Clear)
    }

    pub fn is_quarantined(&self) -> bool {
        matches!(self, QuarantineState::Quarantined { .. })
    }

    pub fn is_unknown(&self) -> bool {
        matches!(self, QuarantineState::Unknown { .. })
    }

    pub fn label(&self) -> &'static str {
        match self {
            QuarantineState::Clear => "clear",
            QuarantineState::Quarantined { .. } => "quarantined",
            QuarantineState::Unknown { .. } => "unknown",
        }
    }

    /// Build from the three columns as read from the database.
    ///
    /// `Ok(None)` means the column exists and the value is NULL → clear.
    /// `Err(_)` means the column could not be read → unknown, never clear.
    pub fn from_columns(
        reason: Result<Option<String>, ()>,
        at: Result<Option<i64>, ()>,
        batch: Result<Option<String>, ()>,
    ) -> Self {
        match (reason, at, batch) {
            (Ok(None), Ok(None), Ok(None)) => QuarantineState::Clear,
            (Ok(Some(reason)), at, batch) => QuarantineState::Quarantined {
                reason,
                at: at.ok().flatten().unwrap_or(0).max(0) as u64,
                batch: batch.ok().flatten().unwrap_or_default(),
            },
            (Ok(None), Ok(Some(at)), batch) => QuarantineState::Quarantined {
                reason: REASON_PENDING_PROVENANCE.to_string(),
                at: at.max(0) as u64,
                batch: batch.ok().flatten().unwrap_or_default(),
            },
            _ => QuarantineState::Unknown {
                why: "the quarantine columns could not be read on this row".to_string(),
            },
        }
    }

    /// An explicit unknown, for a shard that could not be reached at all.
    pub fn unknown(why: &str) -> Self {
        QuarantineState::Unknown {
            why: why.to_string(),
        }
    }
}

/// The fields a quarantine decision is made from.
#[derive(Debug, Clone, PartialEq)]
pub struct QuarantineView {
    pub category: String,
    pub rl_reward_score: f32,
    pub frequency_count: u32,
    pub quarantine: QuarantineState,
    pub has_embedding: bool,
}

/// The EXACT selection predicate, expressed as named parts so the operation is auditable.
///
/// WHY A CONJUNCTION AND NOT `category = 'manual_teach'`
/// ----------------------------------------------------
/// `category` is caller-supplied and, on its own, is not evidence of anything — the
/// storage GC's own comment already said so. Using it alone would be wrong in both
/// directions: it would condemn any legitimate future `manual_teach` row, and it would
/// rely on a field the writer chooses.
///
/// What makes this population identifiable is the CO-OCCURRENCE of three things that a
/// legitimate write would not produce together:
///
///   1. `category = 'manual_teach'` — the surface the rows arrived through.
///   2. `rl_reward_score = 1.2` exactly — a positive reward on 99.60% of a table, from a
///      writer that is not in this codebase. `INSERT_SQL` writes `0.0`; the column default
///      is `1.0`. Nothing here produces `1.2`.
///   3. an identical `frequency_count` history — the bulk-write signature.
///
/// A legitimate `manual_teach` row written after B.7 carries `reward = 0.0` and does not
/// match. That is the point: **the predicate preserves the possibility of legitimate
/// teaching**, which a category-only rule would destroy.
///
/// Deliberately NOT a conjunct: `kind`, `last_updated`, and anything about
/// `conversation` rows. The `conversation` population was never shown to be contaminated
/// and is not touched by this predicate at all.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QuarantinePredicate {
    /// Required category, if any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub category: Option<String>,
    /// Required exact reward, if any.
    ///
    /// Compared with `==`, not an epsilon. Every member of this population carries the
    /// identical float4 value, so exact equality selects exactly that population and
    /// cannot drift onto an adjacent value.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exact_reward: Option<f32>,
    /// Upper bound on `frequency_count`, if any.
    ///
    /// `None` means "no constraint", which is the deliberate default: 111,000 of the
    /// 1,066,500 rows WERE reinforced, and they came from the same writer. Constraining to
    /// `freq = 1` would leave those 111,000 rows outside the quarantine as a hole. The
    /// dry-run reports the split so this can be reviewed rather than assumed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_frequency: Option<u32>,
}

impl QuarantinePredicate {
    /// The predicate derived from the incident measurement.
    pub fn ingestion_anomaly_v1() -> Self {
        Self {
            category: Some("manual_teach".to_string()),
            exact_reward: Some(1.2),
            max_frequency: None,
        }
    }

    /// Does this row match every set part?
    ///
    /// A row that is already quarantined still matches — the predicate describes the
    /// population, and idempotency is handled by the caller, not by hiding the row from
    /// its own selector.
    pub fn matches(&self, view: &QuarantineView) -> bool {
        if let Some(category) = &self.category {
            if &view.category != category {
                return false;
            }
        }
        if let Some(reward) = self.exact_reward {
            if view.rl_reward_score != reward {
                return false;
            }
        }
        if let Some(max) = self.max_frequency {
            if view.frequency_count > max {
                return false;
            }
        }
        true
    }

    /// A stable, human-readable form of the predicate, for the audit record.
    ///
    /// The audit must record the predicate that was ACTUALLY applied, so it is rendered
    /// from the struct rather than written by hand next to it.
    pub fn describe(&self) -> String {
        let mut parts = Vec::new();
        if let Some(c) = &self.category {
            parts.push(format!("category = '{c}'"));
        }
        if let Some(r) = self.exact_reward {
            parts.push(format!("rl_reward_score = {r}"));
        }
        if let Some(m) = self.max_frequency {
            parts.push(format!("frequency_count <= {m}"));
        }
        if parts.is_empty() {
            // Nothing was constrained. Said explicitly, because an unconstrained predicate
            // matches every row and must be refused by `is_safe_to_apply`.
            return "MATCHES EVERY ROW".to_string();
        }
        if self.max_frequency.is_none() {
            // Stated rather than omitted, so "no frequency constraint" is visible in the
            // audit instead of being inferred from an absence.
            parts.push("frequency_count = ANY".to_string());
        }
        parts.join(" AND ")
    }

    /// Whether this predicate would match any row at all — a guard against an empty
    /// predicate being applied as "quarantine everything".
    pub fn is_empty(&self) -> bool {
        self.category.is_none() && self.exact_reward.is_none() && self.max_frequency.is_none()
    }
}

/// What a dry-run measured. Produced WITHOUT modifying anything.
///
/// Built by folding over rows one at a time, so the same type serves the pure unit tests
/// and the live per-shard scan without a second code path for the arithmetic.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct QuarantineDryRun {
    pub batch: String,
    pub reason: String,
    /// The predicate that was applied, rendered from the struct that applied it.
    pub predicate: String,
    /// Whether the predicate constrained NOTHING, and therefore matched every row.
    ///
    /// Carried as a field rather than inferred from `predicate`, because a safety property
    /// must not depend on how a string happens to be formatted. This is the guard that
    /// stops an unconstrained predicate from being applied as "quarantine everything".
    pub predicate_is_unconstrained: bool,
    pub rows_scanned: usize,
    /// Rows matching the predicate.
    pub candidates: usize,
    pub by_shard: BTreeMap<String, usize>,
    pub by_category: BTreeMap<String, usize>,
    pub by_reward: BTreeMap<String, usize>,
    pub by_frequency: BTreeMap<u32, usize>,
    pub candidates_with_embedding: usize,
    pub candidates_without_embedding: usize,
    /// Candidates already carrying quarantine metadata — a repeat run would not touch
    /// these. This is the idempotency figure.
    pub already_quarantined: usize,
    /// Candidates whose state could not be read; skipped, and still excluded.
    pub candidates_unknown_state: usize,
    /// Candidates this batch would actually write.
    pub would_be_touched: usize,
    /// Rows this batch would not write.
    pub would_remain_untouched: usize,
    /// Shards that could not be read at all. Their rows are NOT counted as clear.
    pub shards_unreadable: Vec<String>,
    /// `true` for a dry-run; `apply` produces the same struct with this set to `false`.
    pub dry_run: bool,
}

impl QuarantineDryRun {
    pub fn new(batch: &str, predicate: &QuarantinePredicate, reason: &str) -> Self {
        Self {
            batch: batch.to_string(),
            reason: reason.to_string(),
            predicate: predicate.describe(),
            predicate_is_unconstrained: predicate.is_empty(),
            dry_run: true,
            ..Default::default()
        }
    }

    /// Fold in one examined row.
    ///
    /// Called for EVERY scanned row, not only candidates, so `rows_scanned` and
    /// `would_remain_untouched` describe the whole population that was looked at.
    pub fn observe(&mut self, shard: &str, view: &QuarantineView, predicate: &QuarantinePredicate) {
        self.observe_n(shard, view, predicate, 1);
    }

    /// Fold in `n` rows sharing the same observed characteristics.
    ///
    /// The live dry-run aggregates server-side, so a whole bucket arrives at once.
    /// Routing both the pure and the SQL path through this one fold keeps the arithmetic
    /// identical — the same reason `RewardSummary` has `add_n`.
    pub fn observe_n(
        &mut self,
        shard: &str,
        view: &QuarantineView,
        predicate: &QuarantinePredicate,
        n: usize,
    ) {
        self.rows_scanned += n;
        if !predicate.matches(view) {
            return;
        }
        self.candidates += n;
        *self.by_shard.entry(shard.to_string()).or_insert(0) += n;
        *self.by_category.entry(view.category.clone()).or_insert(0) += n;
        *self
            .by_reward
            .entry(format!("{:.4}", view.rl_reward_score))
            .or_insert(0) += n;
        *self.by_frequency.entry(view.frequency_count).or_insert(0) += n;
        if view.has_embedding {
            self.candidates_with_embedding += n;
        } else {
            self.candidates_without_embedding += n;
        }
        if view.quarantine.is_quarantined() {
            self.already_quarantined += n;
        } else if view.quarantine.is_unknown() {
            self.candidates_unknown_state += n;
        }
    }

    /// Derive the totals from what was observed.
    ///
    /// `would_be_touched` counts candidates that are neither already quarantined nor in an
    /// unknown state, because those are the only ones an apply would write.
    pub fn finish(&mut self) {
        self.would_be_touched = self
            .candidates
            .saturating_sub(self.already_quarantined)
            .saturating_sub(self.candidates_unknown_state);
        self.would_remain_untouched = self.rows_scanned.saturating_sub(self.would_be_touched);
    }

    /// Whether this dry-run is safe to apply.
    ///
    /// Requires a non-empty predicate, every shard readable, and at least one candidate.
    /// An unreadable shard means rows were never examined, so the candidate set would be
    /// incomplete and an apply would act on a partial picture.
    pub fn is_safe_to_apply(&self) -> bool {
        !self.predicate_is_unconstrained && self.shards_unreadable.is_empty() && self.candidates > 0
    }
}

/// One shard's outcome during an apply.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ShardQuarantineResult {
    pub shard: String,
    pub examined: usize,
    pub selected: usize,
    /// Rows actually written by this call.
    pub quarantined: usize,
    /// Selected rows already carrying this batch id — skipped. This is what makes a
    /// repeat run a no-op.
    pub skipped_already_quarantined: usize,
    /// Selected rows whose state could not be read, so they were left alone.
    pub skipped_unknown_state: usize,
    pub errors: Vec<String>,
}

/// The durable audit record for one quarantine (or unquarantine) operation.
///
/// Records the predicate **that was actually applied**, rendered from the struct rather
/// than restated by hand, so the record cannot drift from the behaviour.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct QuarantineAudit {
    pub batch: String,
    /// The authenticated principal that authorised the operation.
    pub operator: String,
    pub at: u64,
    pub predicate: String,
    pub reason: String,
    pub dry_run: bool,
    pub rows_examined: usize,
    pub rows_selected: usize,
    pub rows_quarantined: usize,
    pub rows_skipped_already_quarantined: usize,
    pub rows_skipped_unknown_state: usize,
    pub rows_skipped_not_matching: usize,
    pub shards: Vec<ShardQuarantineResult>,
    pub errors: Vec<String>,
    /// Rows physically DELETED. Always `0`, recorded so that is provable rather than
    /// merely asserted.
    pub rows_deleted: usize,
    /// Row CONTENT fields (phrase, context, nuance, embedding, reward, frequency)
    /// modified. Always `0`, recorded so that is provable.
    pub content_fields_modified: usize,
}

impl QuarantineAudit {
    /// Seed an audit from the dry-run it is applying, so the recorded predicate and
    /// population are the ones the operator reviewed.
    pub fn from_dry_run(run: &QuarantineDryRun, operator: &str, at: u64) -> Self {
        Self {
            batch: run.batch.clone(),
            operator: operator.to_string(),
            at,
            predicate: run.predicate.clone(),
            reason: run.reason.clone(),
            dry_run: run.dry_run,
            rows_examined: run.rows_scanned,
            rows_selected: run.candidates,
            rows_quarantined: 0,
            rows_skipped_already_quarantined: run.already_quarantined,
            rows_skipped_unknown_state: run.candidates_unknown_state,
            rows_skipped_not_matching: run.rows_scanned.saturating_sub(run.candidates),
            shards: Vec::new(),
            errors: Vec::new(),
            rows_deleted: 0,
            content_fields_modified: 0,
        }
    }

    /// Whether the operation provably touched only quarantine metadata.
    pub fn was_metadata_only(&self) -> bool {
        self.rows_deleted == 0 && self.content_fields_modified == 0
    }
}

/// Whether the unquarantine operation is enabled.
///
/// Disabled unless `ATLAS_ALLOW_UNQUARANTINE=1`. It is a deliberate opt-in rather than a
/// consequence of some other state, so "is unquarantine possible right now?" has one
/// answer, readable from configuration alone.
pub fn unquarantine_enabled() -> bool {
    std::env::var(ALLOW_UNQUARANTINE_ENV)
        .map(|v| v.trim() == "1")
        .unwrap_or(false)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn view(category: &str, reward: f32, freq: u32, state: QuarantineState) -> QuarantineView {
        QuarantineView {
            category: category.to_string(),
            rl_reward_score: reward,
            frequency_count: freq,
            quarantine: state,
            has_embedding: true,
        }
    }

    fn incident_row(freq: u32) -> QuarantineView {
        view("manual_teach", 1.2, freq, QuarantineState::Clear)
    }

    // ── Fail-safe exclusion ──────────────────────────────────────────────────

    /// THE fail-safe: uncertainty must never become trust.
    #[test]
    fn only_a_positively_clear_row_is_eligible() {
        assert!(QuarantineState::Clear.is_eligible());
        assert!(!QuarantineState::Quarantined {
            reason: REASON_PENDING_PROVENANCE.into(),
            at: 1,
            batch: "b".into()
        }
        .is_eligible());
        assert!(
            !QuarantineState::unknown("the shard was unreachable").is_eligible(),
            "an unknown state must NOT be treated as trusted"
        );
        assert!(!QuarantineState::default().is_quarantined());
        assert!(QuarantineState::default().is_eligible());
    }

    #[test]
    fn null_columns_read_as_clear_and_unreadable_columns_do_not() {
        assert_eq!(
            QuarantineState::from_columns(Ok(None), Ok(None), Ok(None)),
            QuarantineState::Clear
        );
        assert_eq!(
            QuarantineState::from_columns(
                Ok(Some("reason".into())),
                Ok(Some(5)),
                Ok(Some("b1".into()))
            ),
            QuarantineState::Quarantined {
                reason: "reason".into(),
                at: 5,
                batch: "b1".into()
            }
        );
        // A column that could not be read must never be reported as clear.
        let unknown = QuarantineState::from_columns(Err(()), Ok(None), Ok(None));
        assert!(unknown.is_unknown(), "got {unknown:?}");
        assert!(!unknown.is_eligible());
    }

    #[test]
    fn a_reason_alone_is_enough_to_mark_a_row_quarantined() {
        let s = QuarantineState::from_columns(Ok(Some("r".into())), Ok(None), Ok(None));
        assert!(s.is_quarantined());
        assert!(!s.is_eligible());
    }

    // ── The predicate ────────────────────────────────────────────────────────

    #[test]
    fn the_incident_predicate_selects_the_anomalous_population() {
        let p = QuarantinePredicate::ingestion_anomaly_v1();
        // Both frequency histories are the same population.
        assert!(p.matches(&incident_row(1)), "the bulk-inserted subset");
        assert!(p.matches(&incident_row(2)), "the reinforced subset");
        assert!(p.matches(&incident_row(130)));
    }

    /// Category alone must never be the rule.
    #[test]
    fn the_predicate_requires_every_conjunct_not_just_the_category() {
        let p = QuarantinePredicate::ingestion_anomaly_v1();
        // Right category, a reward a legitimate write would carry.
        assert!(
            !p.matches(&view("manual_teach", 0.0, 1, QuarantineState::Clear)),
            "a post-B.7 manual_teach row carries reward 0.0 and MUST survive"
        );
        assert!(!p.matches(&view("manual_teach", 1.0, 1, QuarantineState::Clear)));
        // Right reward, wrong category.
        assert!(!p.matches(&view("conversation", 1.2, 1, QuarantineState::Clear)));
    }

    /// `conversation` was never shown to be contaminated, and this predicate must not
    /// touch it on any reward value.
    #[test]
    fn the_predicate_never_selects_conversation_rows() {
        let p = QuarantinePredicate::ingestion_anomaly_v1();
        for reward in [0.0f32, 1.0, 1.2, -1.0] {
            for freq in [1u32, 2, 100] {
                assert!(
                    !p.matches(&view("conversation", reward, freq, QuarantineState::Clear)),
                    "conversation/reward={reward}/freq={freq} must not be selected"
                );
            }
        }
    }

    #[test]
    fn a_frequency_constraint_narrows_the_selection_when_asked() {
        let p = QuarantinePredicate {
            category: Some("manual_teach".into()),
            exact_reward: Some(1.2),
            max_frequency: Some(1),
        };
        assert!(p.matches(&incident_row(1)));
        assert!(!p.matches(&incident_row(2)), "freq 2 exceeds the bound");
    }

    #[test]
    fn the_predicate_is_rendered_verbatim_for_the_audit() {
        let d = QuarantinePredicate::ingestion_anomaly_v1().describe();
        assert!(d.contains("category = 'manual_teach'"), "{d}");
        assert!(d.contains("rl_reward_score = 1.2"), "{d}");
        assert!(d.contains("frequency_count = ANY"), "{d}");
        assert_eq!(
            d,
            QuarantinePredicate::ingestion_anomaly_v1().describe(),
            "the rendering must be stable across calls"
        );
        assert!(QuarantinePredicate {
            category: None,
            exact_reward: None,
            max_frequency: None
        }
        .is_empty());
    }

    /// Regression for a real hole the test suite caught.
    ///
    /// `describe()` used to push a `frequency_count` clause unconditionally, so an
    /// all-`None` predicate rendered as `"frequency_count = ANY"` instead of
    /// `"MATCHES EVERY ROW"` — and a safety check that matched on that string would have
    /// waved through a predicate that selects the entire table.
    #[test]
    fn an_unconstrained_predicate_says_so_and_is_refused() {
        let p = QuarantinePredicate {
            category: None,
            exact_reward: None,
            max_frequency: None,
        };
        assert_eq!(p.describe(), "MATCHES EVERY ROW");
        assert!(p.is_empty());

        let mut run = QuarantineDryRun::new("b", &p, "r");
        assert!(
            run.predicate_is_unconstrained,
            "the flag must be carried explicitly, not inferred from the rendered string"
        );
        run.observe("shard1", &incident_row(1), &p);
        run.finish();
        assert_eq!(run.candidates, 1, "it really does match the row");
        assert!(
            !run.is_safe_to_apply(),
            "a predicate that matches everything must never be applied"
        );
    }

    // ── Dry-run arithmetic and idempotency ───────────────────────────────────

    fn dry_run_over(rows: &[(usize, QuarantineView)]) -> QuarantineDryRun {
        let p = QuarantinePredicate::ingestion_anomaly_v1();
        let mut run = QuarantineDryRun::new("batch-1", &p, REASON_PENDING_PROVENANCE);
        for (shard, v) in rows {
            run.observe(&format!("shard{shard}"), v, &p);
        }
        run.finish();
        run
    }

    #[test]
    fn the_dry_run_reports_the_population_without_changing_anything() {
        let rows = vec![
            (1, incident_row(1)),
            (1, incident_row(2)),
            (2, incident_row(1)),
            (2, view("conversation", 0.0, 1, QuarantineState::Clear)),
            (3, view("site_article", 0.0, 1, QuarantineState::Clear)),
        ];
        let run = dry_run_over(&rows);
        assert_eq!(run.rows_scanned, 5);
        assert_eq!(run.candidates, 3, "three manual_teach+1.2 rows");
        assert_eq!(run.by_shard.get("shard1"), Some(&2));
        assert_eq!(run.by_shard.get("shard2"), Some(&1));
        assert!(run.by_shard.get("shard3").is_none(), "nothing selected there");
        assert_eq!(run.by_category.get("manual_teach"), Some(&3));
        assert_eq!(run.by_reward.get("1.2000"), Some(&3));
        assert_eq!(run.by_frequency.get(&1), Some(&2));
        assert_eq!(run.by_frequency.get(&2), Some(&1));
        assert_eq!(run.candidates_with_embedding, 3);
        assert_eq!(run.candidates_without_embedding, 0);
        assert_eq!(run.would_be_touched, 3);
        assert_eq!(run.would_remain_untouched, 2);
        assert!(run.is_safe_to_apply());
        assert!(run.dry_run, "a dry-run must identify itself as one");
    }

    /// Idempotency, expressed in the pure layer.
    ///
    /// The second run selects the SAME rows — the predicate is unchanged — but every one
    /// of them now carries quarantine metadata, so it would write nothing.
    #[test]
    fn a_second_run_selects_the_same_rows_and_touches_none() {
        let already = QuarantineState::Quarantined {
            reason: REASON_PENDING_PROVENANCE.into(),
            at: 1_000,
            batch: "batch-1".into(),
        };
        let first = dry_run_over(&[(1, incident_row(1)), (2, incident_row(1))]);
        let second = dry_run_over(&[
            (1, view("manual_teach", 1.2, 1, already.clone())),
            (2, view("manual_teach", 1.2, 1, already)),
        ]);

        assert_eq!(second.candidates, first.candidates, "same population selected");
        assert_eq!(second.already_quarantined, 2);
        assert_eq!(
            second.would_be_touched, 0,
            "a repeat run must write nothing — this is idempotency"
        );
        assert_eq!(second.would_remain_untouched, 2);
    }

    #[test]
    fn a_row_with_unknown_state_is_neither_eligible_nor_rewritten() {
        let rows = vec![(
            1,
            view(
                "manual_teach",
                1.2,
                1,
                QuarantineState::unknown("column missing"),
            ),
        )];
        let run = dry_run_over(&rows);
        assert_eq!(run.candidates, 1);
        assert_eq!(run.candidates_unknown_state, 1);
        assert_eq!(run.would_be_touched, 0, "an unknown state is left alone");
        assert!(!QuarantineState::unknown("x").is_eligible());
    }

    #[test]
    fn an_unreadable_shard_makes_the_plan_unsafe() {
        let mut run = dry_run_over(&[(1, incident_row(1))]);
        assert!(run.is_safe_to_apply());
        run.shards_unreadable.push("shard5".to_string());
        assert!(
            !run.is_safe_to_apply(),
            "rows on an unreadable shard were never examined, so the set is incomplete"
        );
    }

    #[test]
    fn an_empty_predicate_or_an_empty_population_is_never_safe_to_apply() {
        let p = QuarantinePredicate {
            category: None,
            exact_reward: None,
            max_frequency: None,
        };
        let mut run = QuarantineDryRun::new("b", &p, "r");
        run.observe("shard1", &incident_row(1), &p);
        run.finish();
        assert!(
            !run.is_safe_to_apply(),
            "a match-everything predicate must be refused"
        );

        let none = dry_run_over(&[(1, view("conversation", 0.0, 1, QuarantineState::Clear))]);
        assert!(!none.is_safe_to_apply(), "an empty population must be refused");
    }

    // ── The audit record ─────────────────────────────────────────────────────

    #[test]
    fn the_audit_records_the_predicate_and_proves_it_was_metadata_only() {
        let run = dry_run_over(&[(1, incident_row(1)), (1, incident_row(2))]);
        let audit = QuarantineAudit::from_dry_run(&run, "operator", 1_234);
        assert_eq!(audit.batch, run.batch);
        assert_eq!(audit.operator, "operator");
        assert_eq!(audit.at, 1_234);
        assert_eq!(audit.predicate, run.predicate);
        assert_eq!(audit.rows_selected, 2);
        assert_eq!(audit.rows_skipped_not_matching, 0);
        assert_eq!(audit.rows_deleted, 0);
        assert_eq!(audit.content_fields_modified, 0);
        assert!(audit.was_metadata_only());
        assert!(audit.dry_run);
    }

    #[test]
    fn the_reason_names_the_evidence_not_a_verdict() {
        assert_eq!(
            REASON_PENDING_PROVENANCE,
            "historical_ingestion_anomaly_pending_provenance"
        );
        assert!(
            !REASON_PENDING_PROVENANCE.contains("malicious"),
            "quarantine must not assert intent"
        );
    }

    #[test]
    fn unquarantine_is_disabled_unless_explicitly_enabled() {
        // The variable is not set in the test environment, so the operation is off —
        // which is the state B.8 requires while ingestion remains frozen.
        assert!(
            !unquarantine_enabled(),
            "unquarantine must be off by default; enable only via {ALLOW_UNQUARANTINE_ENV}=1"
        );
    }
}
