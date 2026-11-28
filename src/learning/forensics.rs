// src/learning/forensics.rs
// PHASE B — DATA FORENSICS over ATLAS's existing memory.
//
// THE QUESTION THIS ANSWERS
// -------------------------
// Not "how do we train on the ~9,600 existing rows?" but:
//
//     "Which of ATLAS's past experiences are trustworthy enough to become
//      learning examples?"
//
// Those are very different questions, and answering the first would be a mistake.
// The historical table is a MEMORY, not a CURRICULUM. Rows in it may be:
//
//   * genuinely useful knowledge   * human-authored teaching
//   * conversations                * observations
//   * duplicated information       * low-quality generated content
//   * stale information            * incomplete interactions
//   * things that should stay MEMORY, never become weights
//
// So the database must not be the teacher. It is *evidence*, and the existing
// eligibility system decides what evidence is strong enough to learn from.
//
// THE FINDING THIS MODULE IS BUILT AROUND
// ---------------------------------------
// `human_learning_vectors` stores no verification evidence. It has `category`,
// text, `frequency_count`, `rl_reward_score` and `last_updated` — and nothing that
// says "this was checked and found correct".
//
// `ExperienceRecord::evaluate()` grants `Eligible` only on positive verification
// evidence (or on a correction pair). A scalar reward is NOT verification: it means
// "a human pressed a button", not "this content is correct". Mapping a number onto
// `VerificationResult` would be INVENTING evidence — precisely the fabrication the
// learning pipeline was built to prevent.
//
// Therefore **`automatically_eligible` is 0 — provably, by design.** This module
// does not weaken that. What it produces instead is:
//
//   1. an honest inventory of what is there and why it cannot be used as-is, and
//   2. a ranked REVIEW SHORTLIST, so a named human can vouch for specific rows —
//      the only truthful route from history into training.
//
// `to_approved_record` performs that conversion, and is reachable ONLY from an
// explicit review decision carrying a reviewer's name.

use std::collections::{BTreeMap, HashSet};

use super::record::{
    ExperienceKind, ExperienceRecord, SourceCategory, UserFeedback, VerificationResult,
};
use crate::memory::quarantine::QuarantineState;

/// Below this many characters there is nothing to learn from.
pub const MIN_CONTENT_CHARS: usize = 12;

/// Categories written by the automatic ingest paths.
const AUTO_CATEGORIES: &[&str] = &["site_article", "site_headline", "discovery", "user_history"];

/// One row as read from the memory table.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct HistoricalRow {
    pub category: String,
    pub phrase: String,
    pub context: String,
    pub nuance: String,
    pub frequency_count: u32,
    pub rl_reward_score: f32,
    pub last_updated: u64,
    /// Whether this row currently participates in learning at all.
    ///
    /// REQUIRED at every struct literal rather than defaulted, so the compiler asks the
    /// question at each construction site. `read_history` is the only production
    /// constructor, and it reads this per row from the database.
    ///
    /// Its absence was a real hole: the historical report and the review route both built
    /// rows without any quarantine state, so a quarantined row was still reported as
    /// `rewarded_awaiting_review` — i.e. offered to a reviewer as trainable. See Phase C0.
    #[serde(default = "quarantine_not_supplied")]
    pub quarantine: QuarantineState,
}

/// Serde default: a row reconstructed from an older payload carried no quarantine state.
///
/// "Not supplied" is NOT "clear". The fail-safe direction is to treat it as unknown, which
/// every downstream decision rejects.
fn quarantine_not_supplied() -> QuarantineState {
    QuarantineState::unknown("the reader did not supply a quarantine state")
}

impl HistoricalRow {
    /// Deterministic CONTENT key — deliberately not a database id.
    ///
    /// The review workflow references rows by this key, so it never has to assume
    /// the live `id` column's type, and the key stays stable across shard
    /// rebalancing or a re-import.
    pub fn row_key(&self) -> String {
        let src = format!(
            "{}|{}|{}|{}",
            self.category, self.phrase, self.context, self.nuance
        );
        format!("{:016x}", super::record::fnv1a_bytes(&src))
    }

    /// The text a training example would actually contain.
    ///
    /// `phrase` is what the row is *about*; `context` is the elaboration. When both
    /// exist they are joined, because the context is usually the informative half.
    pub fn content(&self) -> String {
        let p = self.phrase.trim();
        let c = self.context.trim();
        if c.is_empty() || c == p {
            p.to_string()
        } else if p.is_empty() {
            c.to_string()
        } else {
            format!("{p}\n{c}")
        }
    }

    pub fn is_auto_ingested(&self) -> bool {
        AUTO_CATEGORIES.contains(&self.category.as_str())
    }
}

/// What the forensic scan concludes about one row.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Verdict {
    /// Nothing usable: empty or near-empty content.
    Empty,
    /// Content-identical to a row already seen in this scan.
    Duplicate,
    /// A human marked this row negative — the strongest negative evidence there is.
    HumanRejected,
    /// A REAL human reward signal exists. Highest-priority review shortlist, because
    /// a person cared enough to score it.
    RewardedAwaitingReview,
    /// Question/answer-shaped, correctness unknown.
    PairAwaitingReview,
    /// Bulk auto-ingested material (news, discovery, history).
    AutoIngested,
    /// Everything else. Behaviourally indistinguishable, so it stays memory only.
    MemoryOnly,
    /// WITHDRAWN FROM PARTICIPATION. The row carries quarantine metadata, so it may not
    /// reach training, retrieval or the review shortlist while that metadata stands.
    ///
    /// This is NOT a judgement about the content. `memory::quarantine` defines quarantine
    /// as "provenance not established", which is why the reason text names the evidence
    /// rather than asserting intent.
    Quarantined,
    /// The quarantine state could not be read. Fails safe — treated exactly like
    /// `Quarantined` at every decision point.
    QuarantineUnknown,
}

impl Verdict {
    pub fn as_str(self) -> &'static str {
        match self {
            Verdict::Empty => "empty",
            Verdict::Duplicate => "duplicate",
            Verdict::HumanRejected => "human_rejected",
            Verdict::RewardedAwaitingReview => "rewarded_awaiting_review",
            Verdict::PairAwaitingReview => "pair_awaiting_review",
            Verdict::AutoIngested => "auto_ingested",
            Verdict::MemoryOnly => "memory_only",
            Verdict::Quarantined => "quarantined",
            Verdict::QuarantineUnknown => "quarantine_unknown",
        }
    }

    /// Whether a human could make this row trainable by vouching for it.
    ///
    /// Rejected and empty rows are NOT reviewable: there is either negative evidence
    /// against them or nothing to review.
    ///
    /// Quarantined rows are NOT reviewable either, and that asymmetry is deliberate. A
    /// reviewer vouches for CONTENT; quarantine is a statement about PROVENANCE, and no
    /// amount of approval can establish where a row came from. `to_approved_record` also
    /// forwards the state onto the record, so this is not the only guard.
    pub fn is_reviewable(self) -> bool {
        matches!(
            self,
            Verdict::RewardedAwaitingReview | Verdict::PairAwaitingReview | Verdict::MemoryOnly
        )
    }

    /// Review priority — lower sorts first.
    ///
    /// Rewarded rows lead because a human already expressed interest in them, which
    /// is the best signal this table can offer. Duplicates and empties sink, since a
    /// reviewer's time is the scarce resource and they cannot yield anything.
    pub fn priority(self) -> u8 {
        match self {
            Verdict::RewardedAwaitingReview => 0,
            Verdict::PairAwaitingReview => 1,
            Verdict::MemoryOnly => 2,
            Verdict::AutoIngested => 3,
            Verdict::Duplicate => 4,
            Verdict::HumanRejected => 5,
            Verdict::Empty => 6,
            // Below even `Empty`: these rows are not candidates for anything.
            Verdict::Quarantined => 7,
            Verdict::QuarantineUnknown => 8,
        }
    }
}

/// One row plus the conclusion drawn about it.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Classification {
    pub row_key: String,
    pub category: String,
    pub verdict: Verdict,
    /// WHY — always populated, so a verdict is never a bare label.
    pub reason: String,
    /// True only when this row could enter training WITHOUT a human decision.
    ///
    /// Always `false`. See the module header: the table carries no verification
    /// evidence, so nothing in it can self-certify. The field exists so the invariant
    /// is enforced by a test rather than merely asserted in a comment.
    pub automatically_eligible: bool,
}

/// Classify one row. PURE — no I/O, no clock, so it is fully testable.
///
/// `seen` accumulates content keys across the scan, which is how duplicates are
/// detected. Rules run in order of how strong a statement they make.
pub fn classify(row: &HistoricalRow, seen: &mut HashSet<String>) -> Classification {
    let key = row.row_key();
    let finish = |verdict: Verdict, reason: String| Classification {
        row_key: key.clone(),
        category: row.category.clone(),
        verdict,
        reason,
        // Never true, for any verdict. See the module header.
        automatically_eligible: false,
    };

    // 0. QUARANTINE — checked before everything else, including emptiness and negative
    //    human evidence.
    //
    //    Quarantine is not a statement about quality, it is a statement about whether the
    //    row may participate in the process AT ALL. Ordering it first makes that
    //    unmissable: a quarantined row is reported as quarantined, never as a duplicate of
    //    something and never as a reward worth reviewing.
    //
    //    It also matters for duplicate detection. A quarantined row returns before
    //    `seen.insert`, so it does NOT claim its content key — which means the first CLEAN
    //    row with that content is still classified on its own merits. Had the quarantined
    //    copy gone in first, it would have marked every clean twin a duplicate and
    //    silently removed legitimate rows from the shortlist.
    match &row.quarantine {
        QuarantineState::Quarantined { reason, batch, at } => {
            return finish(
                Verdict::Quarantined,
                format!(
                    "quarantined by batch `{batch}` at {at}: {reason}. The content is not \
                     claimed to be wrong — its provenance is simply not established, so it \
                     may not enter training, retrieval or review while this stands"
                ),
            )
        }
        QuarantineState::Unknown { why } => {
            return finish(
                Verdict::QuarantineUnknown,
                format!(
                    "quarantine state could not be determined ({why}). Treated as quarantined \
                     rather than clear: uncertainty must never silently become trust"
                ),
            )
        }
        QuarantineState::Clear => {}
    }

    // 1. Nothing to learn from.
    let content = row.content();
    let chars = content.trim().chars().count();
    if chars < MIN_CONTENT_CHARS {
        return finish(
            Verdict::Empty,
            format!(
                "content is {chars} char(s), below the {MIN_CONTENT_CHARS}-char minimum, so there \
                 is nothing to learn from"
            ),
        );
    }

    // 2. Negative human evidence. Checked BEFORE duplicates so a rejected row is
    //    never merely counted as a copy of something else.
    if row.rl_reward_score < 0.0 {
        return finish(
            Verdict::HumanRejected,
            format!(
                "a human scored this {:.2}; negative human evidence outranks every other signal \
                 available in this table",
                row.rl_reward_score
            ),
        );
    }

    // 3. Exact duplicate content.
    if !seen.insert(key.clone()) {
        return finish(
            Verdict::Duplicate,
            "content-identical to a row already seen in this scan".to_string(),
        );
    }

    // 4. A real human reward signal. NOT verification — but the best shortlist.
    if row.rl_reward_score > 0.0 {
        return finish(
            Verdict::RewardedAwaitingReview,
            format!(
                "a human scored this +{:.2}, so it is worth reviewing first — but a reward score \
                 is not verification that the content is correct",
                row.rl_reward_score
            ),
        );
    }

    // 5. Question/answer shaped, correctness unknown.
    if row.category == "conversation" && !row.context.trim().is_empty() {
        return finish(
            Verdict::PairAwaitingReview,
            "a question/answer-shaped row whose correctness cannot be established from the table"
                .to_string(),
        );
    }

    // 6. Bulk auto-ingested material.
    if row.is_auto_ingested() {
        return finish(
            Verdict::AutoIngested,
            format!(
                "category `{}` is written by the automatic ingest path, so this is bulk external \
                 text of unknown quality",
                row.category
            ),
        );
    }

    // 7. Everything else.
    finish(
        Verdict::MemoryOnly,
        format!(
            "category `{}` carries no verification evidence, so this stays memory and does not \
             become weights",
            row.category
        ),
    )
}

/// The honest `SourceCategory` for a row, applied ONLY after human approval.
///
/// The reviewer is asserting that the content is correct to learn from, but that
/// does not change where the content CAME FROM. Relabelling every approved row as
/// `HumanAuthored` would destroy the provenance the anti-collapse logic depends on.
pub fn source_for(category: &str) -> SourceCategory {
    match category {
        // A conversation surface: the content came from a user interaction.
        "conversation" => SourceCategory::UserProvided,
        // External text that a human has now checked.
        c if AUTO_CATEGORIES.contains(&c) => SourceCategory::VerifiedExternalCorpus,
        // Anything else a human explicitly vouched for as knowledge.
        _ => SourceCategory::HumanAuthored,
    }
}

/// Convert a REVIEWER-APPROVED historical row into a trainable experience.
///
/// The verification is `UserApproved` and it is only truthful BECAUSE a named human
/// has just vouched for this specific row. That is the entire point: the database
/// cannot self-certify, so approval is recorded as a decision with a name attached,
/// and the resulting record flows through the SAME eligibility rules as live
/// experience — it is not fast-tracked.
///
/// `reviewer` is required and is stored in the record, so "why is this in the
/// training set?" always has an answer.
pub fn to_approved_record(
    row: &HistoricalRow,
    reviewer: &str,
    session: &str,
    now: u64,
) -> ExperienceRecord {
    let content = row.content();
    let mut rec = ExperienceRecord::new(
        now,
        session,
        ExperienceKind::Conversation,
        &row.phrase,
        &content,
        source_for(&row.category),
        // Ties the record to the historical import rather than the live dataset, so
        // imported material can always be told apart from experience ATLAS earned.
        "historical-import",
    )
    .with_verification(VerificationResult::UserApproved)
    .with_model("historical-review")
    // CARRY THE QUARANTINE FORWARD, so the review path cannot launder it away.
    //
    // The route already refuses non-reviewable verdicts, so this is the second of two
    // defences rather than the only one. It exists because a single check at a call site
    // is a convention, whereas forwarding the state means `ExperienceRecord::evaluate()`'s
    // Gate 1 blocks the record even if that call-site check is ever removed or bypassed.
    .with_quarantine(row.quarantine.clone());
    rec.observed.user_feedback = UserFeedback::Positive;
    rec.decision = format!("historical_review:approved_by={reviewer}");
    rec.context = format!(
        "category={} rl_reward={:.2} freq={} row_key={}",
        row.category, row.rl_reward_score, row.frequency_count, row.row_key()
    );
    rec
}

// ── The forensic inventory ───────────────────────────────────────────────────

/// The standing conclusion of a forensic scan, as one honest paragraph.
///
/// Kept as a constant so the wording cannot drift between the module docs, the API
/// response and the documentation.
pub const FINDING: &str =
    "The memory table stores no verification evidence, so NOTHING in it can certify itself as \
     correct training material. A reward score means a human pressed a button, not that the \
     content is right. Converting a reward into a VerificationResult would be inventing \
     evidence. Therefore automatically_eligible is 0 by design, and the only truthful route \
     from history into training is an explicit review decision that carries a reviewer's name.";

/// A whole-table aggregate over the reward, category and frequency columns.
///
/// WHY THIS EXISTS SEPARATELY FROM `scan`
/// ------------------------------------
/// `scan` is fed by `read_history`, which pages rows `ORDER BY last_updated DESC` and
/// is capped by `max_rows`. On a 1,070,757-row table a 100,000-row scan therefore sees
/// only the most recently touched 9.3%. Because every write path stamps `last_updated`,
/// that slice is systematically *the rows written last*, not a sample of the table.
/// Reporting the composition of that slice as the composition of the table is a recency
/// bias — and it produced a demonstrably wrong answer once already (a "95.74% of memory"
/// claim that a whole-table aggregate later revised to 99.60%).
///
/// `RewardSummary` is built from whole-table aggregates (or from any row slice the
/// caller already holds), so it cannot inherit that bias. `of` and `add` are the single
/// arithmetic path, shared by both sources.
#[derive(Debug, Clone, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct RewardSummary {
    /// `{:.4}`-formatted reward -> row count. String keys because f32 is not `Ord`.
    pub reward_buckets: BTreeMap<String, usize>,
    /// Category -> row count, over the SAME rows as `reward_buckets`.
    pub categories: BTreeMap<String, usize>,
    /// `frequency_count` -> row count.
    pub frequencies: BTreeMap<u32, usize>,
    pub rows: usize,
    pub frequency_sum: u64,
    /// Kept as f64 so a large table's total does not lose precision to f32.
    pub reward_sum: f64,
}

impl RewardSummary {
    /// Aggregate a row slice. Used by tests and by any caller that already has rows.
    pub fn of(rows: &[HistoricalRow]) -> Self {
        let mut s = Self::default();
        for r in rows {
            s.add(r.category.clone(), r.rl_reward_score, r.frequency_count);
        }
        s
    }

    /// The one place the arithmetic lives, so the SQL path and the row path agree.
    pub fn add(&mut self, category: String, reward: f32, frequency: u32) {
        self.add_n(category, reward, frequency, 1);
    }

    /// Add `n` rows sharing the same (category, reward, frequency) tuple.
    ///
    /// Exists so a server-side `GROUP BY` can be folded in without materialising every
    /// row: a million-row bucket costs one map update, not a million.
    pub fn add_n(&mut self, category: String, reward: f32, frequency: u32, n: usize) {
        *self.reward_buckets.entry(format!("{reward:.4}")).or_insert(0) += n;
        *self.categories.entry(category).or_insert(0) += n;
        *self.frequencies.entry(frequency).or_insert(0) += n;
        self.rows += n;
        self.frequency_sum += frequency as u64 * n as u64;
        self.reward_sum += reward as f64 * n as f64;
    }

    /// `SUM(frequency_count) - rows`. Every unit is one extra reinforcement event.
    ///
    /// This is the number that exposes a bulk writer: a table whose rows are all born
    /// with `frequency_count = 1` should have a surplus of 0 unless something
    /// *reinforced* rows afterwards.
    pub fn reinforcement_events(&self) -> u64 {
        self.frequency_sum.saturating_sub(self.rows as u64)
    }

    fn bucket_sum(&self, pred: impl Fn(f32) -> bool) -> usize {
        self.reward_buckets
            .iter()
            .filter(|(k, _)| k.parse::<f32>().map(&pred).unwrap_or(false))
            .map(|(_, v)| *v)
            .sum()
    }

    /// Rows with `reward > 0`.
    ///
    /// These are the rows `storage_gc`'s `WHERE rl_reward_score <= 0` predicate can
    /// NEVER delete. A large value here means the GC is inert, not that the table is
    /// clean.
    pub fn positively_rewarded(&self) -> usize {
        self.bucket_sum(|v| v > 0.0)
    }

    pub fn zero_reward(&self) -> usize {
        self.bucket_sum(|v| v == 0.0)
    }

    pub fn negative_reward(&self) -> usize {
        self.bucket_sum(|v| v < 0.0)
    }

    /// Fraction of rows that are immune to the GC predicate, in [0, 1].
    pub fn gc_immune_fraction(&self) -> f32 {
        if self.rows == 0 {
            0.0
        } else {
            self.positively_rewarded() as f32 / self.rows as f32
        }
    }
}

/// A filter over the inventory, so each population can be inspected independently
/// instead of letting a single reward value monopolize the shortlist.
///
/// Duplicate detection still runs over the UNFILTERED stream. A row is a duplicate
/// because it repeats earlier content, and that judgement must not change depending on
/// which subset an operator asked to look at — otherwise two filtered reports would
/// disagree about the same row.
#[derive(Debug, Clone, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ForensicFilter {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verdict: Option<Verdict>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub category: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_reward: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_reward: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_frequency: Option<u32>,
}

impl ForensicFilter {
    /// True when no constraint is set, i.e. the report covers everything read.
    pub fn is_empty(&self) -> bool {
        self.verdict.is_none()
            && self.category.is_none()
            && self.min_reward.is_none()
            && self.max_reward.is_none()
            && self.min_frequency.is_none()
    }

    /// Does this row pass?
    ///
    /// `verdict` is supplied by `classify` rather than recomputed, so a verdict filter
    /// and a category filter compose without a second pass over the row.
    pub fn accepts(&self, row: &HistoricalRow, verdict: Verdict) -> bool {
        if let Some(v) = self.verdict {
            if v != verdict {
                return false;
            }
        }
        if let Some(c) = &self.category {
            if &row.category != c {
                return false;
            }
        }
        if let Some(lo) = self.min_reward {
            if row.rl_reward_score < lo {
                return false;
            }
        }
        if let Some(hi) = self.max_reward {
            if row.rl_reward_score > hi {
                return false;
            }
        }
        if let Some(f) = self.min_frequency {
            if row.frequency_count < f {
                return false;
            }
        }
        true
    }
}

/// A reviewable row, best first.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ShortlistEntry {
    pub row_key: String,
    pub category: String,
    pub verdict: Verdict,
    pub priority: u8,
    /// A short preview, so a human can decide without another round-trip.
    pub preview: String,
    pub rl_reward_score: f32,
    pub reason: String,
}

/// The forensic inventory: what is in the table, and what any of it is good for.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ForensicReport {
    pub scanned: usize,
    /// Verdict → count, so every row lands in exactly one bucket.
    pub counts: BTreeMap<String, usize>,
    /// Category → count, so the operator sees what the table is actually made of.
    pub categories: BTreeMap<String, usize>,
    /// Rows that could enter training WITHOUT a human decision.
    ///
    /// ALWAYS 0. Reported explicitly so the number is visible rather than inferred.
    pub automatically_eligible: usize,
    /// How many rows are reviewable at all (before the shortlist cap).
    pub reviewable: usize,
    /// Rows withheld because of quarantine — `Quarantined` plus `QuarantineUnknown`.
    ///
    /// Reported separately from `counts` so the size of the withdrawn population is
    /// visible without the reader having to add buckets up.
    #[serde(default)]
    pub quarantined_withheld: usize,
    /// The best `shortlist_cap` reviewable rows.
    pub shortlist: Vec<ShortlistEntry>,
    /// The filter actually applied, echoed back so a report is self-describing.
    #[serde(default)]
    pub filter: ForensicFilter,
    /// Rows that were classified but failed `filter`. Counted rather than hidden, so a
    /// narrowed report can never be mistaken for a description of the whole table.
    #[serde(default)]
    pub filtered_out: usize,
    pub finding: String,
}

/// Character-bounded preview.
///
/// Never byte-sliced: this text comes from live web content and regularly contains
/// multi-byte characters, and `&s[..n]` panics when `n` lands mid-character.
fn preview(s: &str, max: usize) -> String {
    if s.chars().count() <= max {
        s.to_string()
    } else {
        format!("{}…", s.chars().take(max).collect::<String>())
    }
}

/// Run the forensic scan with no filter. PURE over its input — the caller supplies
/// the rows. Equivalent to `scan_filtered(rows, cap, &ForensicFilter::default())`.
pub fn scan(rows: &[HistoricalRow], shortlist_cap: usize) -> ForensicReport {
    scan_filtered(rows, shortlist_cap, &ForensicFilter::default())
}

/// Run the forensic scan restricted to the rows `filter` accepts.
///
/// EVERY row is classified, even the ones that will be filtered out, because duplicate
/// detection is a statement about the whole stream: a row is a duplicate because it
/// repeats earlier content, and content is compared across the entire input. Classifying
/// only the subset would make the same row "duplicate" in one report and "memory_only"
/// in another, purely depending on the filter.
///
/// `scanned` therefore reports how many rows were CLASSIFIED, and `filtered_out` how many
/// of those the filter rejected. `scanned + filtered_out` always equals the input length.
pub fn scan_filtered(
    rows: &[HistoricalRow],
    shortlist_cap: usize,
    filter: &ForensicFilter,
) -> ForensicReport {
    let mut seen = HashSet::new();
    let mut counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut categories: BTreeMap<String, usize> = BTreeMap::new();
    let mut shortlist: Vec<ShortlistEntry> = Vec::new();
    let mut automatically_eligible = 0usize;
    let mut quarantined_withheld = 0usize;
    let mut filtered_out = 0usize;
    let mut scanned = 0usize;

    for row in rows {
        let c = classify(row, &mut seen);
        if !filter.accepts(row, c.verdict) {
            filtered_out += 1;
            continue;
        }
        scanned += 1;
        *counts.entry(c.verdict.as_str().to_string()).or_insert(0) += 1;
        *categories.entry(row.category.clone()).or_insert(0) += 1;
        if c.automatically_eligible {
            automatically_eligible += 1;
        }
        if matches!(c.verdict, Verdict::Quarantined | Verdict::QuarantineUnknown) {
            quarantined_withheld += 1;
        }
        if c.verdict.is_reviewable() {
            shortlist.push(ShortlistEntry {
                row_key: c.row_key,
                category: c.category,
                verdict: c.verdict,
                priority: c.verdict.priority(),
                preview: preview(row.content().trim(), 240),
                rl_reward_score: row.rl_reward_score,
                reason: c.reason,
            });
        }
    }

    // Best first. Ties broken by reward, then by key, so the order is DETERMINISTIC —
    // a reviewer working down a list must not see it reshuffle between calls.
    shortlist.sort_by(|a, b| {
        a.priority
            .cmp(&b.priority)
            .then(
                b.rl_reward_score
                    .partial_cmp(&a.rl_reward_score)
                    .unwrap_or(std::cmp::Ordering::Equal),
            )
            .then(a.row_key.cmp(&b.row_key))
    });
    let reviewable = shortlist.len();
    shortlist.truncate(shortlist_cap);

    ForensicReport {
        scanned,
        counts,
        categories,
        automatically_eligible,
        reviewable,
        quarantined_withheld,
        shortlist,
        filter: filter.clone(),
        filtered_out,
        finding: FINDING.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::learning::record::{Eligibility, UseAsTraining};

    fn row(category: &str, phrase: &str, context: &str, reward: f32) -> HistoricalRow {
        HistoricalRow {
            category: category.into(),
            phrase: phrase.into(),
            context: context.into(),
            nuance: String::new(),
            frequency_count: 1,
            rl_reward_score: reward,
            last_updated: 100,
            // The default fixture is an unquarantined row, which is what makes the
            // pre-existing assertions meaningful: quarantine must not perturb anything
            // that was already correct.
            quarantine: QuarantineState::Clear,
        }
    }

    /// The same fixture, carrying a quarantine batch — i.e. one of the incident rows.
    fn qrow(category: &str, phrase: &str, reward: f32) -> HistoricalRow {
        HistoricalRow {
            quarantine: QuarantineState::Quarantined {
                reason: crate::memory::quarantine::REASON_PENDING_PROVENANCE.to_string(),
                at: 1_760_000_000,
                batch: "phaseB8_incident".to_string(),
            },
            ..row(category, phrase, "", reward)
        }
    }

    /// A realistic cross-section of what a memory table actually contains.
    fn mixed_history() -> Vec<HistoricalRow> {
        vec![
            row(
                "conversation",
                "Who is the president of Nigeria?",
                "Bola Ahmed Tinubu, in office since May 2023.",
                0.0,
            ),
            row(
                "site_article",
                "Lagos tech startups raised record funding this quarter",
                "A longer description of the story as ingested from the feed.",
                0.0,
            ),
            row(
                "conversation",
                "wetin dey happen",
                "Plenty things dey happen! Ask me anything specific.",
                2.5,
            ),
            row(
                "custom_knowledge",
                "The NPFL includes Enyimba and Rivers United",
                "",
                0.0,
            ),
            row("conversation", "hi", "", 0.0),
            row("discovery", "Something quite short", "", -1.5),
        ]
    }

    /// THE CENTRAL INVARIANT OF PHASE B.
    ///
    /// No row in the historical table may certify ITSELF as training material. If this
    /// ever fails, the pipeline has started treating the database as the teacher —
    /// the exact failure Phase B exists to prevent.
    #[test]
    fn nothing_in_the_history_is_automatically_eligible() {
        let rows = mixed_history();
        let r = scan(&rows, 50);
        assert_eq!(
            r.automatically_eligible, 0,
            "nothing may self-certify. {}",
            r.finding
        );
        // Every scanned row lands in exactly one bucket: no silent drops.
        assert_eq!(r.counts.values().sum::<usize>(), rows.len());
    }

    #[test]
    fn a_negative_reward_is_rejected_and_is_not_reviewable() {
        let r = scan(
            &[row(
                "conversation",
                "A question long enough to pass",
                "An answer long enough to pass too",
                -2.0,
            )],
            10,
        );
        assert_eq!(r.counts.get("human_rejected"), Some(&1));
        assert_eq!(r.automatically_eligible, 0);
        assert!(
            !r.shortlist.iter().any(|e| e.verdict == Verdict::HumanRejected),
            "there is negative evidence against a rejected row, so it is not up for review"
        );
    }

    #[test]
    fn a_positive_reward_is_shortlisted_but_never_auto_eligible() {
        let r = scan(
            &[row(
                "conversation",
                "A question long enough to pass",
                "An answer long enough to pass too",
                3.0,
            )],
            10,
        );
        assert_eq!(r.counts.get("rewarded_awaiting_review"), Some(&1));
        assert_eq!(r.automatically_eligible, 0, "a reward is not verification");
        assert_eq!(r.shortlist.len(), 1);
        assert!(
            r.shortlist[0].reason.contains("not verification"),
            "the reason must explain why a reward is not enough: {}",
            r.shortlist[0].reason
        );
    }

    #[test]
    fn duplicate_content_is_counted_once_and_the_copy_is_flagged() {
        let a = row(
            "conversation",
            "A question long enough to pass",
            "An answer long enough to pass too",
            0.0,
        );
        let r = scan(&[a.clone(), a], 10);
        assert_eq!(r.counts.get("pair_awaiting_review"), Some(&1));
        assert_eq!(r.counts.get("duplicate"), Some(&1));
    }

    #[test]
    fn empty_content_is_excluded_and_is_not_reviewable() {
        let r = scan(&[row("conversation", "hi", "", 0.0)], 10);
        assert_eq!(r.counts.get("empty"), Some(&1));
        assert!(
            !Verdict::Empty.is_reviewable(),
            "there is nothing for a reviewer to look at"
        );
        assert!(r.shortlist.is_empty());
    }

    /// A reviewer works DOWN a list, so the order must not shuffle between calls.
    #[test]
    fn the_shortlist_is_deterministic_and_puts_rewarded_rows_first() {
        let rows = vec![
            row(
                "conversation",
                "A plain pair long enough here",
                "An answer long enough here too",
                0.0,
            ),
            row(
                "conversation",
                "A rewarded pair long enough",
                "An answer long enough here too",
                5.0,
            ),
        ];
        let forward = scan(&rows, 10);
        let reversed: Vec<HistoricalRow> = rows.iter().rev().cloned().collect();
        let backward = scan(&reversed, 10);

        assert_eq!(
            forward.shortlist[0].verdict,
            Verdict::RewardedAwaitingReview,
            "a human already showed interest in these, so they lead"
        );
        let keys = |r: &ForensicReport| {
            r.shortlist.iter().map(|e| e.row_key.clone()).collect::<Vec<_>>()
        };
        assert_eq!(
            keys(&forward),
            keys(&backward),
            "input order must not change review order"
        );
    }

    // ── The only route from history into training ────────────────────────────

    /// Approval by a NAMED human is what makes a row trainable — and the resulting
    /// record still goes through the ordinary eligibility rules, not around them.
    #[test]
    fn a_named_human_approval_produces_an_eligible_record() {
        let r0 = row(
            "conversation",
            "Who is the president of Nigeria?",
            "Bola Ahmed Tinubu, in office since May 2023.",
            0.0,
        );
        let mut rec = to_approved_record(&r0, "alice", "review-1", 42);
        rec.evaluate();
        assert_eq!(
            rec.eligibility,
            Eligibility::Eligible,
            "a named approval must be sufficient: {}",
            rec.eligibility_reason
        );
        assert_eq!(rec.use_as, UseAsTraining::PositiveTarget);
        assert_eq!(rec.verification, VerificationResult::UserApproved);
    }

    #[test]
    fn an_approved_record_records_who_decided_and_which_row() {
        let r0 = row(
            "conversation",
            "A question long enough here",
            "An answer long enough too",
            0.0,
        );
        let rec = to_approved_record(&r0, "alice", "review-1", 42);
        assert!(
            rec.decision.contains("alice"),
            "\"why is this in the training set?\" must be answerable: {}",
            rec.decision
        );
        assert_eq!(
            rec.dataset_version, "historical-import",
            "imported material must be distinguishable from earned experience"
        );
        assert!(
            rec.context.contains(&r0.row_key()),
            "the record must point back at the row it came from"
        );
    }

    #[test]
    fn source_is_derived_from_the_row_not_relabelled() {
        assert_eq!(source_for("conversation"), SourceCategory::UserProvided);
        assert_eq!(
            source_for("site_article"),
            SourceCategory::VerifiedExternalCorpus
        );
        assert_eq!(source_for("custom_knowledge"), SourceCategory::HumanAuthored);
        // Provenance must stay external, or imported rows could mask self-training
        // collapse in the replay buffer.
        assert!(source_for("site_article").is_external());
        assert!(source_for("conversation").is_external());
    }

    /// The earlier RSS trimmer panic must not reappear here.
    #[test]
    fn a_preview_never_splits_a_multibyte_character() {
        let s = format!("{}{}", "₦".repeat(10), "a".repeat(10));
        let p = preview(&s, 5);
        assert!(
            p.chars().count() <= 6,
            "the preview must be character-bounded, got {p:?}"
        );
        assert!(p.ends_with('…'));
        // Short input is returned intact.
        assert_eq!(preview("short", 240), "short");
    }

    // ── RewardSummary: whole-table aggregates ────────────────────────────────

    /// `row`, but with an explicit `frequency_count`.
    fn row_f(category: &str, phrase: &str, context: &str, reward: f32, freq: u32) -> HistoricalRow {
        HistoricalRow {
            frequency_count: freq,
            ..row(category, phrase, context, reward)
        }
    }

    /// One row of each population the classifier can produce, plus a duplicate.
    ///
    /// Order matters: row 4 repeats row 0's content, so it must classify as `Duplicate`
    /// rather than as another rewarded row.
    fn one_of_each() -> Vec<HistoricalRow> {
        vec![
            row_f("manual_teach", "a rewarded synthetic teaching row", "", 1.2, 1),
            row_f("conversation", "what is the capital of Peru", "Lima", 0.0, 1),
            row_f("site_article", "a news article headline of reasonable length", "", 0.0, 1),
            row("discovery", "tiny", "", 0.0),
            row_f("manual_teach", "a rewarded synthetic teaching row", "", 1.2, 1),
        ]
    }

    #[test]
    fn reward_summary_counts_reinforcement_events_not_rows() {
        let rows = vec![
            row_f("manual_teach", "a long enough phrase one", "", 1.2, 1),
            row_f("manual_teach", "a long enough phrase two", "", 1.2, 2),
            row_f("conversation", "a long enough phrase three", "answer", 0.0, 1),
        ];
        let s = RewardSummary::of(&rows);
        assert_eq!(s.rows, 3);
        assert_eq!(s.frequency_sum, 4);
        assert_eq!(
            s.reinforcement_events(),
            1,
            "SUM(freq) - rows isolates how many extra reinforcements happened"
        );
        assert_eq!(s.positively_rewarded(), 2);
        assert_eq!(s.zero_reward(), 1);
        assert_eq!(s.negative_reward(), 0);
    }

    /// The live incident in miniature.
    ///
    /// `storage_gc`'s only deletion predicate is `rl_reward_score <= 0`. When every row
    /// carries a positive reward, that predicate matches nothing and the GC is inert —
    /// which is a property of the DATA, not of the GC.
    #[test]
    fn a_table_where_every_row_carries_a_positive_reward_is_fully_gc_immune() {
        let rows: Vec<HistoricalRow> = (0..50)
            .map(|i| {
                row_f(
                    "manual_teach",
                    &format!("synthetic phrase number {i}"),
                    "",
                    1.2,
                    1,
                )
            })
            .collect();
        let s = RewardSummary::of(&rows);
        assert_eq!(s.positively_rewarded(), 50);
        assert_eq!(s.zero_reward(), 0);
        assert!(
            (s.gc_immune_fraction() - 1.0).abs() < 1e-6,
            "the GC would delete nothing at all, got {}",
            s.gc_immune_fraction()
        );
    }

    #[test]
    fn add_n_is_identical_to_repeating_add() {
        let mut a = RewardSummary::default();
        let mut b = RewardSummary::default();
        for _ in 0..250 {
            a.add("manual_teach".into(), 1.2, 1);
        }
        b.add_n("manual_teach".into(), 1.2, 1, 250);
        assert_eq!(
            a, b,
            "the server-side GROUP BY path and the row path must agree exactly"
        );
    }

    #[test]
    fn an_empty_table_produces_a_summary_that_does_not_divide_by_zero() {
        let s = RewardSummary::of(&[]);
        assert_eq!(s.rows, 0);
        assert_eq!(s.reinforcement_events(), 0);
        assert_eq!(s.gc_immune_fraction(), 0.0);
    }

    // ── ForensicFilter: inspecting one population at a time ──────────────────

    /// THE load-bearing filter test.
    ///
    /// Row 4 is a duplicate of row 0. When the filter selects `duplicate` alone, row 0 is
    /// excluded — yet row 4 must STILL classify as a duplicate. That is only possible if
    /// every row is classified over the unfiltered stream. Classifying just the subset
    /// would make row 4 the first occurrence of its content and therefore a rewarded row,
    /// and `scanned` would be 0 here.
    #[test]
    fn duplicate_detection_is_unaffected_by_the_filter() {
        let rows = one_of_each();
        let filter = ForensicFilter {
            verdict: Some(Verdict::Duplicate),
            ..Default::default()
        };
        let r = scan_filtered(&rows, 50, &filter);
        assert_eq!(
            r.scanned, 1,
            "the duplicate is still found even though its twin was filtered out"
        );
        assert_eq!(r.filtered_out, 4);
    }

    #[test]
    fn every_row_is_either_scanned_or_filtered_out() {
        let rows = one_of_each();
        let filter = ForensicFilter {
            category: Some("conversation".into()),
            ..Default::default()
        };
        let r = scan_filtered(&rows, 50, &filter);
        assert_eq!(
            r.scanned + r.filtered_out,
            rows.len(),
            "so a narrowed report can never silently lose rows"
        );
        assert_eq!(r.scanned, 1);
        assert!(r.counts.keys().all(|k| k == "pair_awaiting_review"));
    }

    #[test]
    fn a_reward_range_isolates_one_population_from_another() {
        let rows = one_of_each();
        let high = scan_filtered(
            &rows,
            50,
            &ForensicFilter {
                min_reward: Some(1.0),
                ..Default::default()
            },
        );
        assert_eq!(high.scanned, 2, "the rewarded row and its duplicate");

        let zero = scan_filtered(
            &rows,
            50,
            &ForensicFilter {
                max_reward: Some(0.0),
                ..Default::default()
            },
        );
        assert_eq!(zero.scanned, 3, "the pair, the article and the empty row");
    }

    #[test]
    fn a_min_frequency_filter_finds_reinforced_rows_only() {
        let rows = vec![
            row_f("manual_teach", "a reinforced synthetic teaching row", "", 1.2, 2),
            row_f("manual_teach", "an untouched synthetic teaching row", "", 1.2, 1),
        ];
        let r = scan_filtered(
            &rows,
            50,
            &ForensicFilter {
                min_frequency: Some(2),
                ..Default::default()
            },
        );
        assert_eq!(r.scanned, 1, "only the reinforced row matches");
    }

    #[test]
    fn an_empty_filter_reproduces_the_unfiltered_scan() {
        let rows = one_of_each();
        assert!(ForensicFilter::default().is_empty());
        assert_eq!(
            scan(&rows, 50),
            scan_filtered(&rows, 50, &ForensicFilter::default()),
            "adding a filter must not change the default report"
        );
    }

    #[test]
    fn the_report_echoes_the_filter_it_applied() {
        let rows = one_of_each();
        let f = ForensicFilter {
            category: Some("conversation".into()),
            ..Default::default()
        };
        let r = scan_filtered(&rows, 50, &f);
        assert_eq!(r.filter, f, "a narrowed report must be self-describing");
        assert!(!r.filter.is_empty());
    }

    /// The central invariant survives every filter. A filter selects which rows an
    /// operator LOOKS at; it can never be a route to eligibility.
    #[test]
    fn filtering_never_makes_a_row_automatically_eligible() {
        let rows = one_of_each();
        for f in [
            ForensicFilter {
                verdict: Some(Verdict::RewardedAwaitingReview),
                ..Default::default()
            },
            ForensicFilter {
                category: Some("conversation".into()),
                ..Default::default()
            },
            ForensicFilter {
                min_reward: Some(1.0),
                ..Default::default()
            },
            ForensicFilter {
                max_reward: Some(0.0),
                ..Default::default()
            },
        ] {
            let r = scan_filtered(&rows, 50, &f);
            assert_eq!(
                r.automatically_eligible, 0,
                "filtering must never grant eligibility: {f:?}"
            );
        }
    }

    // ── Phase C0: quarantine is enforced in the forensic path ────────────────

    /// THE HOLE THIS CLOSES. Before C0 a quarantined row was still reported as
    /// `rewarded_awaiting_review`, which placed it on the shortlist a human reviews into
    /// training — the 1.2-reward population would have been offered for approval wholesale.
    #[test]
    fn a_quarantined_row_is_never_offered_for_review() {
        let rows = vec![qrow(
            "manual_teach",
            "a synthetic teaching row long enough to pass",
            1.2,
        )];
        let r = scan(&rows, 50);
        assert_eq!(r.counts.get("quarantined"), Some(&1));
        assert_eq!(r.reviewable, 0, "a quarantined row must not reach the shortlist");
        assert!(r.shortlist.is_empty());
        assert_eq!(r.quarantined_withheld, 1);
        assert_eq!(r.automatically_eligible, 0);
    }

    /// The verdict wins over every other rule, including the reward that made the
    /// incident population look attractive in the first place.
    #[test]
    fn quarantine_outranks_reward_emptiness_and_negative_evidence() {
        let rewarded = scan(&[qrow("manual_teach", "rewarded and quarantined", 1.2)], 50);
        assert_eq!(
            rewarded.counts.get("quarantined"),
            Some(&1),
            "not `rewarded_awaiting_review`"
        );

        let short = scan(&[qrow("manual_teach", "hi", 0.0)], 50);
        assert_eq!(
            short.counts.get("quarantined"),
            Some(&1),
            "the withdrawal is the operative fact, not the length"
        );

        let negative = scan(
            &[qrow("conversation", "negatively scored and quarantined", -2.0)],
            50,
        );
        assert_eq!(negative.counts.get("quarantined"), Some(&1));
    }

    /// An unreadable quarantine state is not trust.
    #[test]
    fn an_unknown_quarantine_state_is_withheld_too() {
        let mut r0 = row(
            "custom_knowledge",
            "a knowable fact of sufficient length",
            "",
            0.0,
        );
        r0.quarantine = QuarantineState::unknown("the shard was unreachable");
        let r = scan(&[r0], 50);
        assert_eq!(r.counts.get("quarantine_unknown"), Some(&1));
        assert_eq!(r.reviewable, 0);
        assert_eq!(r.quarantined_withheld, 1);
    }

    /// A quarantined row must not consume its content key. If it did, it would mark every
    /// clean twin a duplicate and quietly remove legitimate rows from the shortlist —
    /// quarantine would then DELETE reviewable memory as a side effect.
    #[test]
    fn a_quarantined_copy_does_not_disqualify_a_clean_twin() {
        let rows = vec![
            qrow("manual_teach", "the same sentence appears in both", 1.2),
            row(
                "conversation",
                "the same sentence appears in both",
                "an answer",
                0.0,
            ),
        ];
        let r = scan(&rows, 50);
        assert_eq!(r.counts.get("quarantined"), Some(&1), "the first is withdrawn");
        assert_eq!(
            r.counts.get("duplicate"),
            None,
            "the clean twin must not be condemned by the quarantined copy"
        );
        assert_eq!(r.counts.get("pair_awaiting_review"), Some(&1));
        assert_eq!(r.reviewable, 1, "the clean row is still reviewable");
    }

    /// The withdrawal cannot be lifted by narrowing the report.
    #[test]
    fn no_filter_can_surface_a_quarantined_row() {
        let rows = vec![
            qrow("manual_teach", "a quarantined teaching row long enough", 1.2),
            row(
                "conversation",
                "an ordinary conversational row",
                "answer",
                0.0,
            ),
        ];
        // Asking explicitly for the incident population returns it as quarantined,
        // never as reviewable.
        let incident = scan_filtered(
            &rows,
            50,
            &ForensicFilter {
                min_reward: Some(1.0),
                ..Default::default()
            },
        );
        assert_eq!(incident.counts.get("quarantined"), Some(&1));
        assert_eq!(incident.reviewable, 0);
        assert_eq!(incident.quarantined_withheld, 1);

        let by_category = scan_filtered(
            &rows,
            50,
            &ForensicFilter {
                category: Some("manual_teach".into()),
                ..Default::default()
            },
        );
        assert_eq!(by_category.quarantined_withheld, 1);
        assert_eq!(by_category.reviewable, 0);
    }

    /// The fail-safe serde default must be `unknown`, never `clear`. A row reconstructed
    /// from an older payload carries no quarantine evidence, and absence of evidence must
    /// not read as a clean bill of health.
    #[test]
    fn a_row_without_a_quarantine_state_is_not_assumed_clear() {
        let json = r#"{"category":"manual_teach","phrase":"p","context":"","nuance":"",
                       "frequency_count":1,"rl_reward_score":1.2,"last_updated":1}"#;
        let parsed: HistoricalRow = serde_json::from_str(json).expect("must deserialize");
        assert!(
            parsed.quarantine.is_unknown(),
            "a missing quarantine state must deserialize as unknown, not clear"
        );
        assert!(!parsed.quarantine.is_eligible());
        assert_eq!(scan(&[parsed], 50).reviewable, 0);
    }

    /// Defence in depth. Even if the route's verdict check were removed, the record carries
    /// the state into `evaluate()`, whose Gate 1 rejects it. This is exactly why
    /// `to_approved_record` forwards the state rather than trusting its caller.
    #[test]
    fn an_approved_quarantined_row_still_cannot_enter_training() {
        let mut rec = to_approved_record(
            &qrow("custom_knowledge", "a fact a reviewer wrongly approved", 1.2),
            "alice",
            "review-1",
            42,
        );
        assert!(
            rec.quarantine.is_quarantined(),
            "the state must be forwarded onto the record, not dropped"
        );
        rec.evaluate();
        assert_eq!(rec.eligibility, Eligibility::Quarantined);
        assert_eq!(rec.use_as, UseAsTraining::None);
    }
}



