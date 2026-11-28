// src/learning/chain_tests.rs
// PHASE C0 — THE END-TO-END ENFORCEMENT CHAIN.
//
// WHY A TEST THAT SPANS MODULES
// -----------------------------
// Every guard in Phase C0 already has its own unit test, and that is exactly what allowed
// the original problem. `MIN_EXTERNAL_FRACTION`, `QuarantineState::is_eligible`,
// `TrustLevel::may_train_on` and `Eligibility::Quarantined` were all implemented, all
// individually correct, and all unreachable from production code. The only signal was a
// count of dead-code warnings.
//
// A guard is real only if a ROW cannot travel from the database into a training dataset
// without meeting it. That is a statement about how the layers COMPOSE, so it has to be
// tested at the composition. A per-function test cannot see a missing wire.
//
// The chain, in the order a row travels it:
//
//     read            -> ScannedRow.quarantine        (human_brain::scan_page)
//     classify        -> forensics::Verdict           (rule 0, before everything)
//     review          -> is_reviewable / to_approved_record
//     evaluate        -> GATE 1 quarantine, GATE 2 acquisition trust
//     replay.append   -> Eligibility::Eligible only
//     training_dataset-> MIN_EXTERNAL_FRACTION
//
// Each test below either proves a row dies at a specific layer, or proves that a row which
// SHOULD pass does pass — because a guard that refuses everything is as broken as one that
// refuses nothing, and is easier to mistake for success.

#[cfg(test)]
mod tests {
    use crate::learning::forensics::{self, HistoricalRow, Verdict};
    use crate::learning::record::{
        Eligibility, ExperienceKind, ExperienceRecord, SourceCategory, UserFeedback,
        VerificationResult,
    };
    use crate::learning::replay::{ReplayBuffer, SampleRejection, MIN_EXTERNAL_FRACTION};
    use crate::memory::provenance::{
        Acquisition, Mechanism, Principal, Provenance, TrustLevel, Verification,
        VerificationStatus,
    };
    use crate::memory::quarantine::{QuarantineState, REASON_PENDING_PROVENANCE};

    const NOW: u64 = 1_760_000_000;

    // ── Fixtures ─────────────────────────────────────────────────────────────

    /// Exactly what `human_learning_vectors` holds 1,066,500 times: a `manual_teach` row
    /// carrying a caller-supplied reward of 1.2, now carrying the B.8 quarantine metadata.
    fn incident_row(i: usize) -> HistoricalRow {
        HistoricalRow {
            category: "manual_teach".to_string(),
            phrase: format!("the synthetic teaching row number {i}"),
            context: String::new(),
            nuance: String::new(),
            frequency_count: 1,
            rl_reward_score: 1.2,
            last_updated: NOW,
            quarantine: QuarantineState::Quarantined {
                reason: REASON_PENDING_PROVENANCE.to_string(),
                at: NOW,
                batch: "phaseB8_incident".to_string(),
            },
        }
    }

    /// An ordinary, unquarantined memory row.
    fn clean_row(category: &str, phrase: &str, reward: f32) -> HistoricalRow {
        HistoricalRow {
            category: category.to_string(),
            phrase: phrase.to_string(),
            context: String::new(),
            nuance: String::new(),
            frequency_count: 1,
            rl_reward_score: reward,
            last_updated: NOW,
            quarantine: QuarantineState::Clear,
        }
    }

    /// An ELIGIBLE record.
    ///
    /// `source` is what decides whether the example counts as EXTERNAL, which is the only
    /// thing the anti-collapse rule measures. The fixture asserts its own eligibility, so a
    /// chain test can never pass merely because its input was ineligible for some unrelated
    /// reason.
    fn eligible(source: SourceCategory, response: &str) -> ExperienceRecord {
        let mut r = ExperienceRecord::new(
            NOW,
            "chain-session",
            ExperienceKind::Conversation,
            "a question worth asking in full",
            response,
            source,
            "chain-test",
        )
        .with_verification(VerificationResult::UserApproved);
        r.observed.user_feedback = UserFeedback::Positive;
        r.evaluate();
        assert_eq!(
            r.eligibility,
            Eligibility::Eligible,
            "fixture must be eligible or the chain assertions prove nothing"
        );
        assert_eq!(r.use_as, crate::learning::record::UseAsTraining::PositiveTarget);
        r
    }

    /// An external text acquisition that a named human has vouched for.
    ///
    /// This is the strongest thing that can be said about ingested text, and it is still not
    /// a measurement — which is the entire point of GATE 2.
    fn vouched_external() -> Provenance {
        Provenance {
            acquisition: Acquisition {
                route: "/ingest".to_string(),
                principal: Principal::Operator,
                at: NOW,
                subsystem: "ingest".to_string(),
                mechanism: Mechanism::ExternalIngest,
                request_id: "req-1".to_string(),
            },
            verification: Verification::human_approved("alice", "I read it", NOW).unwrap(),
            learning_signal: Default::default(),
        }
    }

    /// An unauthenticated write — the shape the incident's 1.2-reward rows would have had.
    fn anonymous_write() -> Provenance {
        Provenance {
            acquisition: Acquisition {
                route: "/memory/remember".to_string(),
                principal: Principal::Anonymous,
                at: NOW,
                subsystem: "http".to_string(),
                mechanism: Mechanism::AnonymousHttp,
                request_id: "req-2".to_string(),
            },
            verification: Verification::unverified(),
            learning_signal: Default::default(),
        }
    }

    fn buffer() -> ReplayBuffer {
        ReplayBuffer::new("chain-test")
    }

    // ── Chain 1: the incident ────────────────────────────────────────────────

    /// THE INCIDENT, END TO END.
    ///
    /// A row from the 1,066,500 can be read, described, and even FORCIBLY approved — and it
    /// still cannot reach a training dataset. Each block is one layer of the chain; the test
    /// fails the moment any single layer stops holding, which is what makes it a test of the
    /// composition rather than of the functions.
    #[test]
    fn a_quarantined_incident_row_cannot_reach_the_training_dataset() {
        let row = incident_row(1);

        // Layer 1 — the forensic report refuses to shortlist it.
        let report = forensics::scan(std::slice::from_ref(&row), 50);
        assert_eq!(report.reviewable, 0, "must not be offered for review");
        assert_eq!(report.quarantined_withheld, 1);
        assert_eq!(
            report.automatically_eligible, 0,
            "a reward of 1.2 must buy nothing at all"
        );

        // Layer 2 — the classifier names it, and does so ahead of the reward.
        let mut seen = std::collections::HashSet::new();
        let cls = forensics::classify(&row, &mut seen);
        assert_eq!(cls.verdict, Verdict::Quarantined);
        assert!(!cls.verdict.is_reviewable());
        assert!(cls.reason.to_lowercase().contains("quarantined"));

        // Layer 3 — forcing approval anyway still carries the state forward.
        let mut rec = forensics::to_approved_record(&row, "alice", "chain", NOW);
        assert!(
            rec.quarantine.is_quarantined(),
            "the review path must forward the state, not drop it"
        );

        // Layer 4 — `evaluate()` rejects on that basis, before any quality scoring.
        rec.evaluate();
        assert_eq!(rec.eligibility, Eligibility::Quarantined);
        assert_eq!(rec.use_as, crate::learning::record::UseAsTraining::None);

        // Layer 5 — so it never enters replay.
        let mut b = buffer();
        assert!(b.append(&rec, NOW).is_none());
        assert_eq!(b.len(), 0, "nothing entered the buffer");

        // Layer 6 — and with nothing in the buffer there is no dataset, and admission says so.
        assert!(b.training_dataset().unwrap().is_empty());
        let admission = b.admission();
        assert!(!admission.admissible);
        assert!(matches!(
            admission.rejection,
            Some(SampleRejection::NotEnoughExamples { have: 0, want: 1 })
        ));
    }

    /// THE FAIL-SAFE HALF. An UNREADABLE quarantine state must behave exactly like a known
    /// quarantine at every layer. If uncertainty could read as trust anywhere, an operator
    /// could un-quarantine the table by breaking a shard.
    #[test]
    fn an_unknown_quarantine_state_travels_the_whole_chain() {
        let mut row = clean_row("custom_knowledge", "a knowable fact worth learning", 1.2);
        row.quarantine = QuarantineState::unknown("shard5 could not be reached");

        let report = forensics::scan(std::slice::from_ref(&row), 50);
        assert_eq!(report.reviewable, 0);
        assert_eq!(report.quarantined_withheld, 1);
        assert_eq!(report.counts.get("quarantine_unknown"), Some(&1));

        let mut rec = forensics::to_approved_record(&row, "alice", "chain", NOW);
        assert!(rec.quarantine.is_unknown(), "forwarded, not silently cleared");
        rec.evaluate();
        assert_eq!(rec.eligibility, Eligibility::Quarantined);

        let mut b = buffer();
        assert!(b.append(&rec, NOW).is_none());
        assert_eq!(b.len(), 0);
    }

    /// Adding rows to the population must not rescue any of them: the withdrawal is per row
    /// and does not depend on the shape of the batch it arrives in.
    #[test]
    fn a_whole_quarantined_population_yields_nothing() {
        let rows: Vec<HistoricalRow> = (0..250).map(incident_row).collect();
        let report = forensics::scan(&rows, 500);
        assert_eq!(report.reviewable, 0, "250 rows, zero shortlisted");
        assert_eq!(report.quarantined_withheld, 250);
        assert!(report.shortlist.is_empty());
        assert_eq!(report.automatically_eligible, 0);

        let mut b = buffer();
        for r in &rows {
            let mut rec = forensics::to_approved_record(r, "alice", "chain", NOW);
            rec.evaluate();
            assert!(b.append(&rec, NOW).is_none());
        }
        assert_eq!(b.len(), 0, "not one of 250 rows entered replay");
    }

    // ── Chain 2: the anti-collapse guard ─────────────────────────────────────

    /// ATLAS TRAINING ON ITS OWN OUTPUT, END TO END.
    ///
    /// Everything here is genuinely eligible: real records, properly verified. It still must
    /// not become a training set, because every example originates from ATLAS itself. This is
    /// the failure mode that yields a model confidently reinforcing its own mistakes — and
    /// before C0 the guard against it was implemented but never reached by any real path.
    #[test]
    fn self_generated_data_alone_is_refused_as_a_training_set() {
        let mut b = buffer();
        for i in 0..40 {
            let rec = eligible(
                SourceCategory::ModelGenerated,
                &format!("ATLAS's own answer number {i}"),
            );
            assert!(b.append(&rec, NOW).is_some(), "each one IS eligible");
        }
        assert_eq!(b.len(), 40, "40 eligible examples did enter replay");
        assert_eq!(b.stats().external_fraction, 0.0);

        // The dataset accessor REFUSES.
        match b.training_dataset() {
            Err(SampleRejection::TooLittleExternalData {
                external_fraction,
                required,
            }) => {
                assert_eq!(external_fraction, 0.0);
                assert_eq!(required, MIN_EXTERNAL_FRACTION);
            }
            other => panic!("expected the anti-collapse refusal, got {other:?}"),
        }

        // And the sampling path refuses for the SAME reason, through the same rule.
        assert!(matches!(
            b.sample_train(4, 7),
            Err(SampleRejection::TooLittleExternalData { .. })
        ));

        // The report explains itself rather than returning a bare boolean.
        let admission = b.admission();
        assert!(!admission.admissible);
        assert_eq!(admission.required_external_fraction, MIN_EXTERNAL_FRACTION);
        assert!(
            admission.reason.contains("ANTI-COLLAPSE"),
            "reason must name the real cause: {}",
            admission.reason
        );
        assert_eq!(
            admission.by_source.get("model_generated"),
            Some(&40),
            "an operator must be able to see WHERE the imbalance comes from"
        );
    }

    /// THE LEGITIMATE ROUTE OUT.
    ///
    /// Externally-originating rows — here, material a named reviewer approved from the
    /// historical table, which is the only truthful route from memory into training — lift
    /// the external fraction above the floor and the dataset becomes admissible. A guard that
    /// can never be satisfied is not a guard, it is a deadlock.
    #[test]
    fn reviewer_approved_external_rows_lift_the_anti_collapse_block() {
        let mut b = buffer();
        for i in 0..9 {
            let rec = eligible(
                SourceCategory::ModelGenerated,
                &format!("ATLAS's own answer number {i}"),
            );
            b.append(&rec, NOW);
        }
        assert!(
            !b.admission().admissible,
            "9 self-generated examples alone must not be admissible"
        );

        for i in 0..3 {
            let approved = eligible(
                SourceCategory::HumanAuthored,
                &format!("a fact a named reviewer vouched for, number {i}"),
            );
            assert!(b.append(&approved, NOW).is_some());
        }
        assert_eq!(b.len(), 12);

        let admission = b.admission();
        assert!(
            admission.external_fraction >= MIN_EXTERNAL_FRACTION,
            "{}",
            admission.reason
        );
        assert!(admission.admissible, "{}", admission.reason);
        assert!(admission.rejection.is_none());
        assert!(b.training_dataset().is_ok());
    }

    // ── Chain 3: GATE 2, at the boundary ─────────────────────────────────────

    /// Externally-asserted text cannot raise the external fraction, because it cannot enter
    /// replay at all — not even with a human vouch and a positive user signal attached. The
    /// anti-collapse floor therefore cannot be satisfied by unverified external text, which
    /// is the loophole it would otherwise have.
    #[test]
    fn vouched_external_text_cannot_enter_replay_to_satisfy_the_fraction() {
        let p = vouched_external();
        assert_eq!(
            p.verification.status,
            VerificationStatus::HumanApproved,
            "the strongest thing that can be said about ingested text"
        );
        assert_eq!(
            p.trust(),
            TrustLevel::OperatorAsserted,
            "and it is still only an assertion"
        );
        assert!(
            !p.trust().may_train_on(),
            "below the floor of `{}`",
            TrustLevel::TRAINING_TRUST_FLOOR.as_str()
        );

        let mut rec = eligible(
            SourceCategory::VerifiedExternalCorpus,
            "ingested article text",
        );
        rec.provenance = Some(p);
        rec.evaluate();
        assert_eq!(
            rec.eligibility,
            Eligibility::Rejected,
            "GATE 2 fires even though the fixture otherwise verifies as Eligible"
        );

        let mut b = buffer();
        assert!(b.append(&rec, NOW).is_none());
        assert_eq!(b.len(), 0);
        assert_eq!(b.stats().external_fraction, 0.0, "the loophole is closed");
    }

    /// The anonymous-write shape — what the incident's 1.2-reward rows would have carried.
    #[test]
    fn an_anonymous_write_cannot_enter_replay_either() {
        let p = anonymous_write();
        assert_eq!(p.trust(), TrustLevel::Untrusted);

        let mut rec = eligible(
            SourceCategory::UserProvided,
            "text from an unauthenticated caller",
        );
        rec.provenance = Some(p);
        rec.evaluate();
        assert_eq!(rec.eligibility, Eligibility::Rejected);

        let mut b = buffer();
        assert!(b.append(&rec, NOW).is_none());
        assert_eq!(b.len(), 0);
    }

    // ── Chain 4: the retrieval layer ─────────────────────────────────────────

    /// THE ONE LAYER THAT CANNOT BE EXERCISED HERE.
    ///
    /// `HumanBrainEngine::retrieve_scored` and `memory::semantic`'s ANN path both exclude
    /// quarantined rows in SQL, and running that needs a live Postgres with pgvector. This
    /// repository has no such fixture, so the predicate is asserted STATICALLY instead.
    ///
    /// That is weaker than an execution test and much stronger than nothing. The specific
    /// regression being guarded is a refactor that drops the `quarantine_batch IS NULL`
    /// clause, which would silently re-admit the entire quarantined population into cognitive
    /// context. The clauses are compiled into this assertion, so deleting one fails the build.
    #[test]
    fn every_retrieval_path_excludes_quarantined_rows_in_sql() {
        let brain = include_str!("../human_brain.rs");
        assert!(
            brain.contains("WHERE quarantine_batch IS NULL"),
            "the unfiltered retrieval query must exclude quarantined rows"
        );
        assert!(
            brain.contains("AND quarantine_batch IS NULL"),
            "the kind-filtered retrieval query must exclude quarantined rows too — wiring only \
             one of the two would be bypassed by whichever path served the request"
        );

        let semantic = include_str!("../memory/semantic.rs");
        assert!(
            semantic.contains("quarantine_batch IS NULL"),
            "the ANN index path must exclude quarantined rows: it is a second route into the \
             same context and must not be weaker than the first"
        );
    }

    // ── The visible walkthrough ──────────────────────────────────────────────

    /// Run this one to SEE the enforcement rather than just read "ok":
    ///
    ///     cargo test c0_enforcement_walkthrough -- --nocapture --exact
    ///
    /// It walks one row from the incident through every layer and prints the ACTUAL decision
    /// at each step. The assertions are the same ones the chain tests make; the printing
    /// exists so the behaviour can be inspected rather than taken on trust.
    ///
    /// Note what layer 3 does: it deliberately BYPASSES the review check by approving a
    /// quarantined row by hand. The row is still stopped, by three independent layers
    /// underneath. That is the difference between one check and defence in depth.
    #[test]
    fn c0_enforcement_walkthrough() {
        let bar = "=".repeat(74);
        println!("\n{bar}");
        println!("  PHASE C0 - ENFORCEMENT WALKTHROUGH");
        println!("  one row from the 1,066,500-row incident, walked end to end");
        println!("{bar}\n");

        // ── Layer 0 ────────────────────────────────────────────────────────
        let row = incident_row(1);
        println!("LAYER 0 - the row as stored");
        println!("  category         : {}", row.category);
        println!("  reward           : {}  <- caller-supplied, not verification", row.rl_reward_score);
        println!("  frequency        : {}", row.frequency_count);
        println!("  quarantine state : {}", row.quarantine.label());
        println!(
            "  content          : \"{}\"",
            row.phrase.chars().take(46).collect::<String>()
        );
        assert!(row.quarantine.is_quarantined());

        // ── Layer 1 ────────────────────────────────────────────────────────
        println!("\nLAYER 1 - forensics::classify()");
        let mut seen = std::collections::HashSet::new();
        let cls = forensics::classify(&row, &mut seen);
        println!("  verdict          : {}", cls.verdict.as_str());
        println!("  reviewable?      : {}", cls.verdict.is_reviewable());
        println!("  auto-eligible?   : {}", cls.automatically_eligible);
        println!("  reason           : {}", cls.reason);
        assert_eq!(cls.verdict, Verdict::Quarantined);
        assert!(!cls.verdict.is_reviewable());

        // ── Layer 2 ────────────────────────────────────────────────────────
        println!("\nLAYER 2 - forensics::scan() over a batch of 100");
        let batch: Vec<HistoricalRow> = (0..100).map(incident_row).collect();
        let report = forensics::scan(&batch, 500);
        println!("  rows submitted   : {}", batch.len());
        println!("  reviewable       : {}", report.reviewable);
        println!("  withheld         : {}", report.quarantined_withheld);
        println!("  auto-eligible    : {}", report.automatically_eligible);
        println!("  shortlist size   : {}", report.shortlist.len());
        assert_eq!(report.reviewable, 0);
        assert_eq!(report.quarantined_withheld, 100);

        // ── Layer 3: deliberately bypass the review check ───────────────────
        println!("\nLAYER 3 - a reviewer approves it ANYWAY (bypassing the layer-1 check)");
        let mut rec = forensics::to_approved_record(&row, "alice", "walkthrough", NOW);
        println!("  verification     : {}", rec.verification.as_str());
        println!("  quarantine on rec: {}", rec.quarantine.label());
        println!("  DEFENCE          : the state is forwarded, not dropped");
        assert!(rec.quarantine.is_quarantined());

        // ── Layer 4 ────────────────────────────────────────────────────────
        println!("\nLAYER 4 - ExperienceRecord::evaluate()   [GATE 1 runs before scoring]");
        rec.evaluate();
        println!("  eligibility      : {:?}", rec.eligibility);
        println!("  use_as           : {:?}", rec.use_as);
        println!("  reason           : {}", rec.eligibility_reason);
        assert_eq!(rec.eligibility, Eligibility::Quarantined);

        // ── Layer 5 ────────────────────────────────────────────────────────
        println!("\nLAYER 5 - ReplayBuffer::append()");
        let mut b = buffer();
        let appended = b.append(&rec, NOW);
        println!("  append succeeded : {}", appended.is_some());
        println!("  buffer length    : {}", b.len());
        assert!(appended.is_none());
        assert_eq!(b.len(), 0);

        // ── Layer 6 ────────────────────────────────────────────────────────
        println!("\nLAYER 6 - ReplayBuffer::training_dataset() / admission()");
        let admission = b.admission();
        println!("  admissible       : {}", admission.admissible);
        println!("  external fraction: {:.1}%", admission.external_fraction * 100.0);
        println!(
            "  required         : {:.1}%",
            admission.required_external_fraction * 100.0
        );
        println!(
            "  rejection code   : {}",
            admission
                .rejection
                .as_ref()
                .map(|r| r.code())
                .unwrap_or("(none)")
        );
        assert!(!admission.admissible);

        println!("\n{}", "-".repeat(74));
        println!("  RESULT: the row could not reach a training dataset.");
        println!("  Stopped at layer 1 - and stopped again at layers 3, 4 and 5");
        println!("  even when layer 1 was deliberately bypassed.");
        println!("{}\n", "=".repeat(74));
    }
}
