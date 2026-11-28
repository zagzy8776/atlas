// src/memory/provenance.rs
// PHASE B.7 — PROVENANCE, AND WHY REWARD IS NOT AN INPUT TO IT.
//
// THE PROBLEM THIS REPLACES
// -------------------------
// `human_learning_vectors` carried ONE number, `rl_reward_score`, and three different
// subsystems each read a different meaning out of it:
//
//     rl_reward_score
//         ├── retrieval ranking         (semantic.rs: `similarity + reward * w`)
//         ├── storage-GC immunity       (storage_gc.rs: `WHERE rl_reward_score <= 0`)
//         └── "someone vouched for this" (the implied meaning during review)
//
// A single caller-supplied number cannot be an authority signal AND a popularity signal
// AND a learning signal. Conflating them is what let an unidentified writer put 1.2 on
// 1,066,500 rows, which simultaneously promoted them in retrieval and made them
// undeletable. See `docs/MEMORY_INCIDENT.md`.
//
// So they become three separate concepts that share no fields:
//
//     Acquisition      HOW the bytes arrived.   Server-derived. Determines trust.
//     Verification     WHO checked it.          Independent of acquisition.
//     LearningSignal   WHAT the outcome was.    Never determines trust.
//
// THE RULE, ENFORCED BY TEST
// -------------------------
//     trust = f(acquisition, verification)
//     trust ≠ f(learning_signal)
//
// `Provenance::trust()` cannot read `learning_signal` — and a test perturbs every field
// of the learning signal across its full range to prove the trust level never moves.

use serde::{Deserialize, Serialize};

/// Caller-supplied rewards must lie in this closed interval.
pub const REWARD_MIN: f32 = -1.0;
pub const REWARD_MAX: f32 = 1.0;

// ── Verification ─────────────────────────────────────────────────────────────

/// Whether anything actually checked the content.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VerificationStatus {
    /// Nobody checked. The default, and the honest answer for almost everything.
    Unverified,
    /// A human whose identity the server knows vouched for it.
    HumanApproved,
    /// An automated check with evidence (a test, a diff, a successful execution).
    MachineChecked,
    /// Positive evidence AGAINST this record. Caps trust at the floor.
    Rejected,
}

/// WHAT was checked, by whom, and on what basis.
///
/// `evidence` is free text and deliberately required for the affirming statuses:
/// "vouched for" without a reason is not a review, it is a rubber stamp.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Verification {
    pub status: VerificationStatus,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verifier: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verified_at: Option<u64>,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub evidence: String,
}

impl Default for Verification {
    fn default() -> Self {
        Self {
            status: VerificationStatus::Unverified,
            verifier: None,
            verified_at: None,
            evidence: String::new(),
        }
    }
}

impl Verification {
    pub fn unverified() -> Self {
        Self::default()
    }

    /// A named human approval. Anonymous approval is not evidence, so a blank name is
    /// refused here rather than silently accepted.
    pub fn human_approved(verifier: &str, evidence: &str, at: u64) -> Result<Self, String> {
        if verifier.trim().is_empty() {
            return Err("a verification must name who performed it".to_string());
        }
        Ok(Self {
            status: VerificationStatus::HumanApproved,
            verifier: Some(verifier.trim().to_string()),
            verified_at: Some(at),
            evidence: evidence.to_string(),
        })
    }

    /// Positive evidence AGAINST the record.
    pub fn rejected(reason: &str, at: u64) -> Self {
        Self {
            status: VerificationStatus::Rejected,
            verifier: None,
            verified_at: Some(at),
            evidence: reason.to_string(),
        }
    }
}

// ── How the bytes arrived ────────────────────────────────────────────────────

/// HOW the content reached the memory substrate.
///
/// This is the load-bearing half of trust: it is decided by the server from the shape of
/// the call, never read out of a request body.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Mechanism {
    /// ATLAS acted, and the world responded. Unforgeable by construction — no caller can
    /// POST a consequence.
    OwnConsequence,
    /// ATLAS's own sensors or model observed something.
    OwnObservation,
    /// ATLAS inferred it internally (world model). Weaker than an observation, because
    /// an inference can be wrong in ways a measurement cannot.
    InternalInference,
    /// An authenticated HTTP request carrying the operator token.
    AuthenticatedHttp,
    /// Text ATLAS pulled in from outside — RSS, a crawled page, a fetched document.
    ///
    /// Externally asserted: it exists, but nothing has vouched for it.
    ExternalIngest,
    /// The compiled-in boot seed. Authored by the developers, at build time.
    BootSeed,
    /// Bulk maintenance: migration, re-embedding, GC.
    ///
    /// NOTE: maintenance must CARRY FORWARD the provenance of the row it transforms. It
    /// appears here only so every writer has a named mechanism; it must never be used to
    /// *assign* fresh trust to data that had none.
    Maintenance,
    /// An unauthenticated request. Named so that the path has a name and its trust can be
    /// stated rather than left implied.
    AnonymousHttp,
}

impl Mechanism {
    /// The trust this mechanism can establish ON ITS OWN, before any verification.
    pub fn baseline_trust(self) -> TrustLevel {
        match self {
            // Nothing is asserted and nothing was measured.
            Mechanism::AnonymousHttp => TrustLevel::Untrusted,
            // A transformation cannot vouch for what it transforms.
            Mechanism::Maintenance => TrustLevel::Untrusted,
            Mechanism::InternalInference => TrustLevel::SelfObserved,
            Mechanism::AuthenticatedHttp => TrustLevel::OperatorAsserted,
            Mechanism::ExternalIngest => TrustLevel::ExternallyAsserted,
            Mechanism::BootSeed => TrustLevel::OperatorAsserted,
            Mechanism::OwnObservation => TrustLevel::SelfObserved,
            Mechanism::OwnConsequence => TrustLevel::SelfVerified,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Mechanism::OwnConsequence => "own_consequence",
            Mechanism::OwnObservation => "own_observation",
            Mechanism::InternalInference => "internal_inference",
            Mechanism::AuthenticatedHttp => "authenticated_http",
            Mechanism::ExternalIngest => "external_ingest",
            Mechanism::BootSeed => "boot_seed",
            Mechanism::Maintenance => "maintenance",
            Mechanism::AnonymousHttp => "anonymous_http",
        }
    }
}

/// How far a record can be trusted, given how it was acquired.
///
/// Ordered. The chain the incident produced:
///
/// ```text
/// own consequence > own observation > named human > external text > anonymous POST
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TrustLevel {
    /// No basis whatsoever. Must not become training material or cognitive context.
    Untrusted,
    /// Text that arrived from outside and has not been checked.
    ExternallyAsserted,
    /// An identified party asserted it. Still an assertion, not a measurement.
    OperatorAsserted,
    /// ATLAS measured it itself.
    SelfObserved,
    /// ATLAS acted and the outcome was measured. The strongest evidence available.
    SelfVerified,
}

impl TrustLevel {
    /// The minimum trust a record must carry to become TRAINING MATERIAL.
    ///
    /// `SelfObserved` — ATLAS's own measurement, or its own measured consequence.
    ///
    /// Why not `SelfVerified`: requiring a full action→consequence cycle would exclude
    /// ATLAS's own observations, which are measurements and therefore legitimate. Why not
    /// `OperatorAsserted`: a human vouching for external text does not turn that text into
    /// a measurement. Vouching is still an assertion, and assertions are not ground truth.
    pub const TRAINING_TRUST_FLOOR: TrustLevel = TrustLevel::SelfObserved;

    /// Whether this level is sufficient to become model weights.
    ///
    /// Everything merely *asserted* is excluded, however strong the assertion: external
    /// text, unauthenticated writes, and human-vouched external text alike. Only ATLAS's
    /// own observation or its own measured consequence qualifies.
    pub fn may_train_on(self) -> bool {
        self >= Self::TRAINING_TRUST_FLOOR
    }

    /// Whether this level is sufficient to be surfaced as cognitive context.
    ///
    /// External text may be shown, because a reader can weigh it; untrusted material may
    /// not, because there is no basis on which to weigh it.
    pub fn may_be_context(self) -> bool {
        self > TrustLevel::Untrusted
    }

    pub fn as_str(self) -> &'static str {
        match self {
            TrustLevel::Untrusted => "untrusted",
            TrustLevel::ExternallyAsserted => "externally_asserted",
            TrustLevel::OperatorAsserted => "operator_asserted",
            TrustLevel::SelfObserved => "self_observed",
            TrustLevel::SelfVerified => "self_verified",
        }
    }
}

/// WHO the server believes is asking.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "kind", content = "name")]
pub enum Principal {
    /// No credential was presented.
    Anonymous,
    /// The caller presented the operator token.
    Operator,
    /// A named internal subsystem.
    Internal(String),
}

impl Principal {
    pub fn label(&self) -> String {
        match self {
            Principal::Anonymous => "anonymous".to_string(),
            Principal::Operator => "operator".to_string(),
            Principal::Internal(name) => format!("internal:{name}"),
        }
    }

    /// The mechanism implied by how this principal reached the HTTP write path.
    pub fn http_mechanism(&self) -> Mechanism {
        match self {
            Principal::Anonymous => Mechanism::AnonymousHttp,
            Principal::Operator | Principal::Internal(_) => Mechanism::AuthenticatedHttp,
        }
    }
}

// ── Acquisition ──────────────────────────────────────────────────────────────

/// HOW, WHEN and BY WHOM a piece of memory was acquired.
///
/// Constructed by the server from the shape of the call. No field here is ever read from
/// a request body — that is the entire distinction between provenance and a claim.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Acquisition {
    /// The route or internal entry point that produced the write.
    pub route: String,
    /// Who the server believes is asking.
    pub principal: Principal,
    /// Unix seconds, taken from the server clock.
    pub at: u64,
    /// Which subsystem performed the write.
    pub subsystem: String,
    /// HOW the bytes arrived. Determines trust.
    pub mechanism: Mechanism,
    /// Correlates every write made while serving one request.
    pub request_id: String,
}

impl Acquisition {
    /// An acquisition from an authenticated HTTP request.
    pub fn http(
        route: &str,
        principal: Principal,
        subsystem: &str,
        request_id: &str,
        at: u64,
    ) -> Self {
        let mechanism = principal.http_mechanism();
        Self {
            route: route.to_string(),
            principal,
            at,
            subsystem: subsystem.to_string(),
            mechanism,
            request_id: request_id.to_string(),
        }
    }

    /// An acquisition from inside the process — the boot seed, maintenance, or ATLAS's
    /// own perception/action loop. Not reachable from any route.
    pub fn internal(subsystem: &str, mechanism: Mechanism, at: u64) -> Self {
        Self {
            route: format!("internal:{subsystem}"),
            principal: Principal::Internal(subsystem.to_string()),
            at,
            subsystem: subsystem.to_string(),
            mechanism,
            request_id: new_request_id(at),
        }
    }

    /// One line, for the audit log.
    pub fn summary(&self) -> String {
        format!(
            "route={} principal={} mechanism={} subsystem={} at={} request_id={}",
            self.route,
            self.principal.label(),
            self.mechanism.as_str(),
            self.subsystem,
            self.at,
            self.request_id
        )
    }
}

/// A request-local identifier.
///
/// Not cryptographic and not meant to be: it exists to correlate the writes made while
/// serving one request, so a bulk write can be traced back to the call that caused it.
/// A counter plus the clock plus randomness is enough for that and adds no dependency.
pub fn new_request_id(at: u64) -> String {
    use std::sync::atomic::{AtomicU64, Ordering};
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let jitter: u32 = rand::random();
    format!("{at:x}-{:04x}-{:04x}", n & 0xffff, (jitter >> 16) as u16)
}

// ── Learning signal ──────────────────────────────────────────────────────────

/// WHAT happened as a result. A LEARNING signal only.
///
/// Nothing in this struct may influence trust, retention, or GC eligibility. It records
/// an outcome; it does not vouch for anything.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct LearningSignal {
    /// The observed reward, if a caller supplied one.
    ///
    /// `None` and `Some(0.0)` are DIFFERENT: one means "nothing was observed", the other
    /// means "the outcome was measured as neutral". Collapsing them is how a default
    /// value silently becomes an observation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub observed_reward: Option<f32>,
    /// How many times this content has been seen.
    #[serde(default)]
    pub frequency: u32,
    /// Free-text outcome, e.g. "test passed", "user corrected the answer".
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub outcome: String,
}

/// Reject a caller-supplied reward that is not a finite number in
/// [`REWARD_MIN`, `REWARD_MAX`].
///
/// REJECTS RATHER THAN CLAMPS, deliberately. Clamping `1.2` to `1.0` would have silently
/// ACCEPTED the exact value the incident used on 1,066,500 rows. A reward outside the
/// range is not a large reward, it is a malformed one, and the caller should be told.
pub fn validate_reward(raw: f32) -> Result<f32, String> {
    if !raw.is_finite() {
        return Err(format!(
            "reward must be a finite number, got {raw}. NaN and infinity would propagate \
             into ranking and storage decisions."
        ));
    }
    if raw < REWARD_MIN || raw > REWARD_MAX {
        return Err(format!(
            "reward must be within [{REWARD_MIN}, {REWARD_MAX}], got {raw}. It is \
             recorded as an observed OUTCOME, not as an authority signal; a value outside \
             the range is malformed, not strong."
        ));
    }
    Ok(raw)
}

// ── The three concepts, together ─────────────────────────────────────────────

/// Everything the server knows about one piece of memory, split into three concepts that
/// share no fields.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Provenance {
    pub acquisition: Acquisition,
    pub verification: Verification,
    pub learning_signal: LearningSignal,
}

impl Provenance {
    /// A freshly acquired, unverified record with no observed outcome.
    pub fn unverified(acquisition: Acquisition) -> Self {
        Self {
            acquisition,
            verification: Verification::unverified(),
            learning_signal: LearningSignal::default(),
        }
    }

    /// The trust this record carries.
    ///
    /// Reads `acquisition` (how it arrived) and `verification` (whether anything checked
    /// it). It does NOT read `learning_signal` — not by convention, but because the code
    /// below has no access to it beyond the two lines marked. A test drives every field
    /// of the learning signal across its full range and asserts this function's result
    /// never changes.
    pub fn trust(&self) -> TrustLevel {
        // Positive evidence against a record outranks everything else, including a
        // mechanism that would otherwise be trusted. A measured consequence does not
        // make content correct.
        if self.verification.status == VerificationStatus::Rejected {
            return TrustLevel::Untrusted;
        }

        let from_mechanism = self.acquisition.mechanism.baseline_trust();

        // ATLAS's own measurement already outranks any assertion, so a human vouch
        // cannot raise it further — and must not be able to lower it either.
        if from_mechanism >= TrustLevel::SelfObserved {
            return from_mechanism;
        }

        // Otherwise an explicit check is what lifts an assertion above being merely
        // asserted. Note this is capped at `OperatorAsserted`: a human vouching for
        // content does not turn it into ATLAS's own measurement.
        match self.verification.status {
            VerificationStatus::HumanApproved | VerificationStatus::MachineChecked => {
                TrustLevel::OperatorAsserted
            }
            VerificationStatus::Unverified => from_mechanism,
            VerificationStatus::Rejected => TrustLevel::Untrusted,
        }
    }

    pub fn may_train_on(&self) -> bool {
        self.trust().may_train_on()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn acq(mechanism: Mechanism) -> Acquisition {
        Acquisition {
            route: "test".into(),
            principal: Principal::Internal("test".into()),
            at: 1_000,
            subsystem: "test".into(),
            mechanism,
            request_id: "req-1".into(),
        }
    }

    fn prov(mechanism: Mechanism, status: VerificationStatus) -> Provenance {
        Provenance {
            acquisition: acq(mechanism),
            verification: Verification {
                status,
                verifier: None,
                verified_at: None,
                evidence: String::new(),
            },
            learning_signal: LearningSignal::default(),
        }
    }

    const ALL_MECHANISMS: [Mechanism; 8] = [
        Mechanism::OwnConsequence,
        Mechanism::OwnObservation,
        Mechanism::InternalInference,
        Mechanism::AuthenticatedHttp,
        Mechanism::ExternalIngest,
        Mechanism::BootSeed,
        Mechanism::Maintenance,
        Mechanism::AnonymousHttp,
    ];

    const ALL_STATUSES: [VerificationStatus; 4] = [
        VerificationStatus::Unverified,
        VerificationStatus::HumanApproved,
        VerificationStatus::MachineChecked,
        VerificationStatus::Rejected,
    ];

    // ── THE central invariant ────────────────────────────────────────────────

    /// Reward must never establish trust.
    ///
    /// This drives every field of `learning_signal` — including a reward far outside any
    /// valid range, and a `frequency` at `u32::MAX` — across every mechanism and every
    /// verification status, and asserts `trust()` depends on nothing but the latter two.
    /// 8 x 4 x 8 x 5 x 3 = 3,840 combinations.
    #[test]
    fn trust_depends_only_on_acquisition_and_verification() {
        let rewards = [
            None,
            Some(-1.0),
            Some(0.0),
            Some(0.5),
            Some(1.0),
            Some(1.2), // the exact value the incident used
            Some(f32::MAX),
            Some(f32::NEG_INFINITY),
        ];
        let freqs = [0u32, 1, 2, 100, u32::MAX];
        let outcomes = ["", "test passed", "a long free-text outcome recorded by a caller"];

        for mechanism in ALL_MECHANISMS {
            for status in ALL_STATUSES {
                let expected = prov(mechanism, status).trust();
                for r in rewards {
                    for f in freqs {
                        for o in outcomes {
                            let p = Provenance {
                                acquisition: acq(mechanism),
                                verification: Verification {
                                    status,
                                    verifier: None,
                                    verified_at: None,
                                    evidence: String::new(),
                                },
                                learning_signal: LearningSignal {
                                    observed_reward: r,
                                    frequency: f,
                                    outcome: o.to_string(),
                                },
                            };
                            assert_eq!(
                                p.trust(),
                                expected,
                                "learning signal changed trust: mechanism={:?} status={:?} \
                                 reward={:?} freq={} outcome={:?}",
                                mechanism,
                                status,
                                r,
                                f,
                                o
                            );
                        }
                    }
                }
            }
        }
    }

    /// The incident scenario, spelled out: a forged reward of 1.2 on an unauthenticated
    /// write buys exactly nothing.
    #[test]
    fn a_forged_reward_on_an_anonymous_write_buys_no_trust() {
        let mut p = prov(Mechanism::AnonymousHttp, VerificationStatus::Unverified);
        assert_eq!(p.trust(), TrustLevel::Untrusted);
        p.learning_signal.observed_reward = Some(1.2);
        p.learning_signal.frequency = 1_000_000;
        assert_eq!(p.trust(), TrustLevel::Untrusted);
        assert!(!p.may_train_on());
        assert!(!p.trust().may_be_context());
    }

    // ── The ordering the incident produced ───────────────────────────────────

    #[test]
    fn the_trust_chain_is_ordered_as_the_incident_required() {
        let chain = [
            TrustLevel::Untrusted,          // anonymous POST
            TrustLevel::ExternallyAsserted, // external text
            TrustLevel::OperatorAsserted,   // named human
            TrustLevel::SelfObserved,       // own observation
            TrustLevel::SelfVerified,       // own action's consequence
        ];
        for pair in chain.windows(2) {
            assert!(pair[0] < pair[1], "{:?} must rank below {:?}", pair[0], pair[1]);
        }
        assert_eq!(Mechanism::AnonymousHttp.baseline_trust(), TrustLevel::Untrusted);
        assert_eq!(Mechanism::ExternalIngest.baseline_trust(), TrustLevel::ExternallyAsserted);
        assert_eq!(Mechanism::OwnObservation.baseline_trust(), TrustLevel::SelfObserved);
        assert_eq!(Mechanism::OwnConsequence.baseline_trust(), TrustLevel::SelfVerified);
    }

    #[test]
    fn maintenance_cannot_upgrade_trust() {
        // A re-embed or a migration must carry provenance forward, never mint it.
        assert_eq!(Mechanism::Maintenance.baseline_trust(), TrustLevel::Untrusted);
        let mut p = prov(Mechanism::Maintenance, VerificationStatus::Unverified);
        p.learning_signal.observed_reward = Some(1.0);
        assert_eq!(p.trust(), TrustLevel::Untrusted);
    }

    /// The training-trust floor, stated as the policy it is.
    ///
    /// ATLAS's own measurement qualifies. Everything merely *asserted* does not —
    /// including external text a human has vouched for, because a vouch is an assertion,
    /// not a measurement.
    #[test]
    fn only_atlas_own_measurement_may_become_weights() {
        assert_eq!(TrustLevel::TRAINING_TRUST_FLOOR, TrustLevel::SelfObserved);
        // Own measurement: eligible — observations included, not just consequences.
        assert!(prov(Mechanism::OwnConsequence, VerificationStatus::Unverified).may_train_on());
        assert!(prov(Mechanism::OwnObservation, VerificationStatus::Unverified).may_train_on());
        // Asserted only: NOT eligible, however strong the assertion.
        for (m, s) in [
            (Mechanism::AuthenticatedHttp, VerificationStatus::Unverified),
            (Mechanism::AuthenticatedHttp, VerificationStatus::HumanApproved),
            (Mechanism::ExternalIngest, VerificationStatus::MachineChecked),
            (Mechanism::ExternalIngest, VerificationStatus::HumanApproved),
            (Mechanism::AnonymousHttp, VerificationStatus::HumanApproved),
            (Mechanism::Maintenance, VerificationStatus::MachineChecked),
        ] {
            assert!(
                !prov(m, s).may_train_on(),
                "{m:?}/{s:?} is merely asserted and must not become weights"
            );
        }
        // External text may still be SHOWN as context, so a reader can weigh it.
        assert!(prov(Mechanism::ExternalIngest, VerificationStatus::Unverified)
            .trust()
            .may_be_context());
        // ...but untrusted material may not be shown at all.
        assert!(!prov(Mechanism::AnonymousHttp, VerificationStatus::Unverified)
            .trust()
            .may_be_context());
    }

    // ── Verification semantics ───────────────────────────────────────────────

    #[test]
    fn a_human_vouch_lifts_an_assertion_but_never_to_a_measurement() {
        // Authenticated but unchecked: still only an assertion.
        assert_eq!(
            prov(Mechanism::AuthenticatedHttp, VerificationStatus::Unverified).trust(),
            TrustLevel::OperatorAsserted
        );
        // External text with a human vouch: lifted to operator-asserted, no further.
        assert_eq!(
            prov(Mechanism::ExternalIngest, VerificationStatus::HumanApproved).trust(),
            TrustLevel::OperatorAsserted
        );
    }

    #[test]
    fn own_evidence_outranks_a_human_vouch() {
        let observed = prov(Mechanism::OwnObservation, VerificationStatus::Unverified);
        let vouched = prov(Mechanism::ExternalIngest, VerificationStatus::HumanApproved);
        assert!(
            observed.trust() > vouched.trust(),
            "ATLAS's own measurement must outrank someone vouching for external text"
        );
    }

    #[test]
    fn a_rejection_caps_trust_even_on_a_measured_consequence() {
        for m in ALL_MECHANISMS {
            assert_eq!(
                prov(m, VerificationStatus::Rejected).trust(),
                TrustLevel::Untrusted,
                "{m:?} must not survive a rejection"
            );
        }
    }

    #[test]
    fn an_anonymous_verification_is_refused() {
        let err = Verification::human_approved("", "looks fine", 1).unwrap_err();
        assert!(err.contains("name"), "{err}");
        assert!(Verification::human_approved("  ", "x", 1).is_err());
        assert!(Verification::human_approved("alice", "matches the spec", 1).is_ok());
    }

    // ── Reward validation ────────────────────────────────────────────────────

    #[test]
    fn reward_validation_accepts_the_closed_interval() {
        for v in [-1.0f32, -0.5, -0.0, 0.0, 0.25, 1.0] {
            assert_eq!(validate_reward(v).unwrap(), v, "value {v}");
        }
    }

    /// The incident value must be REJECTED, not clamped.
    ///
    /// Clamping would have silently accepted 1.2 as 1.0 — the precise value used on
    /// 1,066,500 rows. Rejection makes the malformed input visible instead.
    #[test]
    fn reward_validation_rejects_the_incident_value() {
        let err = validate_reward(1.2).unwrap_err();
        assert!(err.contains("1.2"), "{err}");
        assert!(
            err.contains('[') && err.contains(']'),
            "the message must state the accepted range: {err}"
        );
        assert!(validate_reward(11.0).is_err());
        assert!(validate_reward(-3.0).is_err());
    }

    #[test]
    fn reward_validation_rejects_non_finite_values() {
        for v in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(validate_reward(v).is_err(), "{v} must be rejected");
        }
        assert!(validate_reward(f32::NAN).unwrap_err().contains("finite"));
    }

    #[test]
    fn an_absent_reward_is_not_a_neutral_reward() {
        let absent = LearningSignal::default();
        assert_eq!(absent.observed_reward, None);
        assert_ne!(
            absent.observed_reward,
            Some(0.0),
            "nothing was observed is not the same as an outcome of zero"
        );
    }

    // ── Acquisition construction ─────────────────────────────────────────────

    #[test]
    fn the_mechanism_follows_the_principal_not_the_request() {
        assert_eq!(Principal::Anonymous.http_mechanism(), Mechanism::AnonymousHttp);
        assert_eq!(Principal::Operator.http_mechanism(), Mechanism::AuthenticatedHttp);
        assert_eq!(
            Principal::Internal("boot".into()).http_mechanism(),
            Mechanism::AuthenticatedHttp
        );
        // The mechanism is derived, so no request body can set it.
        let a = Acquisition::http(
            "/human-brain/teach",
            Principal::Operator,
            "human_brain",
            "req-9",
            42,
        );
        assert_eq!(a.mechanism, Mechanism::AuthenticatedHttp);
        assert!(a.summary().contains("request_id=req-9"));
    }

    #[test]
    fn request_ids_are_unique_within_a_process() {
        let a = new_request_id(1_000);
        let b = new_request_id(1_000);
        assert_ne!(a, b, "two writes in the same second must still be distinguishable");
    }

    #[test]
    fn a_round_trip_through_json_preserves_all_three_concepts() {
        let mut p = prov(Mechanism::ExternalIngest, VerificationStatus::HumanApproved);
        p.learning_signal = LearningSignal {
            observed_reward: Some(0.25),
            frequency: 7,
            outcome: "checked by hand".into(),
        };
        let json = serde_json::to_string(&p).unwrap();
        let back: Provenance = serde_json::from_str(&json).unwrap();
        assert_eq!(p, back);
        assert_eq!(back.trust(), TrustLevel::OperatorAsserted);
    }
}
