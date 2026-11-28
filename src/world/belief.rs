// src/world/belief.rs
// Beliefs — the atoms of the world model.
//
// The crucial distinction (kept from the original architecture): a belief is
// either OBSERVED (came from perception/telemetry) or INFERRED (derived by the
// system). Inferred beliefs carry strictly less authority than observed ones at
// the same confidence, and every belief decays with age (freshness).

use serde::{Deserialize, Serialize};

/// Where a belief came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Provenance {
    /// Directly produced by perception / telemetry.
    Observed,
    /// Derived from other beliefs by the system.
    Inferred,
}

impl Provenance {
    pub fn as_str(self) -> &'static str {
        match self {
            Provenance::Observed => "observed",
            Provenance::Inferred => "inferred",
        }
    }
}

/// A single belief: `subject.predicate = value`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Belief {
    pub subject: String,
    pub predicate: String,
    pub value: serde_json::Value,
    pub provenance: Provenance,
    /// Confidence in 0..1 as stated by the source / inference rule.
    pub confidence: f32,
    /// Unix seconds when this belief was last updated.
    pub updated_at: u64,
    /// Which source produced it (model name, "user", inference rule name).
    pub source: String,
    /// How many observations have supported this belief.
    pub support: u32,
}

impl Belief {
    pub fn observed(
        subject: impl Into<String>,
        predicate: impl Into<String>,
        value: serde_json::Value,
        confidence: f32,
        source: impl Into<String>,
        now: u64,
    ) -> Self {
        Self {
            subject: subject.into(),
            predicate: predicate.into(),
            value,
            provenance: Provenance::Observed,
            confidence: confidence.clamp(0.0, 1.0),
            updated_at: now,
            source: source.into(),
            support: 1,
        }
    }

    pub fn inferred(
        subject: impl Into<String>,
        predicate: impl Into<String>,
        value: serde_json::Value,
        confidence: f32,
        source: impl Into<String>,
        now: u64,
    ) -> Self {
        Self {
            subject: subject.into(),
            predicate: predicate.into(),
            value,
            provenance: Provenance::Inferred,
            confidence: confidence.clamp(0.0, 1.0),
            updated_at: now,
            source: source.into(),
            support: 1,
        }
    }

    /// Exponential freshness in 0..1 (1.0 = just updated, →0 as it ages).
    pub fn freshness(&self, now: u64, half_life_secs: u64) -> f32 {
        if half_life_secs == 0 {
            return 1.0;
        }
        let age = now.saturating_sub(self.updated_at) as f32;
        0.5f32.powf(age / half_life_secs as f32)
    }

    /// How much this belief should actually be trusted right now.
    ///
    /// Observed and inferred beliefs are treated differently: an inferred belief
    /// is discounted, because it inherits the uncertainty of the rule that made
    /// it as well as that of its premises.
    pub fn effective_confidence(&self, now: u64, half_life_secs: u64) -> f32 {
        let decay = self.freshness(now, half_life_secs);
        let provenance_factor = match self.provenance {
            Provenance::Observed => 1.0,
            Provenance::Inferred => 0.85,
        };
        (self.confidence * decay * provenance_factor).clamp(0.0, 1.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inferred_beliefs_are_discounted_versus_observed() {
        let now = 1_000_000;
        let o = Belief::observed("cup", "present", serde_json::json!(true), 0.9, "cam", now);
        let i = Belief::inferred("cup", "present", serde_json::json!(true), 0.9, "rule", now);
        assert!(i.effective_confidence(now, 3600) < o.effective_confidence(now, 3600));
    }

    #[test]
    fn freshness_decays_by_half_life() {
        let half = 100u64;
        let b = Belief::observed("x", "y", serde_json::json!(1), 1.0, "s", 1000);
        assert!((b.freshness(1000, half) - 1.0).abs() < 1e-6);
        assert!((b.freshness(1100, half) - 0.5).abs() < 1e-3);
        assert!((b.freshness(1200, half) - 0.25).abs() < 1e-3);
        // zero half-life means "never decays"
        assert_eq!(b.freshness(9999, 0), 1.0);
    }

    #[test]
    fn belief_round_trips_json() {
        let b = Belief::observed("cup", "present", serde_json::json!({"a": 1}), 0.5, "cam", 7);
        let j = serde_json::to_string(&b).unwrap();
        let back: Belief = serde_json::from_str(&j).unwrap();
        assert_eq!(b, back);
        assert!(j.contains("\"provenance\":\"observed\""));
    }
}
