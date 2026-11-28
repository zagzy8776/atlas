// src/learning/experience.rs
// One action's outcome: what we intended, what we did, and what happened.
//
// NAMING — WHY THIS IS NO LONGER CALLED `Experience`
// -------------------------------------------------
// This type used to be `Experience`, which collided with `ExperienceRecord`
// (`learning/record.rs`) — a different thing at a different layer. One name for
// two concepts made every discussion of the learning path ambiguous:
//
//   * `ActionOutcome` (HERE) — one action's result, held in a bounded in-RAM
//     ring buffer inside `BrainEngine`. Cheap, volatile, not auditable, and
//     deliberately NOT training data.
//   * `ExperienceRecord` (`record.rs`) — the durable, provenance-carrying,
//     redacted, eligibility-checked episode that MAY become training data.
//
// Only `ExperienceRecord` can reach the replay buffer. This type never can, so
// the rename makes that guarantee visible at every call site.
//
// We do NOT do uncontrolled self-modification in production. An action's outcome
// informs memory, skill selection, planning and predictions — nothing more.

use serde::{Deserialize, Serialize};

/// One action's outcome — the atomic unit of the closed cognitive loop
/// think → act → observe → evaluate → learn → re-plan.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ActionOutcome {
    /// Serialized/summarized brain state before the action.
    pub state_before: String,
    /// The goal that was active (human-readable summary).
    pub goal: String,
    /// The action/skill that was attempted.
    pub action: String,
    /// Serialized/summarized brain state after the action.
    pub state_after: String,
    /// Outcome classification.
    pub result: Outcome,
    /// Optional human-readable failure reason.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub failure_reason: Option<String>,
    /// Unix timestamp (seconds).
    pub timestamp: u64,
}

/// Whether an action succeeded.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Outcome {
    Success,
    Failure,
}

impl ActionOutcome {
    pub fn new(
        state_before: impl Into<String>,
        goal: impl Into<String>,
        action: impl Into<String>,
        state_after: impl Into<String>,
        success: bool,
        failure_reason: Option<String>,
        timestamp: u64,
    ) -> Self {
        Self {
            state_before: state_before.into(),
            goal: goal.into(),
            action: action.into(),
            state_after: state_after.into(),
            result: if success { Outcome::Success } else { Outcome::Failure },
            failure_reason: if success { None } else { failure_reason },
            timestamp,
        }
    }

    pub fn is_success(&self) -> bool {
        matches!(self.result, Outcome::Success)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn action_outcome_success_clears_failure_reason() {
        let e = ActionOutcome::new("a", "goal", "act", "b", true, Some("ignored".into()), 1);
        assert!(e.is_success());
        assert!(e.failure_reason.is_none());
    }

    #[test]
    fn action_outcome_failure_keeps_reason() {
        let e = ActionOutcome::new("a", "goal", "act", "b", false, Some("slipped".into()), 2);
        assert!(!e.is_success());
        assert_eq!(e.failure_reason.as_deref(), Some("slipped"));
    }

    #[test]
    fn action_outcome_round_trips_json() {
        let e = ActionOutcome::new("a", "g", "act", "b", false, Some("x".into()), 7);
        let json = serde_json::to_string(&e).unwrap();
        let back: ActionOutcome = serde_json::from_str(&json).unwrap();
        assert_eq!(e, back);
    }
}
