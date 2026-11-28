// src/brain/goals.rs
// Explicit goal representation with a lifecycle.

use serde::{Deserialize, Serialize};

/// Lifecycle state of a goal.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum GoalStatus {
    Created,
    Active,
    Paused,
    Completed,
    Failed,
    Cancelled,
}

impl GoalStatus {
    /// A goal is terminal when it can no longer be acted upon.
    pub fn is_terminal(self) -> bool {
        matches!(
            self,
            GoalStatus::Completed | GoalStatus::Failed | GoalStatus::Cancelled
        )
    }
}

/// A goal: what the system wants and under what constraints.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Goal {
    pub id: u64,
    /// e.g. "retrieve_object".
    pub kind: String,
    /// e.g. "bottle".
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target: Option<String>,
    /// e.g. "user".
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub destination: Option<String>,
    /// Human-readable constraints, e.g. "do not collide with obstacles".
    #[serde(default)]
    pub constraints: Vec<String>,
    pub status: GoalStatus,
    pub created_at: u64,
}

impl Goal {
    pub fn new(id: u64, kind: &str, created_at: u64) -> Self {
        Self {
            id,
            kind: kind.to_string(),
            target: None,
            destination: None,
            constraints: Vec::new(),
            status: GoalStatus::Created,
            created_at,
        }
    }

    /// Attempt a legal lifecycle transition. Returns true on success.
    ///
    /// Terminal goals cannot transition. `Completed`/`Failed`/`Cancelled` can
    /// only be reached from a non-terminal state.
    pub fn transition(&mut self, next: GoalStatus) -> bool {
        if self.status.is_terminal() {
            return false;
        }
        self.status = next;
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn goal_lifecycle_transitions() {
        let mut g = Goal::new(1, "retrieve_object", 100);
        assert_eq!(g.status, GoalStatus::Created);
        assert!(g.transition(GoalStatus::Active));
        assert!(g.transition(GoalStatus::Completed));
        assert_eq!(g.status, GoalStatus::Completed);
        // Terminal — no further transitions.
        assert!(!g.transition(GoalStatus::Active));
    }

    #[test]
    fn goal_serializes_with_lowercase_status() {
        let g = Goal::new(2, "find", 0);
        let json = serde_json::to_string(&g).unwrap();
        assert!(json.contains("\"created\""));
    }
}
