// src/cognition/planning.rs
// Planner: transforms a Goal into an ordered list of executable steps.
//
// The planner never issues motor commands. It emits high-level *skill* names
// that the action layer will later dispatch. Phase 1 is a deterministic,
// template-based planner for the goal kinds the system actually supports.
// Unknown goals produce an empty plan (and the caller reports that honestly)
// rather than fabricating steps.

use crate::brain::goals::Goal;
use serde::{Deserialize, Serialize};

/// A single planned step. `skill` is a high-level skill name, never a motor op.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct PlanStep {
    pub index: usize,
    pub skill: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub arg: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected: Option<String>,
}

/// A plan: an ordered sequence of steps for a goal.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Plan {
    pub goal_id: u64,
    pub goal_kind: String,
    pub steps: Vec<PlanStep>,
}

impl Plan {
    pub fn is_empty(&self) -> bool {
        self.steps.is_empty()
    }
}

/// The planner. Stateless in Phase 1.
pub struct Planner;

impl Planner {
    pub fn new() -> Self {
        Self
    }

    /// Build a plan for a goal. Returns an empty plan for unsupported kinds.
    pub fn plan(&self, goal: &Goal) -> Plan {
        let steps = match goal.kind.as_str() {
            "retrieve_object" => Self::retrieve_object_plan(goal),
            _ => Vec::new(),
        };
        Plan {
            goal_id: goal.id,
            goal_kind: goal.kind.clone(),
            steps,
        }
    }

    fn retrieve_object_plan(goal: &Goal) -> Vec<PlanStep> {
        let target = goal.target.clone().unwrap_or_else(|| "object".to_string());
        let dest = goal
            .destination
            .clone()
            .unwrap_or_else(|| "user".to_string());
        let mut steps = Vec::new();
        let mut push = |skill: &str, arg: Option<String>, expected: Option<String>| {
            steps.push(PlanStep {
                index: steps.len(),
                skill: skill.to_string(),
                arg,
                expected,
            });
        };
        push("locate", Some(target.clone()), Some(format!("{} position known", target)));
        push("navigate_to", Some(format!("near {}", target)), Some(format!("within reach of {}", target)));
        push("verify", Some(target.clone()), Some(format!("{} present", target)));
        push("reach_to", Some(target.clone()), Some(format!("hand at {}", target)));
        push("grasp", Some(target.clone()), Some(format!("{} secured", target)));
        push("verify_grasp", Some(target.clone()), Some(format!("{} held", target)));
        push("navigate_to", Some(dest.clone()), Some(format!("near {}", dest)));
        push("release", Some(target.clone()), Some(format!("{} released", target)));
        push("verify", Some(dest.clone()), Some("destination reached".to_string()));
        steps
    }

    /// Re-plan after an observation contradicted an assumption.
    ///
    /// Example: expected "bottle present", observed "bottle missing" →
    /// insert a search step before continuing. Returns the adjusted plan.
    pub fn replan(&self, goal: &Goal, step_index: usize, contradiction: &str) -> Plan {
        let mut plan = self.plan(goal);
        if plan.is_empty() {
            return plan;
        }
        let search = PlanStep {
            index: step_index,
            skill: "search".to_string(),
            arg: goal.target.clone(),
            expected: Some(format!("recover from: {}", contradiction)),
        };
        let at = step_index.min(plan.steps.len());
        plan.steps.insert(at, search);
        // Re-index so indices stay contiguous.
        for (i, s) in plan.steps.iter_mut().enumerate() {
            s.index = i;
        }
        plan
    }
}

impl Default for Planner {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn goal() -> Goal {
        let mut g = Goal::new(1, "retrieve_object", 0);
        g.target = Some("bottle".to_string());
        g.destination = Some("user".to_string());
        g
    }

    #[test]
    fn retrieve_object_plan_is_ordered_and_skill_only() {
        let p = Planner::new().plan(&goal());
        assert!(!p.is_empty());
        assert_eq!(p.steps[0].skill, "locate");
        assert_eq!(p.steps[0].arg.as_deref(), Some("bottle"));
        // indices are contiguous
        for (i, s) in p.steps.iter().enumerate() {
            assert_eq!(s.index, i);
        }
        assert_eq!(p.steps.last().unwrap().skill, "verify");
    }

    #[test]
    fn unknown_goal_kind_yields_empty_plan() {
        let g = Goal::new(2, "do_backflip", 0);
        let p = Planner::new().plan(&g);
        assert!(p.is_empty());
    }

    #[test]
    fn replan_inserts_search_step_and_reindexes() {
        let g = goal();
        let p = Planner::new().replan(&g, 2, "bottle missing");
        assert_eq!(p.steps[2].skill, "search");
        assert_eq!(p.steps[2].arg.as_deref(), Some("bottle"));
        for (i, s) in p.steps.iter().enumerate() {
            assert_eq!(s.index, i);
        }
    }
}
