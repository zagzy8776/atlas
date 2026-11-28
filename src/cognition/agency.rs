// src/cognition/agency.rs
// Agency: intrinsic goal generation + a self-driven tick loop.
//
// WHY THIS EXISTS
// ---------------
// Until now EVERY capability was triggered by an inbound HTTP request. Nothing
// self-started, so the system was an agent *framework*, not an agent. This
// module lets ATLAS choose its own actions from its own internal state, under an
// explicit budget, recording what it actually did.
//
// Design choices that keep this honest:
//   * `AgencyPolicy::decide` is a PURE function — no I/O — so the goal-selection
//     logic is fully testable.
//   * The loop takes the executor as a parameter, so the loop itself contains no
//     hidden network or model access.
//   * `Idle` is a real outcome, not a fake action. Doing nothing when there is
//     nothing to do is correct behaviour, not a failure.

use serde::{Deserialize, Serialize};

/// An intrinsic drive — a goal arising from internal state, not a request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Drive {
    /// Consolidate accumulated material into the model (learning).
    Consolidation,
    /// Reduce uncertainty by perceiving something not yet seen.
    Curiosity,
    /// Nothing worth doing right now.
    Idle,
}

/// What the agent chose to do this tick.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Action {
    Consolidate { reason: String },
    Perceive { url: String, reason: String },
    Idle { reason: String },
}

/// The agent's view of its own state.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct AgentState {
    /// Items observed but not yet consolidated into the model.
    pub pending_observations: usize,
    /// Documents available for training.
    pub documents_available: usize,
    /// Sources not yet perceived.
    pub unseen_sources: Vec<String>,
    /// Ticks executed so far.
    pub ticks: u64,
    /// Ticks that actually did something.
    pub productive_ticks: u64,
}

/// One tick's decision, action and outcome.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Tick {
    pub index: u64,
    pub drive: Drive,
    pub action: Action,
    /// Whether the action actually accomplished something.
    pub productive: bool,
    /// Outcome text, or the error string.
    pub outcome: String,
}

/// Policy parameters for intrinsic goal selection.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct AgencyPolicy {
    /// Consolidate once at least this many observations are pending.
    pub consolidate_threshold: usize,
    /// Minimum documents required before consolidation is worth attempting.
    pub min_documents: usize,
    /// Perceive at most once every N ticks (rate limit).
    pub perceive_every: u64,
}

impl Default for AgencyPolicy {
    fn default() -> Self {
        Self { consolidate_threshold: 4, min_documents: 1, perceive_every: 2 }
    }
}

/// The drive corresponding to an action.
pub fn drive_of(a: &Action) -> Drive {
    match a {
        Action::Consolidate { .. } => Drive::Consolidation,
        Action::Perceive { .. } => Drive::Curiosity,
        Action::Idle { .. } => Drive::Idle,
    }
}

impl AgencyPolicy {
    /// Decide what to do. PURE — no I/O, so it is fully testable.
    ///
    /// Priority order:
    ///   1. **Consolidation** — if enough unseen material has accumulated,
    ///      learning takes priority. This is the drive that improves the model.
    ///   2. **Curiosity** — otherwise, and only every `perceive_every` ticks, go
    ///      look at something new.
    ///   3. **Idle** — an honest no-op when there is genuinely nothing to do.
    pub fn decide(&self, st: &AgentState) -> Action {
        if st.pending_observations >= self.consolidate_threshold
            && st.documents_available >= self.min_documents
        {
            return Action::Consolidate {
                reason: format!(
                    "{} pending observation(s) and {} document(s) the model has not trained on",
                    st.pending_observations, st.documents_available
                ),
            };
        }
        let every = self.perceive_every.max(1);
        if !st.unseen_sources.is_empty() && st.ticks % every == 0 {
            return Action::Perceive {
                url: st.unseen_sources[0].clone(),
                reason: format!(
                    "{} unseen source(s); curiosity is due (tick {} % {})",
                    st.unseen_sources.len(),
                    st.ticks,
                    every
                ),
            };
        }
        Action::Idle {
            reason: format!(
                "nothing actionable: {} pending, {} document(s), {} unseen source(s)",
                st.pending_observations,
                st.documents_available,
                st.unseen_sources.len()
            ),
        }
    }
}

/// Run the agency loop for `ticks` iterations.
///
/// `exec` performs the chosen action and returns a human-readable outcome (or an
/// error). Injected so the loop is testable without network or model access.
///
/// Errors are RECORDED, never swallowed — a failed action shows up in the tick
/// log with `productive: false`.
pub fn run<F>(policy: &AgencyPolicy, st: &mut AgentState, ticks: u64, mut exec: F) -> Vec<Tick>
where
    F: FnMut(&Action) -> Result<String, String>,
{
    let mut log = Vec::with_capacity(ticks as usize);
    for _ in 0..ticks {
        let action = policy.decide(st);
        let drive = drive_of(&action);
        // Idle is an honest no-op, so it must never count as productive even
        // though its executor returns successfully.
        let is_idle = matches!(action, Action::Idle { .. });
        let (ok, outcome) = match exec(&action) {
            Ok(msg) => (true, msg),
            Err(e) => (false, e),
        };
        let productive = ok && !is_idle;
        st.ticks += 1;
        if productive {
            st.productive_ticks += 1;
        }
        log.push(Tick {
            index: st.ticks,
            drive,
            action,
            productive,
            outcome,
        });
    }
    log
}

#[cfg(test)]
mod tests {
    use super::*;

    fn state(pending: usize, docs: usize, sources: &[&str], ticks: u64) -> AgentState {
        AgentState {
            pending_observations: pending,
            documents_available: docs,
            unseen_sources: sources.iter().map(|s| s.to_string()).collect(),
            ticks,
            productive_ticks: 0,
        }
    }

    #[test]
    fn consolidation_outranks_curiosity_when_material_accumulates() {
        let p = AgencyPolicy::default();
        let st = state(10, 3, &["https://a.example"], 0);
        match p.decide(&st) {
            Action::Consolidate { reason } => assert!(reason.contains("10"), "{reason}"),
            other => panic!("expected consolidation, got {other:?}"),
        }
    }

    #[test]
    fn insufficient_material_does_not_consolidate() {
        let p = AgencyPolicy::default(); // threshold 4
        let st = state(1, 0, &[], 0);
        match p.decide(&st) {
            Action::Idle { .. } => {}
            other => panic!("expected idle, got {other:?}"),
        }
    }

    #[test]
    fn curiosity_fires_on_unseen_sources_and_is_rate_limited() {
        let p = AgencyPolicy { perceive_every: 2, ..Default::default() };
        assert!(
            matches!(p.decide(&state(0, 0, &["https://x.example"], 0)), Action::Perceive { .. }),
            "tick 0 should perceive"
        );
        assert!(
            matches!(p.decide(&state(0, 0, &["https://x.example"], 1)), Action::Idle { .. }),
            "tick 1 should be rate-limited"
        );
        assert!(
            matches!(p.decide(&state(0, 0, &["https://x.example"], 2)), Action::Perceive { .. }),
            "tick 2 should perceive again"
        );
    }

    #[test]
    fn idle_is_an_honest_no_op_with_a_reason() {
        let p = AgencyPolicy::default();
        match p.decide(&state(0, 0, &[], 0)) {
            Action::Idle { reason } => assert!(!reason.is_empty(), "idle must explain itself"),
            other => panic!("expected idle, got {other:?}"),
        }
    }

    /// AGENCY PROOF: the loop makes decisions and executes work with NO inbound
    /// HTTP request involved, and records every outcome.
    #[test]
    fn loop_runs_autonomously_and_records_outcomes() {
        let p = AgencyPolicy { perceive_every: 1, ..Default::default() };
        let mut st = state(0, 2, &["https://a.example", "https://b.example"], 0);

        let mut executed = 0usize;
        let log = run(&p, &mut st, 8, |action| {
            executed += 1;
            match action {
                Action::Consolidate { .. } => Ok("trained 1 batch".to_string()),
                Action::Perceive { url, .. } => Ok(format!("perceived {url}")),
                Action::Idle { .. } => Ok("no-op".to_string()),
            }
        });

        assert_eq!(executed, 8, "every tick must execute its chosen action");
        assert_eq!(log.len(), 8);
        assert_eq!(st.ticks, 8);
        // Perception happened with no inbound request.
        assert!(
            log.iter().any(|t| t.drive == Drive::Curiosity && t.productive),
            "no productive curiosity tick recorded"
        );
        assert!(
            log.iter().all(|t| !t.outcome.is_empty()),
            "every tick must record an outcome"
        );
    }

    #[test]
    fn failed_actions_are_recorded_not_swallowed() {
        let p = AgencyPolicy { perceive_every: 1, ..Default::default() };
        let mut st = state(0, 0, &["https://dead.example"], 0);
        let log = run(&p, &mut st, 1, |_| Err("connection refused".to_string()));
        assert_eq!(log.len(), 1);
        assert!(!log[0].productive, "a failed action must not count as productive");
        assert!(log[0].outcome.contains("connection refused"));
        assert_eq!(st.productive_ticks, 0, "failed ticks must not inflate the count");
    }

    #[test]
    fn consolidation_is_chosen_when_documents_exist() {
        let p = AgencyPolicy::default();
        let mut st = state(5, 1, &[], 0);
        let log = run(&p, &mut st, 1, |a| Ok(format!("{a:?}")));
        assert_eq!(log[0].drive, Drive::Consolidation);
    }

    #[test]
    fn idle_ticks_are_recorded_but_never_counted_as_productive() {
        let p = AgencyPolicy::default(); // no sources, no material ⇒ idle
        let mut st = state(0, 0, &[], 0);
        let log = run(&p, &mut st, 3, |_| Ok("nothing".to_string()));
        assert_eq!(log.len(), 3);
        assert!(log.iter().all(|t| t.drive == Drive::Idle));
        assert!(
            log.iter().all(|t| !t.productive),
            "an idle tick must never count as productive"
        );
        assert_eq!(st.productive_ticks, 0);
        assert_eq!(st.ticks, 3, "idle ticks still advance the clock");
    }

    #[test]
    fn drive_mapping_is_total() {
        assert_eq!(drive_of(&Action::Idle { reason: "x".into() }), Drive::Idle);
        assert_eq!(
            drive_of(&Action::Consolidate { reason: "x".into() }),
            Drive::Consolidation
        );
        assert_eq!(
            drive_of(&Action::Perceive { url: "u".into(), reason: "x".into() }),
            Drive::Curiosity
        );
    }
}
