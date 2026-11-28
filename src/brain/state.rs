// src/brain/state.rs
// Structured, serializable brain state.
//
// This is the single source of truth about "what is the robot thinking right
// now". It is intentionally mostly flat and `Option`-heavy in Phase 1 so we can
// grow it without breaking the wire format. Everything here is data only —
// no behavior, no safety policy.

use serde::{Deserialize, Serialize};

/// Physical / embodied snapshot. Empty in software-only Phase 1 but present so
/// the schema does not churn when simulation and hardware arrive.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct BodyState {
    pub battery_percent: f32,
    pub location: String,
    /// Degrees. Meaningless until Phase 10 but part of the contract now.
    pub orientation_yaw: f32,
    /// Free-form per-joint / per-sensor health map.
    #[serde(default)]
    pub subsystem_health: std::collections::BTreeMap<String, String>,
}

impl Default for BodyState {
    fn default() -> Self {
        Self {
            battery_percent: 100.0,
            location: "unknown".to_string(),
            orientation_yaw: 0.0,
            subsystem_health: std::collections::BTreeMap::new(),
        }
    }
}

/// Environment snapshot: what we believe is around us.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Default)]
pub struct EnvironmentState {
    /// Detected objects, most-relevant first. Phase 4 replaces this with the
    /// full world model; the field name stays stable.
    #[serde(default)]
    pub detected_objects: Vec<String>,
    #[serde(default)]
    pub detected_people: Vec<String>,
    /// A compact, human-readable summary for logs and API responses.
    #[serde(default)]
    pub summary: String,
}

/// The complete cognitive state of the system.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct BrainState {
    /// Schema version so persisted/transported states can be migrated.
    pub version: u32,
    /// Unix timestamp (seconds) of the last update.
    pub current_time: u64,
    /// Stable identity string (personality layer owns the richer form later).
    pub robot_identity: String,
    pub body: BodyState,
    pub environment: EnvironmentState,
    /// Human-readable summary of the active goal, if any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub current_goal: Option<String>,
    /// Human-readable summary of the active task, if any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_task: Option<String>,
    /// What attention is currently focused on, if anything.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub attention_target: Option<String>,
    /// The skill currently executing, if any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_skill: Option<String>,
    /// Most recent events, newest last. Bounded by the brain engine.
    #[serde(default)]
    pub recent_events: Vec<String>,
    /// Overall confidence in the current state estimate, in [0, 1].
    ///
    /// This is a *recency* signal, not a count of events. It is reinforced when
    /// an observation arrives (weighted by that observation's salience) and
    /// decays with elapsed time, so a stale estimate reports low confidence.
    /// It never grows merely because observations happened.
    ///
    /// NOT the model's answer confidence: this field says how well-reinforced the
    /// state estimate is, and has nothing to do with any model output. See the
    /// naming warning on `LanguageModel::confidence` (`learning/model.rs`) for the
    /// three distinct quantities that share the word "confidence".
    pub confidence: f32,
    /// Unix timestamp (seconds) of the last confidence reinforcement.
    ///
    /// Added so confidence can decay between observations. Defaults to 0 for
    /// states serialized before this field existed.
    #[serde(default)]
    pub last_confidence_update: u64,
}

impl Default for BrainState {
    fn default() -> Self {
        Self {
            version: 1,
            current_time: 0,
            robot_identity: "Atlas Cognitive Core".to_string(),
            body: BodyState::default(),
            environment: EnvironmentState::default(),
            current_goal: None,
            active_task: None,
            attention_target: None,
            active_skill: None,
            recent_events: Vec::new(),
            confidence: 0.5,
            last_confidence_update: 0,
        }
    }
}

impl BrainState {
    /// Half-life (seconds) for state-estimate confidence decay.
    pub const CONFIDENCE_HALF_LIFE_SECS: f32 = 300.0;

    /// Reinforce the state-estimate confidence with an observation at
    /// `salience`, after accounting for time elapsed since the last update.
    ///
    /// Confidence moves *toward* `salience` by a fraction proportional to
    /// `salience` itself: `p += s * (s - p)`. A highly salient observation pulls
    /// hard; a barely salient one hardly moves it. The fixed point is `salience`,
    /// so repeated observations **converge** instead of climbing to 1.0 forever.
    /// A low-salience observation after a high confidence can also pull it down.
    pub fn reinforce_confidence(&mut self, salience: f32, now: u64) {
        let prior = self.decayed_confidence(now);
        let s = salience.clamp(0.0, 1.0);
        self.confidence = (prior + s * (s - prior)).clamp(0.0, 1.0);
        self.last_confidence_update = now;
    }

    /// The confidence value decayed to time `now`, without mutating the state.
    ///
    /// A state that has never been reinforced (`last_confidence_update == 0`)
    /// is returned unchanged — there is no timestamp to decay from.
    pub fn decayed_confidence(&self, now: u64) -> f32 {
        if self.last_confidence_update == 0 {
            return self.confidence;
        }
        let elapsed = now.saturating_sub(self.last_confidence_update) as f32;
        self.confidence
            * 0.5f32.powf(elapsed / Self::CONFIDENCE_HALF_LIFE_SECS)
    }

    /// Push an event, keeping the recent-events list bounded.
    pub fn push_event(&mut self, event: impl Into<String>, max: usize) {
        self.recent_events.push(event.into());
        if self.recent_events.len() > max {
            let overflow = self.recent_events.len() - max;
            self.recent_events.drain(0..overflow);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_state_round_trips_json() {
        let s = BrainState::default();
        let json = serde_json::to_string(&s).unwrap();
        let back: BrainState = serde_json::from_str(&json).unwrap();
        assert_eq!(s, back);
    }

    #[test]
    fn recent_events_are_bounded() {
        let mut s = BrainState::default();
        for i in 0..10 {
            s.push_event(format!("event {}", i), 3);
        }
        assert_eq!(s.recent_events.len(), 3);
        assert_eq!(s.recent_events[0], "event 7");
        assert_eq!(s.recent_events[2], "event 9");
    }

    #[test]
    fn optional_fields_are_skipped_when_none() {
        let s = BrainState::default();
        let json = serde_json::to_string(&s).unwrap();
        assert!(!json.contains("current_goal"));
        assert!(!json.contains("attention_target"));
    }

    #[test]
    fn confidence_converges_to_salience_not_to_one() {
        let mut s = BrainState::default();
        s.confidence = 0.0;
        // A single high-salience observation moves confidence sharply up, but it
        // must NOT jump to 1.0.
        s.reinforce_confidence(0.9, 1_000);
        assert!(s.confidence > 0.75 && s.confidence < 0.9, "got {}", s.confidence);
        // Repeated identical observations converge to the salience value (0.9),
        // instead of climbing to 1.0 the way a `+= 0.02` counter would.
        for _ in 0..50 {
            s.reinforce_confidence(0.9, 1_000);
        }
        assert!(
            (s.confidence - 0.9).abs() < 0.01,
            "expected convergence to salience 0.9, got {}",
            s.confidence
        );
    }

    #[test]
    fn low_salience_observation_can_pull_confidence_down() {
        let mut s = BrainState::default();
        s.confidence = 0.95;
        s.last_confidence_update = 1_000;
        // A weak observation should reduce an over-confident estimate.
        s.reinforce_confidence(0.2, 1_000);
        assert!(s.confidence < 0.95, "got {}", s.confidence);
    }

    #[test]
    fn low_salience_barely_moves_confidence() {
        let mut s = BrainState::default();
        s.confidence = 0.5;
        s.reinforce_confidence(0.0, 1_000);
        assert!((s.confidence - 0.5).abs() < 1e-6, "got {}", s.confidence);
    }

    #[test]
    fn confidence_decays_with_elapsed_time() {
        let mut s = BrainState::default();
        s.reinforce_confidence(1.0, 1_000);
        let fresh = s.decayed_confidence(1_000);
        // After exactly one half-life it should be roughly half.
        let one_half_life = s.decayed_confidence(1_000 + 300);
        assert!(
            (one_half_life - fresh * 0.5).abs() < 0.02,
            "expected ~{}, got {}",
            fresh * 0.5,
            one_half_life
        );
        // After many half-lives it approaches zero.
        assert!(s.decayed_confidence(1_000 + 3_000) < 0.01);
    }

    #[test]
    fn confidence_decay_is_identity_before_first_reinforcement() {
        let s = BrainState::default();
        assert_eq!(s.last_confidence_update, 0);
        assert_eq!(s.decayed_confidence(9_999_999), s.confidence);
    }

    #[test]
    fn state_without_last_confidence_update_deserializes() {
        // Backward compatibility with states persisted before this field existed.
        let json = r#"{"version":1,"current_time":0,"robot_identity":"x",
            "body":{"battery_percent":100.0,"location":"unknown","orientation_yaw":0.0,
            "subsystem_health":{}},
            "environment":{"detected_objects":[],"detected_people":[],"summary":""},
            "recent_events":[],"confidence":0.5}"#;
        let s: BrainState = serde_json::from_str(json).unwrap();
        assert_eq!(s.last_confidence_update, 0);
        assert!((s.confidence - 0.5).abs() < 1e-6);
    }
}
