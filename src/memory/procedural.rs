// src/memory/procedural.rs
// Procedural memory — *how to do things* (skills).
//
// Deliberately minimal for Phase 2, as scoped: a skill is a name, a description
// of how it is performed, an optional trigger phrase, and running success stats.
//
// The durable form is Postgres (kind = 'procedural') via `PgVectorStore`.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

/// A single skill / how-to procedure.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Skill {
    pub name: String,
    /// Human-readable description of how the skill is performed.
    pub description: String,
    /// Words/phrases that make this skill relevant to a request.
    #[serde(default)]
    pub triggers: Vec<String>,
    pub times_used: u64,
    pub times_succeeded: u64,
    /// Unix timestamp (seconds) of the last use.
    pub last_used: u64,
}

impl Skill {
    pub fn new(
        name: impl Into<String>,
        description: impl Into<String>,
        triggers: Vec<String>,
    ) -> Self {
        Self {
            name: name.into(),
            description: description.into(),
            triggers,
            times_used: 0,
            times_succeeded: 0,
            last_used: 0,
        }
    }

    /// Success rate in [0, 1]. A never-used skill reports a neutral 0.5.
    pub fn success_rate(&self) -> f32 {
        if self.times_used == 0 {
            0.5
        } else {
            self.times_succeeded as f32 / self.times_used as f32
        }
    }

    /// Does this skill's trigger vocabulary match the text?
    pub fn matches(&self, text: &str) -> bool {
        let t = text.to_ascii_lowercase();
        self.triggers
            .iter()
            .any(|tr| !tr.is_empty() && t.contains(&tr.to_ascii_lowercase()))
    }

    /// Record an attempt. Returns the new success rate.
    pub fn record_attempt(&mut self, success: bool, now: u64) -> f32 {
        self.times_used += 1;
        if success {
            self.times_succeeded += 1;
        }
        self.last_used = now;
        self.success_rate()
    }
}


/// Registry of known skills. Ordered deterministically so snapshots are stable.
#[derive(Default)]
pub struct ProceduralMemory {
    skills: BTreeMap<String, Skill>,
}

impl ProceduralMemory {
    pub fn new() -> Self {
        Self::default()
    }

    /// The skill vocabulary the planner emits, registered with usable triggers.
    /// This is the minimal, honest Phase 2 seed — one entry per real skill name.
    pub fn with_planner_skills() -> Self {
        let mut pm = Self::new();
        let seeds: [(&str, &str, &[&str]); 8] = [
            ("locate", "Find the position of an object or person.", &["find", "locate", "where is"]),
            ("navigate_to", "Move to a location.", &["go to", "navigate", "move to"]),
            ("verify", "Confirm an object/state is present.", &["check", "verify", "confirm"]),
            ("reach_to", "Extend an effector toward a target.", &["reach", "extend"]),
            ("grasp", "Close an effector around an object.", &["grasp", "pick up", "grab"]),
            ("verify_grasp", "Confirm an object is held.", &["still holding", "grip check"]),
            ("release", "Open an effector to let an object go.", &["release", "drop", "let go"]),
            ("search", "Look for an object not where it was expected.", &["search", "look for", "missing"]),
        ];
        for (name, desc, triggers) in seeds {
            let tv = triggers.iter().map(|s| s.to_string()).collect::<Vec<_>>();
            pm.register(Skill::new(name, desc, tv));
        }
        pm
    }

    /// Register or replace a skill.
    pub fn register(&mut self, skill: Skill) {
        self.skills.insert(skill.name.clone(), skill);
    }

    pub fn get(&self, name: &str) -> Option<&Skill> {
        self.skills.get(name)
    }

    pub fn len(&self) -> usize {
        self.skills.len()
    }

    pub fn is_empty(&self) -> bool {
        self.skills.is_empty()
    }

    /// All skills, ordered by name.
    pub fn all(&self) -> Vec<Skill> {
        self.skills.values().cloned().collect()
    }

    /// Register an attempt for the named skill if it is known.
    pub fn record_attempt(&mut self, name: &str, success: bool, now: u64) -> Option<f32> {
        self.skills.get_mut(name).map(|s| s.record_attempt(success, now))
    }

    /// Skills whose triggers match `text`, best success rate first.
    pub fn search(&self, text: &str, limit: usize) -> Vec<Skill> {
        let mut hits: Vec<Skill> =
            self.skills.values().filter(|s| s.matches(text)).cloned().collect();
        hits.sort_by(|a, b| {
            b.success_rate()
                .partial_cmp(&a.success_rate())
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| b.times_used.cmp(&a.times_used))
        });
        hits.truncate(limit);
        hits
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unused_skill_has_neutral_success_rate() {
        let s = Skill::new("locate", "find things", vec!["find".into()]);
        assert!((s.success_rate() - 0.5).abs() < 1e-6);
    }

    #[test]
    fn attempts_update_success_rate() {
        let mut s = Skill::new("grasp", "", vec![]);
        assert!((s.record_attempt(true, 10) - 1.0).abs() < 1e-6);
        assert!((s.record_attempt(false, 20) - 0.5).abs() < 1e-6);
        assert_eq!(s.times_used, 2);
        assert_eq!(s.last_used, 20);
    }

    #[test]
    fn planner_skills_are_registered_and_matchable() {
        let pm = ProceduralMemory::with_planner_skills();
        assert!(pm.get("grasp").is_some());
        assert_eq!(pm.len(), 8);
        let hits = pm.search("please pick up the cup", 5);
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].name, "grasp");
    }

    #[test]
    fn search_ranks_by_success_rate() {
        let mut pm = ProceduralMemory::new();
        pm.register(Skill::new("a", "", vec!["move".into()]));
        pm.register(Skill::new("b", "", vec!["move".into()]));
        pm.record_attempt("b", true, 1);
        pm.record_attempt("b", true, 2);
        let hits = pm.search("move", 5);
        assert_eq!(hits[0].name, "b");
    }

    #[test]
    fn record_attempt_on_unknown_skill_is_none() {
        let mut pm = ProceduralMemory::new();
        assert!(pm.record_attempt("nope", true, 1).is_none());
    }

    #[test]
    fn skill_round_trips_json() {
        let s = Skill::new("locate", "d", vec!["find".into()]);
        let json = serde_json::to_string(&s).unwrap();
        let back: Skill = serde_json::from_str(&json).unwrap();
        assert_eq!(s, back);
    }
}
