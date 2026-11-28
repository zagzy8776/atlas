// src/world/mod.rs
// The world model: a decaying store of OBSERVED and INFERRED beliefs about the
// environment. It consumes STRUCTURED observations (never raw sensor bytes), so
// perception can be swapped without touching it.

pub mod belief;

#[allow(unused_imports)]
pub use belief::{Belief, Provenance};

use std::collections::BTreeMap;

use crate::perception::{ObsValue, Observation};

/// Default freshness half-life for world beliefs (6 hours).
pub const DEFAULT_HALF_LIFE_SECS: u64 = 6 * 3600;
const DEFAULT_MAX_BELIEFS: usize = 4096;

/// Beliefs about entities in the environment, with provenance and freshness.
#[derive(Clone)]
pub struct WorldModel {
    beliefs: BTreeMap<(String, String), Belief>,
    max_beliefs: usize,
    half_life_secs: u64,
}

impl Default for WorldModel {
    fn default() -> Self {
        Self::new()
    }
}

impl WorldModel {
    pub fn new() -> Self {
        Self {
            beliefs: BTreeMap::new(),
            max_beliefs: DEFAULT_MAX_BELIEFS,
            half_life_secs: DEFAULT_HALF_LIFE_SECS,
        }
    }

    pub fn with_half_life(mut self, secs: u64) -> Self {
        self.half_life_secs = secs;
        self
    }

    pub fn half_life_secs(&self) -> u64 {
        self.half_life_secs
    }

    pub fn len(&self) -> usize {
        self.beliefs.len()
    }

    pub fn is_empty(&self) -> bool {
        self.beliefs.is_empty()
    }

    /// Ingest a structured observation → the OBSERVED beliefs it created/updated.
    pub fn observe(&mut self, obs: &Observation) -> Vec<Belief> {
        let mut out = Vec::new();
        match &obs.value {
            ObsValue::Objects { detections } => {
                for d in detections {
                    out.push(self.upsert(Belief::observed(
                        d.label.clone(),
                        "present",
                        serde_json::json!(true),
                        d.confidence,
                        obs.source.clone(),
                        obs.timestamp,
                    )));
                }
                out.push(self.upsert(Belief::observed(
                    "scene",
                    "object_count",
                    serde_json::json!(detections.len()),
                    0.9,
                    obs.source.clone(),
                    obs.timestamp,
                )));
            }
            ObsValue::Speech { transcript, is_final } => {
                if !transcript.is_empty() {
                    out.push(self.upsert(Belief::observed(
                        obs.source.clone(),
                        "said",
                        serde_json::json!(transcript),
                        obs.confidence.max(0.5),
                        obs.source.clone(),
                        obs.timestamp,
                    )));
                    // Hearing speech is *evidence* that someone is present — an
                    // inference, not an observation. Provenance is recorded.
                    out.push(self.upsert(Belief::inferred(
                        "user",
                        "present",
                        serde_json::json!(is_final),
                        0.7,
                        "speech-inference",
                        obs.timestamp,
                    )));
                }
            }
            ObsValue::Reading { sensor, value, unit } => {
                out.push(self.upsert(Belief::observed(
                    sensor.clone(),
                    "value",
                    serde_json::json!({"value": value, "unit": unit}),
                    obs.confidence.max(0.5),
                    obs.source.clone(),
                    obs.timestamp,
                )));
            }
            ObsValue::Note { text } => {
                out.push(self.upsert(Belief::observed(
                    obs.source.clone(),
                    "noted",
                    serde_json::json!(text),
                    obs.confidence,
                    obs.source.clone(),
                    obs.timestamp,
                )));
            }
        }
        out
    }

    /// Record a derived, INFERRED belief explicitly.
    pub fn infer(
        &mut self,
        subject: impl Into<String>,
        predicate: impl Into<String>,
        value: serde_json::Value,
        confidence: f32,
        source: impl Into<String>,
        now: u64,
    ) -> Belief {
        self.upsert(Belief::inferred(subject, predicate, value, confidence, source, now))
    }

    fn upsert(&mut self, b: Belief) -> Belief {
        let key = (b.subject.clone(), b.predicate.clone());
        if let Some(existing) = self.beliefs.get_mut(&key) {
            let support = existing.support + 1;
            let mut merged = b;
            merged.support = support;
            *existing = merged.clone();
            return merged;
        }
        if self.beliefs.len() >= self.max_beliefs {
            self.evict_oldest();
        }
        self.beliefs.insert(key, b.clone());
        b
    }

    fn evict_oldest(&mut self) {
        if let Some(k) = self
            .beliefs
            .iter()
            .min_by_key(|(_, b)| b.updated_at)
            .map(|(k, _)| k.clone())
        {
            self.beliefs.remove(&k);
        }
    }

    pub fn get(&self, subject: &str, predicate: &str) -> Option<&Belief> {
        self.beliefs.get(&(subject.to_string(), predicate.to_string()))
    }

    /// All beliefs about a subject.
    pub fn about(&self, subject: &str) -> Vec<&Belief> {
        self.beliefs.values().filter(|b| b.subject == subject).collect()
    }

    /// Forget beliefs whose effective confidence has decayed below the floor.
    pub fn forget_stale(&mut self, now: u64, min_effective: f32) -> usize {
        let hl = self.half_life_secs;
        let before = self.beliefs.len();
        self.beliefs
            .retain(|_, b| b.effective_confidence(now, hl) >= min_effective);
        before - self.beliefs.len()
    }

    pub fn clear(&mut self) {
        self.beliefs.clear();
    }

    /// JSON snapshot with freshness + effective confidence applied.
    pub fn view(&self, now: u64) -> Vec<serde_json::Value> {
        let hl = self.half_life_secs;
        self.beliefs
            .values()
            .map(|b| {
                serde_json::json!({
                    "subject": b.subject,
                    "predicate": b.predicate,
                    "value": b.value,
                    "provenance": b.provenance.as_str(),
                    "confidence": b.confidence,
                    "freshness": b.freshness(now, hl),
                    "effective_confidence": b.effective_confidence(now, hl),
                    "source": b.source,
                    "support": b.support,
                    "age_secs": now.saturating_sub(b.updated_at),
                })
            })
            .collect()
    }

    /// One-line textual summary, highest effective confidence first.
    pub fn summary(&self, now: u64, top: usize) -> String {
        let hl = self.half_life_secs;
        let mut v: Vec<&Belief> = self.beliefs.values().collect();
        v.sort_by(|a, b| {
            b.effective_confidence(now, hl)
                .partial_cmp(&a.effective_confidence(now, hl))
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        v.into_iter()
            .take(top)
            .map(|b| {
                format!(
                    "{} {} = {} ({}, {:.2})",
                    b.subject,
                    b.predicate,
                    b.value,
                    b.provenance.as_str(),
                    b.effective_confidence(now, hl)
                )
            })
            .collect::<Vec<_>>()
            .join("; ")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::perception::{Detection, Modality};

    fn det(label: &str, conf: f32) -> Detection {
        Detection { label: label.into(), confidence: conf, bbox: None }
    }

    #[test]
    fn observing_creates_observed_beliefs() {
        let mut w = WorldModel::new();
        let obs = Observation::new(
            Modality::Vision,
            "cam",
            ObsValue::Objects { detections: vec![det("cup", 0.8), det("hand", 0.6)] },
            0.8,
            100,
        );
        let made = w.observe(&obs);
        assert!(made.len() >= 3); // cup, hand, scene.object_count
        let cup = w.get("cup", "present").unwrap();
        assert_eq!(cup.provenance, Provenance::Observed);
        assert_eq!(cup.value, serde_json::json!(true));
        assert_eq!(w.get("scene", "object_count").unwrap().value, serde_json::json!(2));
    }

    #[test]
    fn speech_creates_both_an_observation_and_an_inference() {
        let mut w = WorldModel::new();
        let obs = Observation::new(
            Modality::Audio,
            "mic",
            ObsValue::Speech { transcript: "bring me the cup".into(), is_final: true },
            0.9,
            200,
        );
        w.observe(&obs);
        assert_eq!(w.get("mic", "said").unwrap().provenance, Provenance::Observed);
        let inferred = w.get("user", "present").unwrap();
        assert_eq!(inferred.provenance, Provenance::Inferred);
        assert!(
            inferred.effective_confidence(200, 3600)
                < w.get("mic", "said").unwrap().effective_confidence(200, 3600)
        );
    }

    #[test]
    fn repeated_observations_accumulate_support() {
        let mut w = WorldModel::new();
        let obs = Observation::new(
            Modality::Vision,
            "cam",
            ObsValue::Objects { detections: vec![det("cup", 0.8)] },
            0.8,
            10,
        );
        w.observe(&obs);
        w.observe(&obs);
        w.observe(&obs);
        assert_eq!(w.get("cup", "present").unwrap().support, 3);
    }

    #[test]
    fn stale_beliefs_can_be_forgotten() {
        let mut w = WorldModel::new().with_half_life(100);
        let obs = Observation::new(
            Modality::Sensor,
            "thermo",
            ObsValue::Reading { sensor: "temperature".into(), value: 21.5, unit: "C".into() },
            0.9,
            0,
        );
        w.observe(&obs);
        assert_eq!(w.len(), 1);
        let forgotten = w.forget_stale(10_000, 0.05);
        assert_eq!(forgotten, 1);
        assert!(w.is_empty());
    }

    #[test]
    fn view_exposes_provenance_and_freshness() {
        let mut w = WorldModel::new().with_half_life(100);
        w.infer("room", "occupied", serde_json::json!(true), 0.9, "rule", 50);
        let v = w.view(150);
        assert_eq!(v.len(), 1);
        assert_eq!(v[0]["provenance"], "inferred");
        assert!((v[0]["freshness"].as_f64().unwrap() - 0.5).abs() < 0.01);
        assert!(v[0]["effective_confidence"].as_f64().unwrap() < 0.5);
    }

    #[test]
    fn summary_ranks_by_effective_confidence() {
        let mut w = WorldModel::new().with_half_life(0);
        w.infer("a", "p", serde_json::json!(1), 0.2, "r", 0);
        w.infer("b", "p", serde_json::json!(1), 0.9, "r", 0);
        let s = w.summary(0, 5);
        let first = s.split(';').next().unwrap();
        assert!(first.contains("b p"), "summary was {s}");
    }
}
