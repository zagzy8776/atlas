// src/brain/attention.rs
// Attention management.
//
// Attention decides what currently matters and therefore influences what
// perception reports, what memory gets retrieved, and what the planner focuses
// on. Phase 1 is a deterministic salience ranker — no learning, easy to test.

use serde::{Deserialize, Serialize};

/// A candidate for attention with a salience weight.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct AttentionCandidate {
    pub source: String,
    pub target: String,
    /// Caller-provided relevance weight in [0, 1].
    pub weight: f32,
}

/// The attention manager. Holds the current focus and a configurable bias map
/// so, e.g., user speech can outrank background sensor noise.
pub struct AttentionManager {
    focus: Option<String>,
    /// Per-source multiplier applied to candidate weights.
    bias: std::collections::BTreeMap<String, f32>,
}

impl AttentionManager {
    pub fn new() -> Self {
        let mut bias = std::collections::BTreeMap::new();
        // Sensible defaults from the architecture example: user speech first.
        bias.insert("speech".to_string(), 1.5);
        bias.insert("user".to_string(), 1.3);
        bias.insert("vision".to_string(), 1.0);
        bias.insert("sensor".to_string(), 0.8);
        Self { focus: None, bias }
    }

    /// Set a bias multiplier for a source.
    pub fn set_bias(&mut self, source: &str, multiplier: f32) {
        self.bias.insert(source.to_string(), multiplier.max(0.0));
    }

    /// Effective score for a candidate = weight * source bias.
    fn score(&self, c: &AttentionCandidate) -> f32 {
        let m = self.bias.get(&c.source).copied().unwrap_or(1.0);
        (c.weight * m).clamp(0.0, 1.0)
    }

    /// Choose the most salient candidate and set it as the focus.
    /// Ties are broken by source name for determinism.
    pub fn select(&mut self, candidates: &[AttentionCandidate]) -> Option<String> {
        let mut best: Option<(&AttentionCandidate, f32)> = None;
        for c in candidates {
            let s = self.score(c);
            match best {
                None => best = Some((c, s)),
                Some((bc, bs)) => {
                    if s > bs || (s == bs && c.source < bc.source) {
                        best = Some((c, s));
                    }
                }
            }
        }
        self.focus = best.map(|(c, _)| c.target.clone());
        self.focus.clone()
    }

    pub fn current_focus(&self) -> Option<&str> {
        self.focus.as_deref()
    }

    /// Drop the current focus.
    pub fn clear(&mut self) {
        self.focus = None;
    }
}

impl Default for AttentionManager {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn speech_outranks_equal_weight_sensor() {
        let mut am = AttentionManager::new();
        let cands = vec![
            AttentionCandidate { source: "sensor".into(), target: "battery".into(), weight: 0.8 },
            AttentionCandidate { source: "speech".into(), target: "bottle".into(), weight: 0.8 },
        ];
        assert_eq!(am.select(&cands).as_deref(), Some("bottle"));
    }

    #[test]
    fn ties_break_deterministically_by_source() {
        let mut am = AttentionManager::new();
        am.set_bias("a", 1.0);
        am.set_bias("b", 1.0);
        let cands = vec![
            AttentionCandidate { source: "b".into(), target: "tb".into(), weight: 0.5 },
            AttentionCandidate { source: "a".into(), target: "ta".into(), weight: 0.5 },
        ];
        assert_eq!(am.select(&cands).as_deref(), Some("ta"));
    }

    #[test]
    fn empty_candidates_clear_focus() {
        let mut am = AttentionManager::new();
        am.select(&[AttentionCandidate { source: "speech".into(), target: "x".into(), weight: 1.0 }]);
        assert_eq!(am.current_focus(), Some("x"));
        assert!(am.select(&[]).is_none());
        assert!(am.current_focus().is_none());
    }
}
