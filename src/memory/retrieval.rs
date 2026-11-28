// src/memory/retrieval.rs
// Unified retrieval across the memory layers.
//
// This is the one place where "how do we remember" is decided. `BrainEngine`
// and the HTTP layer both go through here, so the policy can be reasoned about
// and tested without touching the cognitive loop.
//
// DESIGN — the three Phase 2 problems, addressed in one type:
//   1. *Relevance, not recency.* Long-term hits come from pgvector ANN, ranked
//      by cosine similarity. Recency only breaks ties.
//   2. *Layer separation.* Working and episodic are read directly from their
//      bounded in-process buffers; semantic and procedural come from the store.
//   3. *Honest confidence.* The returned `retrieval_strength` is the raw
//      similarity of the best match — a retrieval artifact. It is deliberately
//      NOT called "confidence" and is never conflated with answer confidence.
//
// ZERO-RESTRICTION: ranking is by similarity alone. No content is filtered,
// refused, or moderated at any point.

use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::memory::episodic::EpisodicMemory;
use crate::memory::procedural::ProceduralMemory;
use crate::memory::semantic::{PgVectorStore, ScoredRecord};
use crate::memory::working::WorkingMemory;
use crate::memory::{MemoryKind, MemoryRecord};

/// How many candidates to request from each layer by default.
pub struct RetrievalPolicy {
    /// Hits to take from semantic (long-term facts).
    pub semantic_limit: usize,
    /// Hits to take from procedural (skills).
    pub procedural_limit: usize,
    /// Hits to take from episodic (recent events).
    pub episodic_limit: usize,
    /// Hits to take from working memory.
    pub working_limit: usize,
    /// Similarity floor for a semantic hit to count as a "strong" match.
    pub strong_similarity: f32,
}

impl Default for RetrievalPolicy {
    fn default() -> Self {
        Self {
            semantic_limit: 8,
            procedural_limit: 3,
            episodic_limit: 4,
            working_limit: 8,
            strong_similarity: 0.35,
        }
    }
}

/// The complete result of one retrieval pass.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RetrievalResult {
    /// Semantic hits, best first.
    pub semantic: Vec<ScoredRecord>,
    /// Procedural matches (trigger-based), best first.
    pub procedural: Vec<MemoryRecord>,
    /// Recent/relevant episodes, best first.
    pub episodic: Vec<MemoryRecord>,
    /// Working-memory slots, most salient first.
    pub working: Vec<MemoryRecord>,
    /// Similarity of the best semantic match, in [-1, 1]. This is a *retrieval
    /// strength*, not a probability and not answer confidence.
    pub retrieval_strength: f32,
    /// True when the ANN path served this pass.
    pub ann_used: bool,
}

impl RetrievalResult {
    /// Total records across every layer.
    pub fn total(&self) -> usize {
        self.semantic.len() + self.procedural.len() + self.episodic.len() + self.working.len()
    }

    /// Long-term (persisted) hits only — the ones that represent "memory".
    pub fn long_term(&self) -> usize {
        self.semantic.len() + self.procedural.len()
    }

    /// Whether retrieval produced anything the cognitive loop can answer from.
    pub fn has_memory(&self) -> bool {
        self.semantic.iter().any(|s| !s.record.key.trim().is_empty())
    }

    /// The single best record to answer from, if any.
    pub fn best(&self) -> Option<&MemoryRecord> {
        self.semantic.first().map(|s| &s.record)
    }

    /// Whether the best semantic match clears the strong-match floor.
    pub fn is_strong(&self, policy: &RetrievalPolicy) -> bool {
        self.retrieval_strength >= policy.strong_similarity
    }
}

/// Performs retrieval across all memory layers.
///
/// Holds an optional handle to the long-term store. The in-process buffers are
/// passed in by the caller (which already holds their mutexes) so retrieval
/// never holds a lock while awaiting the database, and so the function is
/// trivially testable without a live database.
pub struct MemoryRetriever {
    semantic: Option<Arc<PgVectorStore>>,
    policy: RetrievalPolicy,
}

impl MemoryRetriever {
    pub fn new(semantic: Option<Arc<PgVectorStore>>) -> Self {
        Self { semantic, policy: RetrievalPolicy::default() }
    }

    pub fn with_policy(mut self, policy: RetrievalPolicy) -> Self {
        self.policy = policy;
        self
    }

    pub fn policy(&self) -> &RetrievalPolicy {
        &self.policy
    }

    pub fn semantic_store(&self) -> Option<&Arc<PgVectorStore>> {
        self.semantic.as_ref()
    }

    /// Retrieve across every layer for `query`.
    pub async fn retrieve(
        &self,
        query: &str,
        working: &WorkingMemory,
        episodic: &EpisodicMemory,
        procedural: &ProceduralMemory,
    ) -> RetrievalResult {
        // ── Long-term: semantic (facts) via pgvector ANN ──────────────────────
        let mut ann_used = false;
        let semantic = match &self.semantic {
            Some(store) => {
                let (hits, ann) = store
                    .search_diagnostics(query, MemoryKind::Semantic, self.policy.semantic_limit)
                    .await;
                ann_used = ann;
                hits
            }
            None => Vec::new(),
        };
        let retrieval_strength = semantic.first().map(|s| s.similarity).unwrap_or(0.0);

        // ── In-process: procedural (skills) ───────────────────────────────────
        let procedural = procedural
            .search(query, self.policy.procedural_limit)
            .into_iter()
            .map(|s| MemoryRecord {
                kind: MemoryKind::Procedural,
                key: s.name.clone(),
                value: s.description.clone(),
                score: s.success_rate(),
                timestamp: s.last_used,
            })
            .collect();

        // ── In-process: episodic (recent events) ──────────────────────────────
        let episodic = episodic
            .search(query, self.policy.episodic_limit)
            .into_iter()
            .map(|e| MemoryRecord {
                kind: MemoryKind::Episodic,
                key: e.summary.clone(),
                value: e.detail.clone(),
                score: e.salience,
                timestamp: e.timestamp,
            })
            .collect();

        // ── In-process: working (currently active) ────────────────────────────
        let working = working
            .snapshot()
            .into_iter()
            .take(self.policy.working_limit)
            .map(|s| MemoryRecord {
                kind: MemoryKind::Working,
                key: s.key.clone(),
                value: s.value.clone(),
                score: s.salience,
                timestamp: 0,
            })
            .collect();

        RetrievalResult {
            semantic,
            procedural,
            episodic,
            working,
            retrieval_strength,
            ann_used,
        }
    }
}


#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    fn buffer_layers() -> (WorkingMemory, EpisodicMemory, ProceduralMemory) {
        let mut wm = WorkingMemory::new(8, Duration::from_secs(600));
        wm.put("turn:last_user", "where is the bottle", 0.95);
        let mut em = EpisodicMemory::default_config();
        em.record(crate::memory::episodic::Episode::new(
            "bottle was on the table",
            "seen at 10:00",
            100,
            0.8,
        ));
        let pm = ProceduralMemory::with_planner_skills();
        (wm, em, pm)
    }

    #[tokio::test]
    async fn retrieval_without_a_store_still_populates_in_process_layers() {
        let (wm, em, pm) = buffer_layers();
        let r = MemoryRetriever::new(None).retrieve("bottle", &wm, &em, &pm).await;
        assert!(r.semantic.is_empty());
        assert!(!r.ann_used);
        assert_eq!(r.working.len(), 1);
        assert_eq!(r.episodic.len(), 1);
        assert!(r.procedural.len() <= 3);
        assert_eq!(r.total(), r.working.len() + r.episodic.len() + r.procedural.len());
    }

    #[tokio::test]
    async fn retrieval_strength_is_zero_without_semantic_hits() {
        let (wm, em, pm) = buffer_layers();
        let r = MemoryRetriever::new(None).retrieve("anything", &wm, &em, &pm).await;
        assert!((r.retrieval_strength - 0.0).abs() < 1e-6);
        assert!(!r.has_memory());
        assert!(r.best().is_none());
    }

    #[tokio::test]
    async fn procedural_search_matches_skill_triggers() {
        let (wm, em, pm) = buffer_layers();
        let r = MemoryRetriever::new(None)
            .retrieve("please pick up the cup", &wm, &em, &pm)
            .await;
        assert_eq!(r.procedural.len(), 1);
        assert_eq!(r.procedural[0].key, "grasp");
        assert_eq!(r.procedural[0].kind, MemoryKind::Procedural);
    }

    #[tokio::test]
    async fn long_term_count_excludes_in_process_layers() {
        let (wm, em, pm) = buffer_layers();
        let r = MemoryRetriever::new(None).retrieve("bottle", &wm, &em, &pm).await;
        assert_eq!(r.long_term(), r.semantic.len() + r.procedural.len());
    }

    #[test]
    fn policy_limits_bound_every_layer() {
        let p = RetrievalPolicy::default();
        assert!(p.semantic_limit > 0 && p.episodic_limit > 0 && p.working_limit > 0);
        assert!(p.strong_similarity > 0.0 && p.strong_similarity < 1.0);
    }

    #[test]
    fn retrieval_result_round_trips_json() {
        let r = RetrievalResult {
            semantic: Vec::new(),
            procedural: Vec::new(),
            episodic: Vec::new(),
            working: Vec::new(),
            retrieval_strength: 0.42,
            ann_used: true,
        };
        let json = serde_json::to_string(&r).unwrap();
        let back: RetrievalResult = serde_json::from_str(&json).unwrap();
        assert!((back.retrieval_strength - 0.42).abs() < 1e-6);
        assert!(back.ann_used);
    }
}
