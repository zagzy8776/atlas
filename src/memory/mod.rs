// src/memory/mod.rs
// Memory subsystem.
//
// Layered memory architecture (built incrementally):
//   Working → Episodic → Semantic → Procedural
//
// Phase 1 implements Working Memory plus a `MemoryStore` trait seam. The
// existing Neon/Postgres engine is adapted behind this trait (semantic-ish
// store) without changing its behavior.

pub mod episodic;
pub mod migration;
pub mod procedural;
pub mod provenance;
pub mod quarantine;
pub mod retrieval;
pub mod schema;
pub mod semantic;
pub mod working;

#[allow(unused_imports)]
pub use episodic::{Episode, EpisodicMemory};
#[allow(unused_imports)]
pub use migration::{
    ReembedMigration, MigrationConfig, MigrationCheckpoint, ShardState, ShardProgress,
};
#[allow(unused_imports)]
pub use procedural::{ProceduralMemory, Skill};
#[allow(unused_imports)]
pub use retrieval::{MemoryRetriever, RetrievalPolicy, RetrievalResult};
#[allow(unused_imports)]
pub use semantic::{PgVectorStore, RankingWeights, ScoredRecord};
#[allow(unused_imports)]
pub use working::WorkingMemory;

use serde::{Deserialize, Serialize};

/// The kind of memory a record belongs to.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum MemoryKind {
    /// Information currently relevant to the active task. Bounded, expires.
    Working,
    /// What happened, when, in what context, with what result.
    Episodic,
    /// Facts, concepts, relationships.
    Semantic,
    /// How to perform something (skills).
    Procedural,
}

impl MemoryKind {
    /// Stable lowercase name. Matches the serde representation.
    pub fn as_str(self) -> &'static str {
        match self {
            MemoryKind::Working => "working",
            MemoryKind::Episodic => "episodic",
            MemoryKind::Semantic => "semantic",
            MemoryKind::Procedural => "procedural",
        }
    }

    /// Parse a kind name, accepting the serde form.
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "working" => Some(MemoryKind::Working),
            "episodic" => Some(MemoryKind::Episodic),
            "semantic" => Some(MemoryKind::Semantic),
            "procedural" => Some(MemoryKind::Procedural),
            _ => None,
        }
    }

    /// Whether this kind is persisted to long-term storage.
    pub fn is_long_term(self) -> bool {
        !matches!(self, MemoryKind::Working)
    }
}

/// A memory record retrieved from any layer.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct MemoryRecord {
    pub kind: MemoryKind,
    pub key: String,
    pub value: String,
    /// Relevance score in [0, 1] assigned by the retrieval layer.
    pub score: f32,
    /// Unix timestamp (seconds) when this record was created/updated.
    pub timestamp: u64,
}

/// Read/write interface over long-term memory (Neon today, something else later).
///
/// Retrieval must be *relevance-based* rather than "latest N records", so the
/// query carries a `limit` and the implementation is expected to rank results.
pub trait MemoryStore: Send + Sync {
    fn name(&self) -> &'static str;

    /// Retrieve the most relevant records for a query.
    fn search(&self, query: &str, limit: usize) -> Vec<MemoryRecord>;

    /// Store a record. Returns false if the underlying store is unavailable.
    fn store(&self, record: &MemoryRecord) -> bool;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn memory_kind_serializes_lowercase() {
        let k = serde_json::to_string(&MemoryKind::Semantic).unwrap();
        assert_eq!(k, "\"semantic\"");
    }

    #[test]
    fn kind_round_trips_through_as_str_and_parse() {
        for k in [
            MemoryKind::Working,
            MemoryKind::Episodic,
            MemoryKind::Semantic,
            MemoryKind::Procedural,
        ] {
            assert_eq!(MemoryKind::parse(k.as_str()), Some(k));
            // as_str must agree with the serde wire form.
            let json = serde_json::to_string(&k).unwrap();
            assert_eq!(json, format!("\"{}\"", k.as_str()));
        }
    }

    #[test]
    fn parse_is_case_insensitive_and_trims() {
        assert_eq!(MemoryKind::parse("  SEMANTIC "), Some(MemoryKind::Semantic));
        assert_eq!(MemoryKind::parse("nonsense"), None);
    }

    #[test]
    fn only_working_memory_is_not_long_term() {
        assert!(!MemoryKind::Working.is_long_term());
        assert!(MemoryKind::Episodic.is_long_term());
        assert!(MemoryKind::Semantic.is_long_term());
        assert!(MemoryKind::Procedural.is_long_term());
    }

    #[test]
    fn memory_record_round_trips_json() {
        let r = MemoryRecord {
            kind: MemoryKind::Episodic,
            key: "k".into(),
            value: "v".into(),
            score: 0.5,
            timestamp: 42,
        };
        let json = serde_json::to_string(&r).unwrap();
        let back: MemoryRecord = serde_json::from_str(&json).unwrap();
        assert_eq!(r, back);
    }

    /// Phase 2 architecture guard: the four layers must remain distinct kinds
    /// with distinct persistence rules.
    #[test]
    fn four_layers_are_separated() {
        use crate::memory::schema::long_term_column;
        assert_eq!(long_term_column(MemoryKind::Working), None);
        assert_eq!(long_term_column(MemoryKind::Episodic), Some("episodic"));
        assert_eq!(long_term_column(MemoryKind::Semantic), Some("semantic"));
        assert_eq!(long_term_column(MemoryKind::Procedural), Some("procedural"));
    }
}
