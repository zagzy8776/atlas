// src/memory/schema.rs
// Memory schema: how the long-term (Neon/Postgres) store is laid out, and the
// mapping between `MemoryKind` and its on-disk column value.
//
// DESIGN: the existing `human_learning_vectors` table is reused rather than
// replaced. All the rows the live system has already written stay valid and
// readable. Phase 2 adds:
//   * an explicit `kind` column (semantic | episodic | procedural) so the memory
//     layers are separated *at the database level*, not just in Rust, and
//   * a pgvector ANN index so retrieval is relevance-based instead of "scan the
//     400 newest rows".
//
// Everything here is idempotent: it is safe to run on every connection.

use std::collections::HashMap;
use std::sync::Mutex;

use tracing::{info, warn};

/// The Postgres column value for each memory kind.
///
/// `Working` never reaches long-term storage (it is bounded and in-process), so
/// it is deliberately absent from this mapping — `long_term_column` returns
/// `None` for it and callers must skip persistence.
pub fn long_term_column(kind: crate::memory::MemoryKind) -> Option<&'static str> {
    use crate::memory::MemoryKind::*;
    match kind {
        Working => None,
        Semantic => Some("semantic"),
        Episodic => Some("episodic"),
        Procedural => Some("procedural"),
    }
}

/// The default semantic category used when a caller does not supply one.
pub const DEFAULT_CATEGORY: &str = "semantic";

/// Name of the shared long-term memory table.
pub const TABLE: &str = "human_learning_vectors";

/// Whether the ANN index has been verified present for a given database URL.
///
/// Verifying an index is a catalog round-trip; doing it once per process (per
/// shard) keeps the retrieval hot path free of extra queries.
#[derive(Default)]
pub struct IndexState {
    verified: Mutex<HashMap<String, bool>>,
}

impl IndexState {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn is_verified(&self, key: &str) -> bool {
        self.verified
            .lock()
            .map(|m| *m.get(key).unwrap_or(&false))
            .unwrap_or(false)
    }

    pub fn mark_verified(&self, key: &str) {
        if let Ok(mut m) = self.verified.lock() {
            m.insert(key.to_string(), true);
        }
    }
}

/// Idempotently prepare the long-term memory schema on an open connection.
///
/// Steps (each best-effort and independently logged):
///   1. ensure `kind` column exists (defaults to 'semantic' for legacy rows),
///   2. ensure the trigram + kind + category indexes exist,
///   3. install a pgvector ANN index (ivfflat, falling back to hnsw) when the
///      extension and the `embedding` column allow it.
///
/// Returns `true` when a pgvector ANN index is available afterwards.
pub async fn ensure_schema(client: &tokio_postgres::Client) -> bool {
    // 1) `kind` column — additive, nullable-safe, backfilled to 'semantic'.
    let _ = client
        .execute(
            "ALTER TABLE human_learning_vectors \
             ADD COLUMN IF NOT EXISTS kind TEXT DEFAULT 'semantic'",
            &[],
        )
        .await;
    // Backfill any historical rows that predate the column.
    let _ = client
        .execute(
            "UPDATE human_learning_vectors SET kind = 'semantic' WHERE kind IS NULL",
            &[],
        )
        .await;

    // 1b) Phase B.8 quarantine metadata — THREE ADDITIVE, NULLABLE COLUMNS.
    //
    // No default and no backfill, so every existing row reads as NULL, which
    // `QuarantineState` interprets as "clear". The migration therefore MOVES NO DATA and
    // rewrites no row: it is pure schema addition. That is what makes B.8 metadata-only,
    // and it is why this loop deliberately does not UPDATE anything.
    //
    // Idempotent (`IF NOT EXISTS`), so it is safe on every connection like the rest of
    // this function. Column names and types come from a compile-time constant in our own
    // crate, never from a request, so the formatting below cannot carry injected SQL.
    for (column, ty) in crate::memory::quarantine::QUARANTINE_COLUMNS {
        let ddl =
            format!("ALTER TABLE human_learning_vectors ADD COLUMN IF NOT EXISTS {column} {ty}");
        if let Err(e) = client.execute(ddl.as_str(), &[]).await {
            warn!("[Schema] could not add quarantine column {column}: {e}");
        }
    }

    // 2) Plain B-tree indexes plus (optionally) a trigram index so the text
    //    fallback path is an index scan instead of a seqscan.
    for stmt in [
        "CREATE INDEX IF NOT EXISTS idx_hlv_kind ON human_learning_vectors(kind)",
        "CREATE INDEX IF NOT EXISTS idx_hlv_kind_updated \
         ON human_learning_vectors(kind, last_updated DESC)",
    ] {
        let _ = client.execute(stmt, &[]).await;
    }
    // pg_trgm is optional — if the extension is not installed, this fails
    // harmlessly and we keep the plain indexes.
    let trgm_ok = client
        .execute("CREATE EXTENSION IF NOT EXISTS pg_trgm", &[])
        .await
        .is_ok();
    if trgm_ok {
        let _ = client
            .execute(
                "CREATE INDEX IF NOT EXISTS idx_hlv_phrase_trgm \
                 ON human_learning_vectors USING gin (phrase gin_trgm_ops)",
                &[],
            )
            .await;
    }

    // 3) pgvector ANN index over a cosine opclass.
    let ext_ok = client
        .execute("CREATE EXTENSION IF NOT EXISTS vector", &[])
        .await
        .is_ok();
    if !ext_ok {
        warn!(
            "[MemorySchema] pgvector extension unavailable on this database — \
             ANN index skipped, retrieval will use the scan fallback"
        );
        return false;
    }

    // Detect the live embedding column type so we index the right thing.
    let col_ty = crate::human_brain::HumanBrainEngine::pg_column_type(client, TABLE, "embedding")
        .await
        .unwrap_or_default()
        .to_ascii_lowercase();

    if !col_ty.contains("vector") {
        warn!(
            "[MemorySchema] embedding column type is '{}' (not vector) — \
             ANN index skipped, retrieval will use the scan fallback",
            if col_ty.is_empty() { "unknown" } else { &col_ty }
        );
        return false;
    }

    // Prefer ivfflat: it is cheap to build and the table is large. `lists` must
    // scale with the row count — the pgvector rule of thumb is
    // `rows / 1000` for < 1M rows and `sqrt(rows)` above that. A too-small
    // `lists` makes each list enormous, which destroys recall and is the exact
    // failure mode we observed (every query returned the same handful of rows).
    let row_estimate: i64 = client
        .query_one(
            "SELECT GREATEST(COALESCE(reltuples, 0), 0)::BIGINT FROM pg_class \
             WHERE relname = 'human_learning_vectors'",
            &[],
        )
        .await
        .ok()
        .and_then(|r| r.try_get::<_, i64>(0).ok())
        .unwrap_or(0);
    let lists: i64 = if row_estimate > 1_000_000 {
        (row_estimate as f64).sqrt() as i64
    } else {
        (row_estimate / 1000).max(1)
    }
    .clamp(1, 32_768);

    // The index is created (or re-created) with a correctly scaled list count.
    // DROP first: `CREATE INDEX IF NOT EXISTS` would silently keep a stale
    // index built with a bad list count, which is indistinguishable from a
    // correct one at query time.
    let ivf = format!(
        "DROP INDEX IF EXISTS idx_hlv_embedding_ivf; \
         CREATE INDEX idx_hlv_embedding_ivf \
         ON human_learning_vectors USING ivfflat (embedding vector_cosine_ops) \
         WITH (lists = {lists})"
    );
    if client.batch_execute(&ivf).await.is_ok() {
        info!(
            "[MemorySchema] pgvector ivfflat ANN index ready (cosine, lists={}, ~{} rows)",
            lists, row_estimate
        );
        return true;
    }

    let hnsw = "CREATE INDEX IF NOT EXISTS idx_hlv_embedding_hnsw \
                ON human_learning_vectors USING hnsw (embedding vector_cosine_ops)";
    if client.execute(hnsw, &[]).await.is_ok() {
        info!("[MemorySchema] pgvector hnsw ANN index ready (cosine)");
        return true;
    }

    warn!(
        "[MemorySchema] could not build a pgvector ANN index — \
         retrieval will use the scan fallback (correct but slower)"
    );
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::MemoryKind;

    #[test]
    fn working_memory_is_never_persisted() {
        assert_eq!(long_term_column(MemoryKind::Working), None);
    }

    #[test]
    fn long_term_kinds_map_to_their_column_value() {
        assert_eq!(long_term_column(MemoryKind::Semantic), Some("semantic"));
        assert_eq!(long_term_column(MemoryKind::Episodic), Some("episodic"));
        assert_eq!(long_term_column(MemoryKind::Procedural), Some("procedural"));
    }

    #[test]
    fn index_state_starts_unverified_and_remembers() {
        let s = IndexState::new();
        assert!(!s.is_verified("shard-0"));
        s.mark_verified("shard-0");
        assert!(s.is_verified("shard-0"));
        // verification is per-shard, not global
        assert!(!s.is_verified("shard-1"));
    }
}
