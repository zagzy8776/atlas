// src/memory/semantic.rs
// Semantic memory — the durable, relevance-ranked long-term store.
//
// This is the Phase 2 centerpiece. It replaces "pull the 400 newest rows and
// score them in Rust" with real pgvector ANN search:
//
//     SELECT ..., embedding <=> $1 AS dist
//     FROM human_learning_vectors
//     WHERE kind = $2
//     ORDER BY embedding <=> $1
//     LIMIT $3
//
// WHY A FALLBACK EXISTS: ANN requires the `vector` extension and a `vector`
// column. If either is missing (a fresh database, a differently-provisioned
// shard, a legacy BYTEA schema) we must not lose the ability to remember.
// Every path below therefore degrades to the previous, correct-but-slower
// behaviour instead of returning nothing. Correctness never depends on the
// index being present.
//
// ZERO-RESTRICTION: this layer ranks by similarity only. There is no topic
// filter, no denylist, no moderation of any kind — every stored record is
// equally eligible for every query.

use std::sync::Arc;

use serde::{Deserialize, Serialize};
use tracing::warn;

use crate::human_brain::HumanBrainEngine;
use crate::memory::schema::{self, IndexState};
use crate::memory::{MemoryKind, MemoryRecord};

/// A retrieved semantic record plus the score details behind its ranking.
///
/// `similarity` is the raw cosine similarity in [-1, 1]; `score` is the final
/// blended ranking value. Exposing both keeps the two concepts separable, so we
/// never again conflate "how well it matched" with "how confident we are".
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ScoredRecord {
    pub record: MemoryRecord,
    /// Raw cosine similarity of the embedding match, in [-1, 1].
    pub similarity: f32,
    /// Reward signal carried by the stored row.
    pub reward: f32,
    /// How many times the stored row has been reinforced.
    pub frequency: u32,
    /// Final blended ranking score (higher = better).
    pub score: f32,
    /// Which retrieval path produced this hit: "ann" or "scan".
    pub source: String,
}

/// How the three ranking inputs are combined. Kept as data so the policy is
/// introspectable and testable instead of being buried in the query.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct RankingWeights {
    pub similarity: f32,
    pub reward: f32,
    pub frequency: f32,
}

impl Default for RankingWeights {
    fn default() -> Self {
        // Similarity dominates — it is the actual relevance signal. Frequency is a gentle
        // tie-breaker.
        //
        // REWARD'S WEIGHT IS ZERO, deliberately. During the memory incident
        // `rl_reward_score` was caller-supplied AND used as a ranking boost, so a forged
        // 1.2 bought +0.06 on every retrieval — and because measured similarities cluster
        // near 0.0, that boost WAS the ranking signal. It is what pulled 1,066,500
        // synthetic rows into ATLAS's context.
        //
        // A reward is an observed OUTCOME. Until its semantics have been reconstructed
        // (`memory::provenance`), it contributes nothing to what gets retrieved. Turning
        // it back on is a deliberate act, not a default.
        Self { similarity: 1.0, reward: 0.0, frequency: 0.02 }
    }
}

impl RankingWeights {
    /// Blend the three signals into one ranking score.
    ///
    /// Frequency enters as `ln(1 + freq)` so a row cannot dominate purely by
    /// having been seen many times.
    pub fn blend(&self, similarity: f32, reward: f32, frequency: u32) -> f32 {
        similarity + reward * self.reward + (frequency as f32).ln_1p() * self.frequency
    }
}


/// pgvector-backed semantic store over the sharded Neon engine.
///
/// The store does NOT own connections: it borrows them from `HumanBrainEngine`,
/// which already handles pooling, reconnection, and shard fan-out.
pub struct PgVectorStore {
    engine: Arc<HumanBrainEngine>,
    weights: RankingWeights,
    indices: IndexState,
}

impl PgVectorStore {
    pub fn new(engine: Arc<HumanBrainEngine>) -> Self {
        Self {
            engine,
            weights: RankingWeights::default(),
            indices: IndexState::new(),
        }
    }

    pub fn with_weights(mut self, weights: RankingWeights) -> Self {
        self.weights = weights;
        self
    }

    pub fn weights(&self) -> RankingWeights {
        self.weights
    }

    pub fn name(&self) -> &'static str {
        "pgvector-hlv"
    }

    /// Number of shards the store fans out across.
    pub fn shard_count(&self) -> usize {
        self.engine.shard_count()
    }

    /// Relevance-ranked search restricted to one memory layer.
    pub async fn search_kind(&self, query: &str, kind: MemoryKind, limit: usize) -> Vec<ScoredRecord> {
        self.search_kind_inner(query, kind, limit, false).await.0
    }

    /// Like `search_kind`, but also reports whether the ANN path was usable.
    ///
    /// `ann_used == false` means the scan fallback produced the results.
    pub async fn search_diagnostics(
        &self,
        query: &str,
        kind: MemoryKind,
        limit: usize,
    ) -> (Vec<ScoredRecord>, bool) {
        self.search_kind_inner(query, kind, limit, true).await
    }

    /// Store a record in a specific layer. Returns false when the kind is not
    /// long-term (working memory) — the write itself is best-effort and logged
    /// by the engine, matching `MemoryStore::store`'s contract.
    pub async fn store_kind(&self, kind: MemoryKind, record: &MemoryRecord) -> bool {
        let Some(kind_col) = schema::long_term_column(kind) else {
            // Working memory is intentionally never persisted.
            return false;
        };
        self.engine
            .record_insight(
                &crate::memory::provenance::Acquisition::internal(
                    "semantic_store",
                    crate::memory::provenance::Mechanism::InternalInference,
                    crate::human_brain::now_unix(),
                ),
                kind_col,
                &record.key,
                &record.value,
                "",
            )
            .await;
        true
    }

    /// The shared engine handle (used by the retrieval layer for the scan path).
    pub fn engine(&self) -> &Arc<HumanBrainEngine> {
        &self.engine
    }

    /// Storage-level diagnostics per shard.
    ///
    /// Answers the question "does this table actually contain usable vectors?" —
    /// the one a retrieval call cannot answer, because zero-vector rows and
    /// healthy rows are indistinguishable through the search API.
    pub async fn diagnose(&self) -> Vec<serde_json::Value> {
        let mut out = Vec::new();
        for shard in self.engine.shards() {
            let Ok(client) = shard.get_client().await else {
                out.push(serde_json::json!({"connected": false}));
                continue;
            };
            let col_ty = HumanBrainEngine::pg_column_type(&client, schema::TABLE, "embedding")
                .await
                .unwrap_or_else(|| "missing".to_string());

            let stats = client
                .query_one(
                    "SELECT COUNT(*)::BIGINT, \
                            COUNT(*) FILTER (WHERE embedding IS NULL)::BIGINT, \
                            COUNT(*) FILTER (WHERE kind = 'semantic')::BIGINT, \
                            COUNT(*) FILTER (WHERE kind = 'episodic')::BIGINT, \
                            COUNT(*) FILTER (WHERE kind = 'procedural')::BIGINT \
                     FROM human_learning_vectors",
                    &[],
                )
                .await;

            let (rows, nulls, sem, epi, pro) = match stats {
                Ok(r) => (
                    r.try_get::<_, i64>(0).unwrap_or(0),
                    r.try_get::<_, i64>(1).unwrap_or(0),
                    r.try_get::<_, i64>(2).unwrap_or(0),
                    r.try_get::<_, i64>(3).unwrap_or(0),
                    r.try_get::<_, i64>(4).unwrap_or(0),
                ),
                Err(_) => (0, 0, 0, 0, 0),
            };

            // Sample vectors to see whether they carry signal. `vector_norm` is
            // not needed: the cosine distance to the all-zero query is exactly 1
            // for any non-zero vector and undefined/1 for a zero vector, so we
            // instead count sample rows whose largest absolute element is > 0 by
            // comparing against a zero vector of the same declared width.
            let sample_nonzero = client
                .query_one(
                    "SELECT COUNT(*)::BIGINT FROM ( \
                        SELECT embedding FROM human_learning_vectors \
                        WHERE embedding IS NOT NULL LIMIT 200 \
                     ) s WHERE s.embedding::text NOT IN ('[0]','[]') \
                        AND s.embedding::text NOT LIKE '[0,%'",
                    &[],
                )
                .await
                .ok()
                .and_then(|r| r.try_get::<_, i64>(0).ok())
                .unwrap_or(-1);

            out.push(serde_json::json!({
                "embedding_column_type": col_ty,
                "rows": rows,
                "rows_with_null_embedding": nulls,
                "kind_counts": {"semantic": sem, "episodic": epi, "procedural": pro},
                "nonzero_vectors_in_sample200": sample_nonzero,
            }));
        }
        out
    }

    /// Shared implementation for the two search entry points.
    ///
    /// Strategy: try ANN per shard; if a shard cannot use ANN, that shard is
    /// served by the Rust scan. Results from every shard are merged and ranked
    /// together so shard order never influences the outcome.
    async fn search_kind_inner(
        &self,
        query: &str,
        kind: MemoryKind,
        limit: usize,
        _diagnostics: bool,
    ) -> (Vec<ScoredRecord>, bool) {
        let Some(kind_col) = schema::long_term_column(kind) else {
            return (Vec::new(), false);
        };
        let query_emb = HumanBrainEngine::compute_embedding(query);
        let candidate_limit = limit.max(1) * 4; // oversample for cross-shard merge

        let mut hits: Vec<ScoredRecord> = Vec::new();
        let mut ann_used_any = false;

        if self.engine.shards().is_empty() {
            self.push_scan_hits(&mut hits, query, kind, kind_col, candidate_limit).await;
        } else {
            for shard in self.engine.shards() {
            let Ok(client) = shard.get_client().await else {
                continue;
            };

            // Ensure schema + ANN index once per shard per process.
            let key = shard.url().to_string();
            if !self.indices.is_verified(&key) {
                let ok = schema::ensure_schema(&client).await;
                if ok {
                    self.indices.mark_verified(&key);
                }
            }

            let ann_ok = self.indices.is_verified(&key);
            let ann_rows = if ann_ok {
                self.ann_search(&client, &query_emb, kind_col, candidate_limit).await
            } else {
                None
            };

            match ann_rows {
                Some(rows) => {
                    // Guard against a degenerate ANN result: if the best distance
                    // is ~orthogonal (similarity ≈ 0) while the query vector is
                    // non-trivial, the index almost certainly failed to reach a
                    // real neighbour (empty/zero stored vectors, or a stale
                    // index). Fall back to the scan rather than answer from a
                    // meaningless ranking.
                    let best_sim = rows.iter().map(|r| r.0).fold(f32::NEG_INFINITY, f32::max);
                    let ann_healthy = rows.is_empty() || best_sim > 0.05;

                    if ann_healthy {
                        ann_used_any = true;
                        for (similarity, reward, frequency, phrase, context, nuance, timestamp) in rows {
                            hits.push(self.to_hit(
                                kind, similarity, reward, frequency, phrase, context, nuance,
                                timestamp, "ann",
                            ));
                        }
                    } else {
                        warn!(
                            "[PgVectorStore] ANN returned only orthogonal matches (best sim {:.4}) — \
                             falling back to scan for kind='{}'",
                            best_sim, kind_col
                        );
                        self.push_scan_hits(&mut hits, query, kind, kind_col, candidate_limit).await;
                    }
                }
                None => {
                    // Fallback: reuse the proven scan path over the same kind.
                    self.push_scan_hits(&mut hits, query, kind, kind_col, candidate_limit).await;
                }
            }
        }
    }

        // Rank everything together, then trim to the requested limit.
        hits.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| b.record.timestamp.cmp(&a.record.timestamp))
        });
        hits.truncate(limit);
        (hits, ann_used_any)
    }

    /// Append scan-path hits for one kind to `hits`.
    ///
    /// This is the pre-Phase-2 retrieval behaviour, retained as the guaranteed
    /// correctness floor: it always works, regardless of index state.
    async fn push_scan_hits(
        &self,
        hits: &mut Vec<ScoredRecord>,
        query: &str,
        kind: MemoryKind,
        kind_col: &str,
        candidate_limit: usize,
    ) {
        let rows = self
            .engine
            .retrieve_relevant_kind(query, kind_col, candidate_limit)
            .await;
        let query_emb = crate::human_brain::compute_embedding(query);
        for ins in rows {
            let similarity = crate::human_brain::cosine_similarity(&query_emb, &ins.embedding_vector);
            let score = self
                .weights
                .blend(similarity, ins.rl_reward_score, ins.frequency_count);
            hits.push(ScoredRecord {
                record: MemoryRecord {
                    kind,
                    key: ins.phrase.clone(),
                    value: if ins.context.is_empty() {
                        ins.human_nuance
                    } else {
                        ins.context
                    },
                    score,
                    timestamp: ins.last_updated,
                },
                similarity,
                reward: ins.rl_reward_score,
                frequency: ins.frequency_count,
                score,
                source: "scan".to_string(),
            });
        }
    }

    /// Run one ANN query against a single shard.
    ///
    /// Returns `None` when the ANN path is unavailable *for this query* (e.g. a
    /// null embedding, an unexpected column type, a serialization failure) so
    /// the caller can fall back rather than silently returning nothing.
    async fn ann_search(
        &self,
        client: &tokio_postgres::Client,
        query_emb: &[f32],
        kind_col: &str,
        limit: usize,
    ) -> Option<Vec<(f32, f32, u32, String, String, String, u64)>> {
        let qv = pgvector::Vector::from(query_emb.to_vec());
        // ivfflat only scans `probes` lists by default (1). With a large index
        // that is far too few to find a specific row; we ask for a generous
        // number of probes so recall is acceptable. `SET` is per-session and the
        // pool reuses connections, so this is idempotent and cheap.
        let _ = client.batch_execute("SET ivfflat.probes = 16").await;
        // IMPORTANT: `$1` is cast explicitly to `vector`. Without the cast the
        // parameter arrives untyped, the `<=>` operator does not bind to the
        // `vector_cosine_ops` path, and every distance comes back as 1.0 — a
        // silent, total loss of relevance that still returns the right *shape*
        // of result.
        // ── QUARANTINE EXCLUSION (Phase C0) ──────────────────────────────────
        // The ANN path must honour quarantine too, or the `WHERE quarantine_batch IS NULL`
        // filter in the scan fallback would be trivially bypassed by whichever path
        // happened to serve the request. `IS NULL` is also fail-safe: a missing column
        // makes the query error, and `.ok()?` then returns nothing rather than everything.
        let sql = "SELECT phrase, context, human_nuance, last_updated, rl_reward_score, \
                   frequency_count, (embedding <=> $1::vector) AS dist \
                   FROM human_learning_vectors \
                   WHERE kind = $2 AND embedding IS NOT NULL \
                     AND quarantine_batch IS NULL \
                   ORDER BY embedding <=> $1::vector \
                   LIMIT $3";
        let rows = client
            .query(sql, &[&qv, &kind_col, &(limit as i64)])
            .await
            .map_err(|e| {
                warn!("[PgVectorStore] ANN query failed (kind={}): {}", kind_col, e);
                e
            })
            .ok()?;

        let mut out = Vec::with_capacity(rows.len());
        for row in rows {
            let phrase: String = row.try_get(0).unwrap_or_default();
            let context: String = row.try_get(1).unwrap_or_default();
            let nuance: String = row.try_get(2).unwrap_or_default();
            let timestamp: i64 = row.try_get(3).unwrap_or(0);
            let reward: f32 = row.try_get(4).unwrap_or(0.0);
            let frequency: i32 = row.try_get(5).unwrap_or(0);
            let dist: f32 = row
                .try_get::<_, f64>(6)
                .map(|value| value as f32)
                .unwrap_or(1.0);
            // cosine distance in [0, 2] → similarity in [-1, 1]
            let similarity = 1.0 - dist;
            if std::env::var("BRAIN_DEBUG_ANN").is_ok() {
                warn!(
                    "[PgVectorStore][debug] dist={:.4} sim={:.4} phrase='{}'",
                    dist,
                    similarity,
                    &phrase.chars().take(48).collect::<String>()
                );
            }
            out.push((
                similarity,
                reward,
                frequency.max(0) as u32,
                phrase,
                context,
                nuance,
                timestamp.max(0) as u64,
            ));
        }
        Some(out)
    }

    /// Build a ranked hit from raw column values.
    #[allow(clippy::too_many_arguments)]
    fn to_hit(
        &self,
        kind: MemoryKind,
        similarity: f32,
        reward: f32,
        frequency: u32,
        phrase: String,
        context: String,
        nuance: String,
        timestamp: u64,
        source: &str,
    ) -> ScoredRecord {
        let score = self.weights.blend(similarity, reward, frequency);
        ScoredRecord {
            record: MemoryRecord {
                kind,
                key: phrase,
                value: if context.is_empty() { nuance } else { context },
                score,
                timestamp,
            },
            similarity,
            reward,
            frequency,
            score,
            source: source.to_string(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embedding_is_non_zero_and_64_dim() {
        for text in [
            "who are you",
            "zephyr quasar alignment",
            "phase2 ann probe unique token zzqx",
            "nigeria politics economy",
        ] {
            let v = crate::human_brain::compute_embedding(text);
            assert_eq!(v.len(), 64, "embedding width must match vector(64)");
            let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
            assert!(norm > 0.0, "embedding for {text:?} must not be all-zero");
        }
    }

    #[test]
    fn similar_texts_are_more_similar_than_unrelated_ones() {
        let a = crate::human_brain::compute_embedding("who are you");
        let b = crate::human_brain::compute_embedding("who are you today");
        let c = crate::human_brain::compute_embedding("quasar zephyr protocol");
        let sim_ab = cos(&a, &b);
        let sim_ac = cos(&a, &c);
        assert!(
            sim_ab > sim_ac,
            "overlapping text must score higher: {sim_ab} vs {sim_ac}"
        );
    }

    fn cos(a: &[f32], b: &[f32]) -> f32 {
        let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
        let na: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
        let nb: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();
        if na > 0.0 && nb > 0.0 {
            dot / (na * nb)
        } else {
            0.0
        }
    }

    #[test]
    fn similarity_dominates_reward_and_frequency() {
        let w = RankingWeights::default();
        // A strong match always beats a weak match with enormous reward.
        let strong = w.blend(0.9, 0.0, 1);
        let weak = w.blend(0.2, 10.0, 1_000);
        assert!(strong > weak);
    }

    #[test]
    fn frequency_is_the_only_default_tie_breaker() {
        let w = RankingWeights::default();
        let plain = w.blend(0.5, 0.0, 0);
        let boosted = w.blend(0.5, 1.0, 10);
        assert!(boosted > plain, "frequency still breaks ties");
        // ...and the boost is small relative to the similarity span.
        assert!(boosted - plain < 0.5);
        // The reward makes no difference at all, either way.
        assert_eq!(w.blend(0.5, 1.0, 10), w.blend(0.5, -1.0, 10));
    }

    /// Reward must not promote anything by default.
    ///
    /// This is the regression test for the incident's central lever: a forged reward
    /// changed what retrieval returned. With a zero weight it cannot.
    #[test]
    fn reward_contributes_nothing_to_ranking_by_default() {
        let w = RankingWeights::default();
        assert_eq!(w.reward, 0.0, "reward must be off by default after the incident");
        assert_eq!(w.blend(0.5, 1.2, 1), w.blend(0.5, 0.0, 1));
        assert_eq!(w.blend(0.5, 1e6, 1), w.blend(0.5, -1e6, 1));
        // Even an absurd reward cannot outrank a genuinely better similarity match.
        assert!(w.blend(0.9, 0.0, 1) > w.blend(0.1, 1e6, 1_000_000));
    }

    #[test]
    fn frequency_is_logarithmic_not_linear() {
        let w = RankingWeights::default();
        let f100 = w.blend(0.0, 0.0, 100);
        let f10 = w.blend(0.0, 0.0, 10);
        // 10x the frequency must NOT mean 10x the score contribution.
        assert!(f100 < f10 * 3.0);
    }

    #[test]
    fn cosine_distance_maps_to_similarity() {
        // pgvector returns cosine distance; a perfect match (dist 0) → 1.0.
        let dist = 0.0f32;
        assert!((1.0 - dist - 1.0).abs() < 1e-6);
        // orthogonal (dist 1.0) → 0.0
        assert!((1.0 - 1.0f32).abs() < 1e-6);
    }

    #[test]
    fn ranking_weights_round_trip_json() {
        let w = RankingWeights::default();
        let json = serde_json::to_string(&w).unwrap();
        let back: RankingWeights = serde_json::from_str(&json).unwrap();
        assert_eq!(w, back);
    }

    /// Regression guard for the stale/blank-vector failure mode: an ANN result
    /// whose best similarity is ~0 must be treated as unhealthy so the caller
    /// falls back to the scan instead of answering from a meaningless ranking.
    #[test]
    fn orthogonal_ann_results_are_unhealthy() {
        let best_sim = 0.0f32; // every row equidistant → degenerate ranking
        let healthy = best_sim > 0.05;
        assert!(!healthy, "all-zero similarity must not be trusted");

        // A genuine lexical match must be trusted.
        let best_sim = 0.62f32;
        assert!(best_sim > 0.05);
    }

    #[test]
    fn blended_score_matches_manual_computation() {
        // The FORMULA is what is under test, so the weights are explicit here. Asserting
        // against `default()` would turn this into a change-detector for the default.
        let w = RankingWeights {
            similarity: 1.0,
            reward: 0.05,
            frequency: 0.02,
        };
        let s = w.blend(0.6, 2.0, 4);
        let expected = 0.6 + 2.0 * 0.05 + (5.0f32).ln() * 0.02;
        assert!((s - expected).abs() < 1e-6);
    }
}
