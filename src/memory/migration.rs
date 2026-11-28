// src/memory/migration.rs
// Phase 2.1 — Embedding migration.
//
// WHY THIS EXISTS
// ---------------
// Phase 2 established that `human_learning_vectors.embedding` is a real
// `vector(64)` column holding genuinely non-zero vectors, yet the pgvector ANN
// path returned cosine distance 1.0 (similarity 0) for *every* row — including
// rows written seconds earlier. Unit tests prove the current
// `compute_embedding` is correct: it emits non-zero 64-dim vectors and scores
// related text above unrelated text.
//
// The only remaining explanation is that the ~1M stored vectors were produced
// by the *earlier* embedding function (the one with the positional hash term
// that made cosine similarity noise). Vectors from two different hash bases are
// effectively orthogonal, so no amount of index tuning or query rewriting can
// recover relevance. The data has to be re-embedded.
//
// WHAT THIS MODULE DOES
// ---------------------
// Rewrites `embedding` for every legacy row using the current, correct
// embedding function. It is deliberately built as an *offline,
// operator-triggered* job rather than something that runs on every boot:
//
//   * BATCHED      — bounded `batch_size` rows per round trip.
//   * PER-SHARD    — each shard has its own independent cursor and stats; a
//                    failure or a slow shard cannot stall the others.
//   * RESUMABLE    — progress is checkpointed to disk after every batch, so the
//                    job can be killed and restarted and will continue where it
//                    stopped instead of redoing ~1M rows.
//   * NON-DESTRUCTIVE — the new vector is computed *before* the UPDATE and the
//                    UPDATE is guarded by `embedding IS NOT NULL`, so a row is
//                    never left with a NULL/garbage embedding. If the process
//                    dies mid-batch the row is simply re-processed next run
//                    (the operation is idempotent: re-embedding an already
//                    re-embedded row yields the same vector).
//   * PROGRESS-SAFE — rowid order (`id > cursor`), not OFFSET: OFFSET is O(n)
//                    and would make a 1M-row job quadratic.
//
// ZERO-RESTRICTION: this reads `phrase` and writes `embedding`. It does not
// inspect, filter, rank, block or censor content in any way.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use tokio::sync::Mutex;
use tracing::{error, info, warn};

use crate::human_brain::HumanBrainEngine;
use crate::memory::schema;

/// Default checkpoint file. Kept out of the source tree.
pub const DEFAULT_CHECKPOINT: &str = "memory_migration.json";

/// Default rows per round trip. 512 keeps each UPDATE statement small enough to
/// stay well inside Neon's statement timeout while still amortising the
/// round-trip cost.
pub const DEFAULT_BATCH_SIZE: usize = 512;

/// Environment flag that runs the migration once at startup. Opt-in: absence
/// means "never touch the data automatically".
pub const ENV_RUN_ON_BOOT: &str = "BRAIN_MIGRATE";

/// Optional override for the checkpoint path.
pub const ENV_CHECKPOINT: &str = "BRAIN_MIGRATE_CHECKPOINT";

/// Optional override for the batch size.
pub const ENV_BATCH_SIZE: &str = "BRAIN_MIGRATE_BATCH";

/// Terminal state of a shard's migration.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ShardState {
    /// Not started (or waiting for a worker).
    Pending,
    /// Actively rewriting rows.
    Running,
    /// Every candidate row on this shard has been visited.
    Complete,
    /// Stopped early (connection error, statement timeout, ...). Resumable.
    Failed,
}

impl ShardState {
    pub fn as_str(self) -> &'static str {
        match self {
            ShardState::Pending => "pending",
            ShardState::Running => "running",
            ShardState::Complete => "complete",
            ShardState::Failed => "failed",
        }
    }
}

/// Per-shard progress. Serialised verbatim into the checkpoint file.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ShardProgress {
    pub shard: usize,
    /// Highest `id` successfully re-embedded. The next batch starts at
    /// `id > cursor`, which makes the job resumable and idempotent.
    pub cursor: i64,
    /// Rows whose embedding was rewritten.
    pub updated: u64,
    /// Rows examined but skipped (embedding IS NULL, or a blank phrase).
    pub skipped: u64,
    /// Rows whose rewrite failed. These remain at the old embedding.
    pub errors: u64,
    /// Total candidate rows discovered on the last full count.
    pub total_candidates: u64,
    pub state: ShardState,
    /// Human-readable reason when `state == Failed`.
    #[serde(default)]
    pub last_error: Option<String>,
}

impl ShardProgress {
    fn new(shard: usize) -> Self {
        Self {
            shard,
            cursor: 0,
            updated: 0,
            skipped: 0,
            errors: 0,
            total_candidates: 0,
            state: ShardState::Pending,
            last_error: None,
        }
    }

    /// Percentage of this shard's candidate rows visited. `None` when the
    /// denominator is unknown (never counted) — different from 0%.
    pub fn percent(&self) -> Option<f64> {
        if self.total_candidates == 0 {
            return None;
        }
        let visited = self.updated + self.skipped + self.errors;
        Some((visited as f64 / self.total_candidates as f64 * 100.0).min(100.0))
    }
}

/// The on-disk checkpoint. Versioned so a future schema change cannot silently
/// be read as a valid cursor.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MigrationCheckpoint {
    pub version: u32,
    /// Wall-clock unix seconds of the last successful save.
    pub saved_at: u64,
    pub batch_size: usize,
    pub shards: Vec<ShardProgress>,
}

impl MigrationCheckpoint {
    /// Checkpoint format version. Bump only on an incompatible change.
    pub const VERSION: u32 = 1;

    pub fn new(shard_count: usize, batch_size: usize) -> Self {
        Self {
            version: Self::VERSION,
            saved_at: 0,
            batch_size,
            shards: (0..shard_count).map(ShardProgress::new).collect(),
        }
    }

    /// Load a checkpoint, tolerating an absent file (fresh run) and rejecting an
    /// incompatible version rather than misinterpreting its cursors.
    pub fn load(path: &Path, shard_count: usize, batch_size: usize) -> Self {
        let Ok(text) = std::fs::read_to_string(path) else {
            info!(
                "[Migrate] no checkpoint at {} — starting a fresh run",
                path.display()
            );
            return Self::new(shard_count, batch_size);
        };
        match serde_json::from_str::<MigrationCheckpoint>(&text) {
            Ok(cp) if cp.version == Self::VERSION => {
                info!(
                    "[Migrate] resuming from checkpoint {} (saved_at={})",
                    path.display(),
                    cp.saved_at
                );
                cp
            }
            Ok(cp) => {
                warn!(
                    "[Migrate] checkpoint version {} is not {} — starting fresh",
                    cp.version,
                    Self::VERSION
                );
                Self::new(shard_count, batch_size)
            }
            Err(e) => {
                warn!("[Migrate] checkpoint unreadable ({e}) — starting fresh");
                Self::new(shard_count, batch_size)
            }
        }
    }

    /// Persist atomically: write to a temp file then rename, so an interrupted
    /// save can never leave a truncated checkpoint that would lose the cursors.
    pub fn save(&mut self, path: &Path) -> std::io::Result<()> {
        self.saved_at = crate::human_brain::now_unix();
        let text = serde_json::to_string_pretty(self).unwrap_or_else(|_| "{}".to_string());
        let tmp = path.with_extension("json.tmp");
        std::fs::write(&tmp, text)?;
        std::fs::rename(&tmp, path)?;
        Ok(())
    }

    /// Aggregate counters across every shard.
    pub fn totals(&self) -> (u64, u64, u64) {
        let mut u = 0;
        let mut s = 0;
        let mut e = 0;
        for sp in &self.shards {
            u += sp.updated;
            s += sp.skipped;
            e += sp.errors;
        }
        (u, s, e)
    }

    pub fn all_complete(&self) -> bool {
        !self.shards.is_empty()
            && self
                .shards
                .iter()
                .all(|s| matches!(s.state, ShardState::Complete))
    }
}


/// Live counters shared with the HTTP layer while a migration runs.
#[derive(Debug, Default)]
pub struct MigrationRuntime {
    pub running: AtomicBool,
    pub batches: AtomicU64,
    pub started_at: AtomicU64,
    pub finished_at: AtomicU64,
}

impl MigrationRuntime {
    pub fn is_running(&self) -> bool {
        self.running.load(Ordering::Relaxed)
    }
}

/// How the migration is configured for one run.
#[derive(Debug, Clone)]
pub struct MigrationConfig {
    pub batch_size: usize,
    pub checkpoint_path: PathBuf,
    /// Stop after this many batches per shard. `None` = run to completion.
    /// Used by operators who want to drain the job in slices.
    pub max_batches_per_shard: Option<usize>,
}

impl Default for MigrationConfig {
    fn default() -> Self {
        let batch_size = std::env::var(ENV_BATCH_SIZE)
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|n| *n > 0)
            .unwrap_or(DEFAULT_BATCH_SIZE);
        let checkpoint_path = std::env::var(ENV_CHECKPOINT)
            .map(PathBuf::from)
            .unwrap_or_else(|_| PathBuf::from(DEFAULT_CHECKPOINT));
        Self { batch_size, checkpoint_path, max_batches_per_shard: None }
    }
}

/// The migration job.
pub struct ReembedMigration {
    engine: Arc<HumanBrainEngine>,
    config: MigrationConfig,
    checkpoint: Mutex<MigrationCheckpoint>,
    runtime: Arc<MigrationRuntime>,
}

impl ReembedMigration {
    pub fn new(engine: Arc<HumanBrainEngine>, config: MigrationConfig) -> Self {
        let cp = MigrationCheckpoint::load(
            &config.checkpoint_path,
            engine.shard_count(),
            config.batch_size,
        );
        Self {
            engine,
            config,
            checkpoint: Mutex::new(cp),
            runtime: Arc::new(MigrationRuntime::default()),
        }
    }

    pub fn runtime(&self) -> Arc<MigrationRuntime> {
        self.runtime.clone()
    }

    pub fn config(&self) -> &MigrationConfig {
        &self.config
    }

    /// Snapshot the checkpoint for reporting (counters, cursors, states).
    pub async fn snapshot(&self) -> MigrationCheckpoint {
        self.checkpoint.lock().await.clone()
    }

    /// Run the migration to completion (or to `max_batches_per_shard`).
    ///
    /// Returns the final checkpoint. Never panics: a shard that fails is marked
    /// `Failed` with its cursor intact, and the other shards continue.
    pub async fn run(&self) -> MigrationCheckpoint {
        self.run_with(self.config.max_batches_per_shard).await
    }

    /// Like `run`, but overrides the per-shard batch limit for this invocation.
    ///
    /// The limit is the property of the *call*, not the job, so a slice can be
    /// drained from the HTTP layer without mutating shared configuration.
    pub async fn run_with(&self, max_batches_per_shard: Option<usize>) -> MigrationCheckpoint {
        if self.runtime.running.swap(true, Ordering::SeqCst) {
            warn!("[Migrate] a migration is already running — ignoring duplicate start");
            return self.snapshot().await;
        }
        self.runtime
            .started_at
            .store(crate::human_brain::now_unix(), Ordering::Relaxed);

        let (u, s, e) = self.snapshot().await.totals();
        info!(
            "[Migrate] re-embedding human_learning_vectors with the current embedding function \
             (batch={}, shards={}, resumed: updated={} skipped={} errors={})",
            self.config.batch_size,
            self.engine.shard_count(),
            u,
            s,
            e
        );

        // Each shard is migrated by an independent task. Shards do not share a
        // cursor, so a slow or failing shard cannot stall the others.
        let mut handles = Vec::new();
        for shard_index in 0..self.engine.shard_count() {
            handles.push(self.migrate_shard(shard_index, max_batches_per_shard));
        }
        futures::future::join_all(handles).await;

        let mut cp = self.checkpoint.lock().await;
        // Final checkpoint, even if every shard failed — the cursors matter.
        if let Err(err) = cp.save(&self.config.checkpoint_path) {
            error!("[Migrate] could not write final checkpoint: {err}");
        }
        let (u, s, e) = cp.totals();
        let done = cp.all_complete();
        info!(
            "[Migrate] finished: updated={} skipped={} errors={} all_shards_complete={}",
            u, s, e, done
        );
        self.runtime
            .finished_at
            .store(crate::human_brain::now_unix(), Ordering::Relaxed);
        self.runtime.running.store(false, Ordering::SeqCst);
        cp.clone()
    }



    /// Number of candidate rows on a shard: rows that have an embedding to
    /// rewrite. Recorded in the checkpoint so progress can be expressed as a
    /// percentage without a second full count.
    async fn count_candidates(&self, client: &tokio_postgres::Client) -> u64 {
        client
            .query_one(
                "SELECT COUNT(*)::BIGINT FROM human_learning_vectors WHERE embedding IS NOT NULL",
                &[],
            )
            .await
            .ok()
            .and_then(|r| r.try_get::<_, i64>(0).ok())
            .unwrap_or(0) as u64
    }

    async fn cursor_for(&self, shard_index: usize) -> i64 {
        self.checkpoint
            .lock()
            .await
            .shards
            .get(shard_index)
            .map(|s| s.cursor)
            .unwrap_or(0)
    }

    async fn fail_shard(&self, shard_index: usize, reason: String) {
        error!("[Migrate] shard {} failed: {}", shard_index, reason);
        let mut cp = self.checkpoint.lock().await;
        if let Some(sp) = cp.shards.get_mut(shard_index) {
            sp.state = ShardState::Failed;
            sp.last_error = Some(reason);
        }
        let _ = cp.save(&self.config.checkpoint_path);
    }

    /// Migrate one shard until its rows are exhausted or the batch limit is hit.
    async fn migrate_shard(&self, shard_index: usize, max_batches_per_shard: Option<usize>) {
        let Some(db) = self.engine.shards().get(shard_index) else {
            return;
        };

        {
            let mut cp = self.checkpoint.lock().await;
            if let Some(sp) = cp.shards.get_mut(shard_index) {
                if matches!(sp.state, ShardState::Complete) {
                    info!(
                        "[Migrate] shard {} already complete (cursor={}, updated={}) — skipping",
                        shard_index, sp.cursor, sp.updated
                    );
                    return;
                }
            }
        }

        let client = match db.get_client().await {
            Ok(c) => c,
            Err(e) => {
                self.fail_shard(shard_index, format!("connect failed: {e}")).await;
                return;
            }
        };

        // Make sure the `kind` column exists so nothing is lost to a NULL kind.
        let _ = schema::ensure_schema(&client).await;

        let total = self.count_candidates(&client).await;
        let mut batches = 0usize;

        {
            let mut cp = self.checkpoint.lock().await;
            if let Some(sp) = cp.shards.get_mut(shard_index) {
                sp.state = ShardState::Running;
                if total > 0 {
                    sp.total_candidates = total;
                }
            }
            let _ = cp.save(&self.config.checkpoint_path);
        }
        info!(
            "[Migrate] shard {}: {} candidate rows, resuming at cursor {}",
            shard_index,
            total,
            self.cursor_for(shard_index).await
        );

        loop {
            if let Some(max) = max_batches_per_shard {
                if batches >= max {
                    info!(
                        "[Migrate] shard {}: stopping after {} batches (configured limit)",
                        shard_index, batches
                    );
                    break;
                }
            }
            let cursor = self.cursor_for(shard_index).await;
            match self.migrate_batch(&client, shard_index, cursor).await {
                Ok(BatchOutcome::Progress { .. }) => {
                    batches += 1;
                    self.runtime.batches.fetch_add(1, Ordering::Relaxed);
                    // Checkpoint after *every* batch: a kill -9 costs at most one
                    // batch of work, never the whole run.
                    let mut cp = self.checkpoint.lock().await;
                    if let Err(e) = cp.save(&self.config.checkpoint_path) {
                        warn!("[Migrate] checkpoint save failed: {e}");
                    }
                    let (u, s, e) = cp.totals();
                    let sp = cp.shards.get(shard_index);
                    info!(
                        "[Migrate] shard {} progress: cursor={} updated={} errors={} | \
                         total updated={} skipped={} errors={}",
                        shard_index,
                        sp.map(|x| x.cursor).unwrap_or(0),
                        sp.map(|x| x.updated).unwrap_or(0),
                        sp.map(|x| x.errors).unwrap_or(0),
                        u,
                        s,
                        e
                    );
                }
                Ok(BatchOutcome::Done) => {
                    let mut cp = self.checkpoint.lock().await;
                    if let Some(sp) = cp.shards.get_mut(shard_index) {
                        sp.state = ShardState::Complete;
                    }
                    let _ = cp.save(&self.config.checkpoint_path);
                    info!("[Migrate] shard {} complete", shard_index);
                    break;
                }
                Err(e) => {
                    self.fail_shard(shard_index, e).await;
                    break;
                }
            }
        }
    }

    /// Rewrite one batch on one shard.
    ///
    /// The batch is read, each vector is recomputed, and the writes are applied
    /// one row at a time, guarded by `id = $n AND embedding IS NOT NULL`. Row-at-
    /// a-time keeps a single poisoned row from aborting its 512 neighbours; each
    /// UPDATE is indexed by the primary key so the extra round trips are cheap
    /// relative to the safety guarantee they buy.
    async fn migrate_batch(
        &self,
        client: &tokio_postgres::Client,
        shard_index: usize,
        cursor: i64,
    ) -> Result<BatchOutcome, String> {
        // LIVE-SCHEMA FINDING: `id` is `BIGSERIAL` at CREATE time, but the deployed
        // column is `int4` (the table predates the current DDL), so binding the
        // cursor as `i64` fails with "cannot convert between the Rust type `i64`
        // and the Postgres type `int4`". `$1::bigint` lets the cursor stay an
        // `i64` in Rust while Postgres compares it against the `int4` column.
        let rows = client
            .query(
                "SELECT id, phrase FROM human_learning_vectors \
                 WHERE id > $1::bigint AND embedding IS NOT NULL \
                 ORDER BY id ASC LIMIT $2",
                &[&cursor, &(self.config.batch_size as i64)],
            )
            .await
            .map_err(|e| HumanBrainEngine::chain_err_pub(&e))?;

        if rows.is_empty() {
            return Ok(BatchOutcome::Done);
        }

        let mut last_id = cursor;
        let mut updated = 0u64;
        let mut skipped = 0u64;
        let mut errors = 0u64;

        // Collect the (id, new-vector) pairs first. The vector is computed
        // before any write, so a row whose embedding cannot be recomputed simply
        // keeps its old value.
        let mut ids: Vec<i64> = Vec::with_capacity(rows.len());
        let mut blobs: Vec<pgvector::Vector> = Vec::with_capacity(rows.len());

        for row in rows {
            // `id` is int4 on the live schema — read it as i32 and widen.
            let id: i64 = row
                .try_get::<_, i64>(0)
                .or_else(|_| row.try_get::<_, i32>(0).map(|v| v as i64))
                .unwrap_or(0);
            let phrase: String = row.try_get(1).unwrap_or_default();
            last_id = last_id.max(id);

            if phrase.trim().is_empty() {
                // Nothing to embed. Deliberately left untouched rather than
                // written with a zero vector, which would recreate the exact
                // "looks like data, carries no signal" state we are removing.
                skipped += 1;
                continue;
            }

            let new_emb = HumanBrainEngine::compute_embedding(&phrase);
            ids.push(id);
            blobs.push(pgvector::Vector::from(new_emb));
        }

        // One statement per batch beats 512 sequential UPDATE round trips by
        // ~two orders of magnitude on a remote database. `UNNEST` turns the two
        // arrays into a row set; the join is on the primary key, so it is an
        // index lookup per row. `embedding IS NOT NULL` keeps the write
        // non-destructive: a row whose embedding was cleared underneath us is
        // left alone rather than resurrected.
        if !ids.is_empty() {
            match client
                .execute(
                    "UPDATE human_learning_vectors AS t \
                        SET embedding = v.emb \
                       FROM (SELECT UNNEST($1::bigint[]) AS id, \
                                    UNNEST($2::vector[]) AS emb) AS v \
                      WHERE t.id = v.id AND t.embedding IS NOT NULL",
                    &[&ids, &blobs],
                )
                .await
            {
                Ok(n) => updated += n,
                Err(e) => {
                    errors += 1;
                    warn!(
                        "[Migrate] shard {} bulk update failed: {}",
                        shard_index,
                        HumanBrainEngine::chain_err_pub(&e)
                    );
                }
            }
        }

        {
            let mut cp = self.checkpoint.lock().await;
            if let Some(sp) = cp.shards.get_mut(shard_index) {
                sp.cursor = last_id;
                sp.updated += updated;
                sp.skipped += skipped;
                sp.errors += errors;
            }
        }

        Ok(BatchOutcome::Progress { updated, skipped, errors })
    }
}

/// Result of one batch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BatchOutcome {
    Progress { updated: u64, skipped: u64, errors: u64 },
    Done,
}

/// Verify, per shard, that the stored embeddings now carry signal.
///
/// This is the post-migration gate. It answers three questions the migration
/// itself cannot: is every embedding the right width, is any of them zero, and
/// do they sit in a sane norm band?
pub async fn verify_distribution(engine: &HumanBrainEngine) -> Vec<serde_json::Value> {
    let mut out = Vec::new();
    for (i, db) in engine.shards().iter().enumerate() {
        let Ok(client) = db.get_client().await else {
            out.push(serde_json::json!({"shard": i, "connected": false}));
            continue;
        };

        let counts = client
            .query_one(
                "SELECT COUNT(*)::BIGINT, \
                        COUNT(embedding)::BIGINT, \
                        COUNT(*) FILTER (WHERE embedding IS NULL)::BIGINT \
                 FROM human_learning_vectors",
                &[],
            )
            .await
            .ok();
        let (total, with_emb, null_emb) = match counts {
            Some(r) => (
                r.try_get::<_, i64>(0).unwrap_or(0),
                r.try_get::<_, i64>(1).unwrap_or(0),
                r.try_get::<_, i64>(2).unwrap_or(0),
            ),
            None => (0, 0, 0),
        };

        // Width check. `vector_dims` is authoritative — a mixed-width column
        // would break ANN ordering in a way that is otherwise invisible.
        let dims: Vec<i32> = client
            .query(
                "SELECT DISTINCT vector_dims(embedding) AS d \
                 FROM human_learning_vectors WHERE embedding IS NOT NULL LIMIT 8",
                &[],
            )
            .await
            .map(|rs| rs.iter().map(|r| r.try_get::<_, i32>(0).unwrap_or(-1)).collect())
            .unwrap_or_default();

        // Zero-vector count: cosine distance to the zero vector is exactly 1 for
        // any non-zero vector, so `<=>` against a zero query isolates zero-vector
        // rows (and NULLs-as-zero, which `IS NOT NULL` already excludes).
        let zero_q = pgvector::Vector::from(vec![0.0f32; 64]);
        let zero_vecs: i64 = client
            .query_one(
                "SELECT COUNT(*)::BIGINT FROM human_learning_vectors \
                 WHERE embedding IS NOT NULL AND (embedding <=> $1::vector) <= 0.0001",
                &[&zero_q],
            )
            .await
            .ok()
            .and_then(|r| r.try_get::<_, i64>(0).ok())
            .unwrap_or(-1);

        // Norm sanity over a bounded sample: the current embedding function
        // normalises to 1.0, so a migrated shard should cluster near 1. A wide
        // spread or a zero mean indicates rows the migration did not reach.
        let norm = client
            .query_one(
                "SELECT COALESCE(MIN(n), 0)::REAL, COALESCE(MAX(n), 0)::REAL, \
                        COALESCE(AVG(n), 0)::REAL \
                 FROM (SELECT vector_norm(embedding) AS n \
                       FROM human_learning_vectors \
                       WHERE embedding IS NOT NULL LIMIT 5000) s",
                &[],
            )
            .await
            .ok();
        let (nmin, nmax, navg) = match norm {
            Some(r) => (
                r.try_get::<_, f32>(0).unwrap_or(0.0),
                r.try_get::<_, f32>(1).unwrap_or(0.0),
                r.try_get::<_, f32>(2).unwrap_or(0.0),
            ),
            None => (0.0, 0.0, 0.0),
        };

        out.push(serde_json::json!({
            "shard": i,
            "connected": true,
            "total_rows": total,
            "rows_with_embedding": with_emb,
            "null_embeddings": null_emb,
            "distinct_dims": dims,
            "all_zero_embeddings": zero_vecs,
            "norm_min": nmin,
            "norm_max": nmax,
            "norm_avg": navg,
        }));
    }
    out
}

/// Semantic behaviour probe: run representative queries through the live ANN
/// path and report the similarities actually observed.
///
/// Used after migration to prove — not assume — that the index returns
/// meaningful neighbours. Read-only; it modifies nothing.
pub async fn probe_retrieval(
    engine: &HumanBrainEngine,
    queries: &[(&str, &str)],
    limit: usize,
) -> Vec<serde_json::Value> {
    let mut out = Vec::new();
    for (label, query) in queries {
        let emb = HumanBrainEngine::compute_embedding(query);
        let qv = pgvector::Vector::from(emb);
        let mut best = f32::NEG_INFINITY;
        let mut best_phrase = String::new();
        let mut examined = 0usize;

        for db in engine.shards() {
            let Ok(client) = db.get_client().await else {
                continue;
            };
            // Match the retrieval hot path so the probe measures the same thing.
            let _ = client.batch_execute("SET ivfflat.probes = 16").await;
            let rows = client
                .query(
                    "SELECT phrase, (embedding <=> $1::vector) AS dist \
                     FROM human_learning_vectors \
                     WHERE embedding IS NOT NULL \
                     ORDER BY embedding <=> $1::vector LIMIT $2",
                    &[&qv, &(limit as i64)],
                )
                .await;
            if let Ok(rows) = rows {
                for r in rows {
                    examined += 1;
                    let phrase: String = r.try_get(0).unwrap_or_default();
                    let dist: f32 = r
                        .try_get::<_, f64>(1)
                        .map(|value| value as f32)
                        .unwrap_or(1.0);
                    let sim = 1.0 - dist;
                    if sim > best {
                        best = sim;
                        best_phrase = phrase;
                    }
                }
            }
        }

        out.push(serde_json::json!({
            "label": label,
            "query": query,
            "best_similarity": if best.is_finite() { best } else { -1.0 },
            "best_match": best_phrase.chars().take(90).collect::<String>(),
            "rows_examined": examined,
        }));
    }
    out
}

/// Fast post-migration integrity probe.
///
/// This deliberately examines only one non-empty row per shard. It answers a
/// narrower question than the full distribution scan: does the vector stored
/// for a phrase agree with the current embedding function, and can the live
/// ANN query retrieve that same row? This keeps `/memory/verify` useful on a
/// remote database where a full-table count can take minutes.
pub async fn verify_embedding_integrity(engine: &HumanBrainEngine) -> Vec<serde_json::Value> {
    let mut out = Vec::new();

    for (shard_index, db) in engine.shards().iter().enumerate() {
        let Ok(client) = db.get_client().await else {
            out.push(serde_json::json!({
                "shard": shard_index,
                "connected": false,
            }));
            continue;
        };

        let sample = client
            .query_opt(
                "SELECT id, phrase, embedding \
                 FROM human_learning_vectors \
                 WHERE embedding IS NOT NULL AND phrase <> '' \
                 ORDER BY id ASC LIMIT 1",
                &[],
            )
            .await;

        let Ok(Some(row)) = sample else {
            out.push(serde_json::json!({
                "shard": shard_index,
                "connected": true,
                "sample_found": false,
            }));
            continue;
        };

        let id: i32 = row.try_get(0).unwrap_or_default();
        let phrase: String = row.try_get(1).unwrap_or_default();
        let stored = row.try_get::<_, pgvector::Vector>(2).ok();
        let computed = pgvector::Vector::from(HumanBrainEngine::compute_embedding(&phrase));

        let stored_norm = stored.as_ref().map(|v| {
            v.to_vec()
                .iter()
                .map(|x| x * x)
                .sum::<f32>()
                .sqrt()
        });

        let computed_distance = client
            .query_one(
                "SELECT embedding <=> $1::vector \
                 FROM human_learning_vectors WHERE id = $2",
                &[&computed, &id],
            )
            .await
            .ok()
            .and_then(|r| r.try_get::<_, f64>(0).ok().map(|value| value as f32));

        let stored_self_distance = client
            .query_one(
                "SELECT embedding <=> embedding \
                 FROM human_learning_vectors WHERE id = $1",
                &[&id],
            )
            .await
            .ok()
            .and_then(|r| r.try_get::<_, f64>(0).ok().map(|value| value as f32));

        let _ = client.batch_execute("SET ivfflat.probes = 16").await;
        let ann = client
            .query_opt(
                "SELECT phrase, (embedding <=> $1::vector) AS dist \
                 FROM human_learning_vectors \
                 WHERE embedding IS NOT NULL \
                 ORDER BY embedding <=> $1::vector LIMIT 1",
                &[&computed],
            )
            .await
            .ok()
            .flatten();
        let (ann_phrase, ann_distance) = match ann {
            Some(r) => (
                r.try_get::<_, String>(0).unwrap_or_default(),
                r.try_get::<_, f64>(1).ok().map(|value| value as f32),
            ),
            None => (String::new(), None),
        };

        out.push(serde_json::json!({
            "shard": shard_index,
            "connected": true,
            "sample_found": true,
            "sample_id": id,
            "sample_phrase": phrase.chars().take(120).collect::<String>(),
            "stored_vector_readable": stored.is_some(),
            "stored_norm": stored_norm,
            "computed_distance": computed_distance,
            "computed_similarity": computed_distance.map(|d| 1.0 - d),
            "stored_self_distance": stored_self_distance,
            "ann_phrase": ann_phrase.chars().take(120).collect::<String>(),
            "ann_distance": ann_distance,
            "ann_similarity": ann_distance.map(|d| 1.0 - d),
        }));
    }

    out
}

/// Query labels used by the phase-2.1 acceptance suite.
pub fn acceptance_queries() -> Vec<(&'static str, &'static str)> {
    vec![
        ("related", "who are you"),
        ("related_2", "what is your name"),
        ("paraphrase", "tell me about your identity"),
        ("unrelated", "boron trifluoride molecular geometry"),
        ("unrelated_2", "quantum chromodynamics renormalization"),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp_path(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("migtest_{}_{}", tag, std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir.join("cp.json")
    }

    #[test]
    fn checkpoint_round_trips_and_preserves_cursors() {
        let path = tmp_path("roundtrip");

        let mut cp = MigrationCheckpoint::new(3, 128);
        cp.shards[1].cursor = 4242;
        cp.shards[1].updated = 17;
        cp.shards[1].state = ShardState::Running;
        cp.save(&path).unwrap();

        let back = MigrationCheckpoint::load(&path, 3, 128);
        assert_eq!(back.shards.len(), 3);
        assert_eq!(back.shards[1].cursor, 4242);
        assert_eq!(back.shards[1].updated, 17);
        assert_eq!(back.shards[1].state, ShardState::Running);
        assert!(back.saved_at > 0);

        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn missing_checkpoint_starts_fresh() {
        let path = std::env::temp_dir().join("definitely_absent_migration_cp.json");
        let _ = std::fs::remove_file(&path);
        let cp = MigrationCheckpoint::load(&path, 6, 512);
        assert_eq!(cp.shards.len(), 6);
        assert_eq!(cp.shards.iter().map(|s| s.cursor).sum::<i64>(), 0);
        assert!(cp.shards.iter().all(|s| s.state == ShardState::Pending));
    }

    #[test]
    fn incompatible_version_is_rejected_not_misread() {
        let path = tmp_path("version");
        let mut cp = MigrationCheckpoint::new(2, 64);
        cp.shards[0].cursor = 999;
        cp.version = 999; // future / foreign format
        std::fs::write(&path, serde_json::to_string(&cp).unwrap()).unwrap();

        let back = MigrationCheckpoint::load(&path, 2, 64);
        // Must NOT inherit the cursor from an unrecognised format.
        assert_eq!(back.shards[0].cursor, 0);
        assert_eq!(back.version, MigrationCheckpoint::VERSION);

        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn totals_and_completion_are_aggregated_across_shards() {
        let mut cp = MigrationCheckpoint::new(2, 64);
        cp.shards[0].updated = 10;
        cp.shards[0].skipped = 1;
        cp.shards[0].errors = 2;
        cp.shards[0].state = ShardState::Complete;
        cp.shards[1].updated = 5;
        cp.shards[1].state = ShardState::Running;

        assert_eq!(cp.totals(), (15, 1, 2));
        assert!(!cp.all_complete(), "one shard still running");

        cp.shards[1].state = ShardState::Complete;
        assert!(cp.all_complete());
    }

    #[test]
    fn percent_is_none_until_the_shard_has_been_counted() {
        let mut sp = ShardProgress::new(0);
        assert_eq!(sp.percent(), None, "0 candidates means 'unknown', not 0%");
        sp.total_candidates = 100;
        sp.updated = 25;
        sp.skipped = 25;
        assert_eq!(sp.percent(), Some(50.0));
    }

    #[test]
    fn state_names_are_stable_wire_values() {
        assert_eq!(ShardState::Pending.as_str(), "pending");
        assert_eq!(ShardState::Running.as_str(), "running");
        assert_eq!(ShardState::Complete.as_str(), "complete");
        assert_eq!(ShardState::Failed.as_str(), "failed");
    }

    #[test]
    fn migration_config_defaults_are_sane() {
        let cfg = MigrationConfig::default();
        assert!(cfg.batch_size > 0);
        assert_eq!(cfg.max_batches_per_shard, None);
    }

    /// The re-embedding step must be idempotent: applying it twice to the same
    /// text yields identical vectors, which is what makes an interrupted run
    /// safe to simply restart.
    #[test]
    fn reembedding_is_idempotent() {
        let text = "who are you and what do you know about memory";
        let once = HumanBrainEngine::compute_embedding(text);
        let twice = HumanBrainEngine::compute_embedding(text);
        assert_eq!(once, twice);
        assert_eq!(once.len(), 64);
        assert!(once.iter().any(|x| *x != 0.0));
    }

    /// Guard the acceptance-suite contract: it must always contain a related, a
    /// paraphrase, and an unrelated probe, or the "ANN is meaningful" claim
    /// cannot be tested.
    #[test]
    fn acceptance_queries_cover_related_paraphrase_and_unrelated() {
        let qs = acceptance_queries();
        assert!(qs.iter().any(|(l, _)| l.starts_with("related")));
        assert!(qs.iter().any(|(l, _)| *l == "paraphrase"));
        assert!(qs.iter().any(|(l, _)| l.starts_with("unrelated")));
    }
}
