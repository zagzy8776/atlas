use serde::{Deserialize, Serialize};
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tracing::{info, warn};
use tokio_postgres::Client;
use postgres_native_tls::MakeTlsConnector;
use native_tls::TlsConnector;
use futures::future::join_all;

use crate::neural_network::{TransformerConfig, TransformerWeights};
use crate::memory::provenance::{validate_reward, Acquisition, Mechanism, Provenance};
use crate::memory::quarantine::{
    QuarantineAudit, QuarantineDryRun, QuarantinePredicate, QuarantineState, QuarantineView,
    ShardQuarantineResult,
};

/// One `GROUP BY (reward, category, frequency)` bucket from a shard.
///
/// Deliberately a storage-layer type with no `learning` dependency: the storage layer
/// hands back raw counts, and the caller decides what they mean. See the note on
/// `scan_page` about keeping `learning` out of this module.
#[derive(Debug, Clone, PartialEq)]
pub struct RewardBucket {
    /// Kept as f64 so a shard's total does not lose precision before it is summed.
    pub reward: f64,
    pub category: String,
    pub frequency: u32,
    /// How many rows share this exact tuple.
    pub rows: i64,
}

// ── Ingestion boundary ───────────────────────────────────────────────────────

/// The environment variables holding the six shard URLs, in shard order.
///
/// Shard index is `byte-sum(phrase) % 6`, so the SET must be complete: a short list
/// would make `self.dbs[idx]` panic on a valid phrase.
pub const SHARD_ENV: [&str; 6] = [
    "NEON_DB_1",
    "NEON_DB_2",
    "NEON_DB_3",
    "NEON_DB_4",
    "NEON_DB_5",
    "NEON_DB_6",
];

/// Read the six shard URLs from the environment, as `(index, url)` pairs.
///
/// Credentials are deliberately NOT in source any more. Returns the pairs found and
/// the names of those missing, so the caller chooses how to fail instead of inheriting
/// a silent hardcoded default.
pub fn shard_urls_from_env() -> (Vec<(usize, String)>, Vec<&'static str>) {
    let mut present = Vec::new();
    let mut missing = Vec::new();
    for (index, name) in SHARD_ENV.iter().enumerate() {
        match std::env::var(name) {
            Ok(url) if !url.trim().is_empty() => present.push((index, url)),
            _ => missing.push(*name),
        }
    }
    (present, missing)
}

/// Whether ATLAS's memory substrate will accept writes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IngestionState {
    /// Writes are refused. Every writer returns before touching the database.
    Frozen,
    /// Writes proceed normally.
    Open,
}

impl IngestionState {
    pub fn as_str(self) -> &'static str {
        match self {
            IngestionState::Frozen => "frozen",
            IngestionState::Open => "open",
        }
    }
}

/// Process-wide switch over whether ATLAS accepts new memory.
///
/// WHY THIS EXISTS
/// ---------------
/// `human_learning_vectors` was found holding 1,066,500 rows written by an unidentified
/// ingestion mechanism, carrying a caller-controlled reward that both promoted them in
/// retrieval and made them immune to the storage GC (see `docs/MEMORY_INCIDENT.md`).
///
/// The first response to an ingestion-integrity incident is to stop accepting writes —
/// before classifying, before cleaning, and above all before deleting. Cleaning a table
/// while the writer is still live simply permits the contamination to return.
///
/// WHY IT IS CHECKED AT THE SUBSTRATE, NOT PER ROUTE
/// ------------------------------------------------
/// `record_insight` is the single funnel for every memory write in the process: the HTTP
/// handlers, `brain::store_kind`, the semantic layer, and the boot seed all reach the
/// database through it. Gating the funnel cannot be bypassed by a route someone forgot,
/// and a route added later is covered by default.
///
/// FAIL CLOSED. `Open` must be asked for explicitly.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IngestionGate {
    state: IngestionState,
    reason: String,
}

/// The reason reported when `ATLAS_INGESTION_REASON` is not set.
const DEFAULT_FREEZE_REASON: &str =
    "memory ingestion is suspended while a data-integrity incident on \
     human_learning_vectors is investigated";

/// The mapping from raw environment values to a gate.
///
/// Extracted so the FAIL-CLOSED contract is testable without mutating the process
/// environment (which would race with every other test in the binary).
pub fn gate_from(value: Option<&str>, reason: Option<String>) -> IngestionGate {
    let reason = reason
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| DEFAULT_FREEZE_REASON.to_string());
    match value {
        Some("open") => IngestionGate::open(),
        _ => IngestionGate::frozen(&reason),
    }
}

impl Default for IngestionGate {
    fn default() -> Self {
        Self::frozen(DEFAULT_FREEZE_REASON)
    }
}

impl IngestionGate {
    /// Read the gate from the environment.
    ///
    /// * `ATLAS_INGESTION=open`   → writes permitted
    /// * `ATLAS_INGESTION=frozen` → writes refused
    /// * anything else (including unset, or a typo) → **frozen**
    ///
    /// An unrecognised value fails closed rather than open. A misspelled `"opeen"` must
    /// not silently resume ingestion.
    pub fn from_env() -> Self {
        gate_from(
            std::env::var("ATLAS_INGESTION").ok().as_deref(),
            std::env::var("ATLAS_INGESTION_REASON").ok(),
        )
    }

    pub fn open() -> Self {
        Self {
            state: IngestionState::Open,
            reason: String::new(),
        }
    }

    pub fn frozen(reason: &str) -> Self {
        Self {
            state: IngestionState::Frozen,
            reason: reason.to_string(),
        }
    }

    pub fn state(&self) -> IngestionState {
        self.state
    }

    pub fn is_open(&self) -> bool {
        self.state == IngestionState::Open
    }

    pub fn reason(&self) -> &str {
        &self.reason
    }

    /// The message an HTTP caller receives when a write is refused.
    pub fn refusal_message(&self) -> String {
        format!(
            "ATLAS memory ingestion is temporarily disabled: {}. \
             No data was written. This is a deliberate maintenance boundary, not an \
             outage; the endpoint is intact and will resume once the ingestion path is \
             authenticated and provenance is recorded.",
            self.reason
        )
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LearnedInsight {
    pub category: String,
    pub phrase: String,
    pub context: String,
    pub human_nuance: String,
    pub frequency_count: u32,
    pub last_updated: u64,
    pub rl_reward_score: f32,
    pub embedding_vector: Vec<f32>,
}

/// 64-dimensional subword + char n-gram embedding (pure Rust, no external deps)
pub fn compute_embedding(text: &str) -> Vec<f32> {
    // Deterministic FNV-1a hash → stable across processes (the previous version
    // used `hash ^ (hash >> 16)` which is the identity for 16-bit values).
    fn fnv1a(s: &str) -> usize {
        let mut h: u64 = 0xcbf29ce484222325;
        for b in s.as_bytes() {
            h ^= *b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
        h as usize
    }

    const DIM: usize = 64;
    let mut vec = vec![0.0f32; DIM];
    let lower = text.to_lowercase();

    // ---- word bag: signed hashing (no word *position* in the hash). ---------
    // Previously the bucket depended on the word index, so identical words at
    // different positions landed in different buckets and cosine similarity was
    // essentially noise. Removing the positional term makes lexical overlap
    // dominate, which is what retrieval needs.
    let words: Vec<String> = lower
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .map(|w| w.to_string())
        .collect();

    let push = |v: &mut [f32], key: &str, weight: f32| {
        let h = fnv1a(key);
        let idx = h % DIM;
        let sign = if (h >> 63) & 1 == 0 { 1.0 } else { -1.0 };
        v[idx] += sign * weight;
    };

    for w in &words {
        push(&mut vec, w, 1.5);
        // char trigrams give subword robustness for names/typos.
        if w.chars().count() >= 3 {
            let cs: Vec<char> = w.chars().collect();
            for i in 0..cs.len() - 2 {
                let tg: String = cs[i..i + 3].iter().collect();
                push(&mut vec, &tg, 0.7);
            }
        }
    }

    // ---- word bigrams ------------------------------------------------------
    for pair in words.windows(2) {
        push(&mut vec, &format!("{}~{}", pair[0], pair[1]), 1.0);
    }

    let norm: f32 = vec.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > 0.0 {
        for val in vec.iter_mut() {
            *val /= norm;
        }
    }
    vec
}

pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    let mut dot = 0.0f32;
    let mut na = 0.0f32;
    let mut nb = 0.0f32;
    for i in 0..a.len() {
        dot += a[i] * b[i];
        na += a[i] * a[i];
        nb += b[i] * b[i];
    }
    let denom = na.sqrt() * nb.sqrt();
    if denom < 1e-8 {
        0.0
    } else {
        dot / denom
    }
}

fn get_db_index(phrase: &str) -> usize {
    let mut sum = 0usize;
    for b in phrase.as_bytes() {
        sum = sum.wrapping_add(*b as usize);
    }
    sum % 6
}

/// Which way `scan_page` walks a shard.
///
/// A closed enum rather than a string, so the ordering can never be supplied by a
/// caller and interpolated into SQL.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ScanOrder {
    /// Newest `last_updated` first. The historical default.
    ///
    /// NOTE, because it has already caused a wrong conclusion: every write path stamps
    /// `last_updated`, so this ordering makes any bounded scan return *the rows touched
    /// most recently* — which is a biased slice, not a sample. A 100,000-row scan of a
    /// 1,070,757-row table therefore describes the newest 9.3% and nothing else.
    #[default]
    Recent,
    /// Ascending primary key. Walks the table in insertion order instead, which is what
    /// lets a bounded scan reach populations the recency ordering cannot see.
    Id,
}

pub(crate) fn now_unix() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// A character-bounded preview.
///
/// Never byte-sliced: this text comes from live content and regularly contains multi-byte
/// characters, and `&s[..n]` panics when `n` lands mid-character — the same class of bug
/// that once panicked the RSS trimmer.
fn preview_text(s: &str, max: usize) -> String {
    if s.chars().count() <= max {
        s.to_string()
    } else {
        format!("{}…", s.chars().take(max).collect::<String>())
    }
}

/// Feeds the background ingest worker learns from.
///
/// CONFIGURATION, NOT SOURCE. This list used to be rewritten in the Dockerfile by `sed`
/// substituting text in `human_brain.rs`, so the deployed binary was not necessarily built
/// from the source that was reviewed. It now comes from the environment (Phase C0).
///
/// DEFAULTS TO EMPTY, and that is deliberate. This used to fall back to two hardcoded
/// news-site feed URLs, which meant *every* build of this engine reached out to
/// that one site on every boot whether or not the operator asked for it — a particular
/// website baked into the source of a general-purpose model. Ingestion is now strictly
/// opt-in: with no `ATLAS_INGEST_FEEDS`, nothing is ever fetched.
fn ingest_feeds() -> Vec<String> {
    std::env::var("ATLAS_INGEST_FEEDS")
        .ok()
        .map(|raw| {
            raw.split(',')
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect::<Vec<_>>()
        })
        .unwrap_or_default()
}

/// Seconds between background learning passes.
///
/// Also configuration, for the same reason. Floored at 30s so a typo cannot turn the
/// ingest loop into an unbounded write generator — which is the failure the original
/// Dockerfile `sed` existed to prevent.
fn ingest_interval_secs() -> u64 {
    std::env::var("ATLAS_INGEST_INTERVAL_SECS")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .filter(|v| *v >= 30)
        .unwrap_or(1800)
}

/// A memory row as read for offline forensics, WITH its quarantine state.
///
/// WHY THE STATE TRAVELS ALONGSIDE THE INSIGHT INSTEAD OF INSIDE IT
/// ---------------------------------------------------------------
/// `LearnedInsight` is the RETRIEVAL type, and retrieval never needs a quarantine field:
/// a quarantined row is excluded in SQL before an insight is ever constructed (see the
/// `quarantine_batch IS NULL` predicate in `retrieve_scored`). Forensics is the opposite
/// case — it must SEE the quarantined rows in order to report on them. Keeping the state
/// out of `LearnedInsight` therefore keeps the retrieval path free of a field that would
/// only ever be `Clear` there, and makes the distinction explicit at the type level.
pub struct ScannedRow {
    pub insight: LearnedInsight,
    pub quarantine: QuarantineState,
}

/// A shard result that failed before doing any work.
///
/// Recorded rather than defaulted: a failed shard must appear in the audit with its
/// error, so "0 rows quarantined" can never be mistaken for "the shard was clean".
fn failed_shard(name: String, error: String) -> ShardQuarantineResult {
    ShardQuarantineResult {
        shard: name,
        examined: 0,
        selected: 0,
        quarantined: 0,
        skipped_already_quarantined: 0,
        skipped_unknown_state: 0,
        errors: vec![error],
    }
}

pub struct NeonDbClient {
    url: String,
    client: Arc<tokio::sync::Mutex<Option<Arc<Client>>>>,
}

impl NeonDbClient {
    pub fn new(url: &str) -> Self {
        Self {
            url: url.to_string(),
            client: Arc::new(tokio::sync::Mutex::new(None)),
        }
    }

    /// The shard's connection URL. Used as a stable identity key for once-per-
    /// process schema/index verification. Never logged.
    pub fn url(&self) -> &str {
        &self.url
    }

    pub async fn get_client(&self) -> Result<Arc<Client>, String> {
        let mut client_lock = self.client.lock().await;
        if client_lock.is_none() {
            let client = self.connect().await?;
            *client_lock = Some(Arc::new(client));
        }
        let client = client_lock.as_ref().unwrap();
        if client.is_closed() {
            let client = self.connect().await?;
            *client_lock = Some(Arc::new(client));
        }
        Ok(client_lock.as_ref().unwrap().clone())
    }

    async fn connect(&self) -> Result<Client, String> {
        let config = self
            .url
            .parse::<tokio_postgres::Config>()
            .map_err(|e| e.to_string())?;

        let mut builder = TlsConnector::builder();
        builder.danger_accept_invalid_certs(true);
        let tls = MakeTlsConnector::new(builder.build().map_err(|e| e.to_string())?);
        let (client, connection) = tokio::time::timeout(
            Duration::from_millis(500),
            config.connect(tls)
        )
        .await
        .map_err(|_| "DB connection timed out (500ms)".to_string())?
        .map_err(|e| e.to_string())?;

        tokio::spawn(async move {
            if let Err(e) = connection.await {
                eprintln!("Postgres connection closed: {}", e);
            }
        });

        // Ensure table exists (BYTEA for embedding = maximum compatibility)
        let _ = client
            .execute(
                r#"
                CREATE TABLE IF NOT EXISTS human_learning_vectors (
                    id BIGSERIAL PRIMARY KEY,
                    category TEXT NOT NULL,
                    phrase TEXT NOT NULL,
                    context TEXT DEFAULT '',
                    human_nuance TEXT DEFAULT '',
                    frequency_count INTEGER DEFAULT 1,
                    last_updated BIGINT NOT NULL,
                    rl_reward_score REAL DEFAULT 0.0,
                    embedding BYTEA
                )
                "#,
                &[],
            )
            .await;

        let _ = client
            .execute(
                "CREATE INDEX IF NOT EXISTS idx_hlv_category ON human_learning_vectors(category)",
                &[],
            )
            .await;
        let _ = client
            .execute(
                "CREATE INDEX IF NOT EXISTS idx_hlv_updated ON human_learning_vectors(last_updated DESC)",
                &[],
            )
            .await;

        Ok(client)
    }
}

pub struct HumanBrainEngine {
    dbs: Vec<NeonDbClient>,
    transformer: Arc<tokio::sync::Mutex<TransformerWeights>>,
    /// Whether this engine will accept new memory. See `IngestionGate`.
    ingestion: IngestionGate,
    local_insights: Arc<tokio::sync::Mutex<Vec<LearnedInsight>>>,
    /// Where local-mode insights are persisted. A field (not a literal) so tests
    /// can point at a temp file instead of clobbering the operator's real memory.
    local_memory_path: String,
}

/// The file local-mode insight memory is persisted to.
pub const LOCAL_MEMORY_FILE: &str = "atlas_local_memory.json";

impl HumanBrainEngine {
    /// Build the engine from the environment.
    ///
    /// Returns `Err` when the shard set is incomplete. That is deliberate: the shard
    /// index is `byte-sum(phrase) % 6`, so a partial set would PANIC on a valid phrase
    /// rather than merely degrade, and a memory engine with no memory is not a
    /// configuration to fall silently into.
    ///
    /// Credentials come from `NEON_DB_1`..`NEON_DB_6` (see `SHARD_ENV`). `main` loads
    /// them with `load_env_file`; there are no in-source defaults any more.
    pub fn new() -> Result<Self, String> {
        let (present, missing) = shard_urls_from_env();
        if !missing.is_empty() {
            // Local mode: start with zero DB shards — memory is file-based only.
            // No panic, no refusal. DB is optional for offline/dev use.
            warn!(
                "[Neon Brain] {} shard URL(s) unset ({}) — LOCAL-ONLY mode. \
                 Memory reads/writes will use local file storage only.",
                missing.len(),
                missing.join(", ")
            );
        }

        // Build only shards that are actually configured (may be zero in local mode).
        let mut ordered: Vec<Option<String>> = vec![None; SHARD_ENV.len()];
        for (index, url) in present {
            if let Some(slot) = ordered.get_mut(index) {
                *slot = Some(url);
            }
        }
        let dbs = ordered
            .into_iter()
            .flatten()
            .map(|url| NeonDbClient::new(&url))
            .collect::<Vec<_>>();

        // ── THE SERVING MODEL: resolved, then VERIFIED, or no boot at all ──────
        //
        // 1. The path is NEVER taken from the working directory. It is either an
        //    absolute `ATLAS_MODEL_PATH` or the compile-time anchor. Two files with
        //    the same name can no longer decide between themselves which brain boots.
        // 2. The model is never accepted merely for deserializing. `load_verified`
        //    re-derives every tensor's expected length from the model's OWN config
        //    and refuses a mismatch — which is what catches a file whose config says
        //    vocab=16000 while its embedding table holds 8,000 rows.
        // 3. The old "load failed → build random weights and overwrite the file"
        //    fallback is GONE. It is replaced by an explicit opt-in, because silently
        //    swapping the brain for noise is how a deployment can look healthy while
        //    serving nothing.
        use crate::neural_network::{ALLOW_FRESH_INIT_ENV, MODEL_PATH_ENV};

        let resolved = crate::neural_network::model_path_from_env()?;
        let model_path = resolved.path.clone();

        let transformer = match TransformerWeights::load_verified(&model_path) {
            Ok(tf) => {
                info!(
                    "[Neon Brain] Loaded and VERIFIED {} ({} params, {} layers) — resolved from {}",
                    model_path.display(),
                    tf.measured_parameter_count(),
                    tf.config.num_layers,
                    resolved.source_label()
                );
                if !resolved.is_explicit() {
                    warn!(
                        "[Neon Brain] {} is not set, so the model came from the compile-time \
                         anchor. It cannot be stolen by a working directory, but pinning it \
                         explicitly is still the stronger configuration.",
                        MODEL_PATH_ENV
                    );
                }
                Arc::new(tokio::sync::Mutex::new(tf))
            }
            Err(e) => {
                if !crate::neural_network::fresh_init_allowed() {
                    return Err(format!(
                        "refusing to boot — the serving model could not be verified: {e}. \
                         Fix that file, point {} at a good absolute path, or set {}=1 to start \
                         from an UNTRAINED RANDOM model.",
                        MODEL_PATH_ENV, ALLOW_FRESH_INIT_ENV
                    ));
                }
                warn!(
                    "[Neon Brain] {}=1 — creating an UNTRAINED RANDOM model. Reason it was \
                     needed: {e}. It has no learned language; it is a scaffold, not a brain.",
                    ALLOW_FRESH_INIT_ENV
                );
                let tf = TransformerWeights::new(TransformerConfig::default());
                // Write ONLY when nothing is there. A file that exists but failed
                // verification is evidence, and overwriting it would destroy it.
                if model_path.exists() {
                    warn!(
                        "[Neon Brain] {} exists and was left untouched: it failed verification. \
                         Move it aside deliberately if it should be replaced.",
                        model_path.display()
                    );
                } else {
                    match tf.save_verified(&model_path) {
                        Ok(()) => info!(
                            "[Neon Brain] Wrote a fresh model to {}",
                            model_path.display()
                        ),
                        Err(we) => warn!("[Neon Brain] Could not write the fresh model: {we}"),
                    }
                }
                Arc::new(tokio::sync::Mutex::new(tf))
            }
        };


        let ingestion = IngestionGate::from_env();
        if ingestion.is_open() {
            info!("[Ingestion] OPEN — memory writes are permitted");
        } else {
            warn!(
                "[Ingestion] FROZEN — every memory write is refused. Reason: {}. \
                 Set ATLAS_INGESTION=open to resume.",
                ingestion.reason()
            );
        }

        // Load any locally-stored insights from the previous session so memory
        // survives across restarts in offline / local-only mode.
        let loaded_insights: Vec<LearnedInsight> = (|| {
            let raw = std::fs::read_to_string(LOCAL_MEMORY_FILE).ok()?;
            let arr: Vec<serde_json::Value> = serde_json::from_str(&raw).ok()?;
            let mut out = Vec::new();
            for v in arr {
                let phrase = v["phrase"].as_str().unwrap_or("").to_string();
                let context = v["context"].as_str().unwrap_or("").to_string();
                let category = v["category"].as_str().unwrap_or("conversation").to_string();
                let human_nuance = v["human_nuance"].as_str().unwrap_or("").to_string();
                let frequency_count = v["frequency_count"].as_u64().unwrap_or(1) as u32;
                let last_updated = v["last_updated"].as_u64().unwrap_or(0);
                let rl_reward_score = v["rl_reward_score"].as_f64().unwrap_or(1.0) as f32;
                if phrase.is_empty() { continue; }
                let embedding_vector = compute_embedding(&phrase);
                out.push(LearnedInsight {
                    category,
                    phrase,
                    context,
                    human_nuance,
                    frequency_count,
                    last_updated,
                    rl_reward_score,
                    embedding_vector,
                });
            }
            Some(out)
        })().unwrap_or_default();

        if !loaded_insights.is_empty() {
            info!(
                "[Brain] Loaded {} local memory insight(s) from atlas_local_memory.json",
                loaded_insights.len()
            );
        }

        let engine = Self {
            dbs,
            transformer,
            ingestion,
            local_insights: Arc::new(tokio::sync::Mutex::new(loaded_insights)),
            local_memory_path: LOCAL_MEMORY_FILE.to_string(),
        };
        engine.seed_initial_memory_async();
        Ok(engine)
    }

    /// The ingestion boundary. Every writer consults this before doing any I/O.
    pub fn ingestion(&self) -> &IngestionGate {
        &self.ingestion
    }

    /// An engine with NO shards, for tests that prove the gate refuses *before* any
    /// database is touched. Never construct this outside a test.
    ///
    /// `memory_path` keeps tests from clobbering the operator's real
    /// `atlas_local_memory.json` — point it at a throwaway file.
    #[cfg(test)]
    pub(crate) fn for_test(gate: IngestionGate, memory_path: &str) -> Self {
        Self {
            dbs: Vec::new(),
            transformer: Arc::new(tokio::sync::Mutex::new(TransformerWeights::new(
                TransformerConfig::default(),
            ))),
            ingestion: gate,
            local_insights: Arc::new(tokio::sync::Mutex::new(Vec::new())),
            local_memory_path: memory_path.to_string(),
        }
    }

    fn seed_initial_memory_async(&self) {
        info!("[Neon Brain] Seed task scheduled");
    }

    /// Expose the shared Transformer weights so the cognitive layer can adapt
    /// them behind the `LanguageModel` interface. ADDITIVE: no behavior change.
    pub fn transformer_handle(&self) -> Arc<tokio::sync::Mutex<TransformerWeights>> {
        self.transformer.clone()
    }

    /// The database shards, for callers that need to run schema/index work.
    pub fn shards(&self) -> &[NeonDbClient] {
        &self.dbs
    }

    pub fn shard_count(&self) -> usize {
        self.dbs.len()
    }

    /// The canonical text embedding used for every stored row.
    ///
    /// Exposed so the memory layer computes vectors with the *exact* same
    /// function that wrote them — a mismatch here silently destroys relevance.
    pub fn compute_embedding(text: &str) -> Vec<f32> {
        compute_embedding(text)
    }

    /// Introspect the declared Postgres type of a column, e.g. "vector(64)".
    ///
    /// Returns `None` when the table or column does not exist.
    pub async fn pg_column_type(
        client: &tokio_postgres::Client,
        table: &str,
        column: &str,
    ) -> Option<String> {
        let row = client
            .query_opt(
                "SELECT format_type(a.atttypid, a.atttypmod) \
                 FROM pg_attribute a \
                 JOIN pg_class c ON c.oid = a.attrelid \
                 WHERE c.relname = $1 AND a.attname = $2",
                &[&table, &column],
            )
            .await
            .ok()??;
        row.try_get::<_, String>(0).ok()
    }

    /// Report, per shard, whether the stored embeddings actually carry signal.
    ///
    /// This exists because the two failure modes that matter — "the table has
    /// rows" and "the table has *useful* rows" — look identical through the
    /// retrieval API. A shard full of zero vectors returns the right shape of
    /// response with meaningless content.
    pub async fn introspect(&self) -> Vec<serde_json::Value> {
        let mut out = Vec::new();
        for (i, db) in self.dbs.iter().enumerate() {
            let Ok(client) = db.get_client().await else {
                out.push(serde_json::json!({"shard": i, "connected": false}));
                continue;
            };
            let col_ty = Self::pg_column_type(&client, "human_learning_vectors", "embedding")
                .await
                .unwrap_or_else(|| "missing".to_string());

            // Row counts, and how many embeddings are NULL or exactly zero.
            let counts = client
                .query_one(
                    "SELECT \
                        COUNT(*)::BIGINT AS total, \
                        COUNT(*) FILTER (WHERE kind = 'semantic')::BIGINT AS semantic, \
                        COUNT(*) FILTER (WHERE kind = 'episodic')::BIGINT AS episodic, \
                        COUNT(*) FILTER (WHERE kind = 'procedural')::BIGINT AS procedural, \
                        COUNT(*) FILTER (WHERE embedding IS NULL)::BIGINT AS null_emb \
                     FROM human_learning_vectors",
                    &[],
                )
                .await
                .ok();

            let (total, sem, epi, pro, null_emb) = match counts {
                Some(r) => (
                    r.try_get::<_, i64>(0).unwrap_or(0),
                    r.try_get::<_, i64>(1).unwrap_or(0),
                    r.try_get::<_, i64>(2).unwrap_or(0),
                    r.try_get::<_, i64>(3).unwrap_or(0),
                    r.try_get::<_, i64>(4).unwrap_or(0),
                ),
                None => (0, 0, 0, 0, 0),
            };

            // The decisive probe: are the vectors non-zero?
            let zero_vec = client
                .query_one(
                    "SELECT COUNT(*)::BIGINT FROM human_learning_vectors \
                     WHERE embedding IS NOT NULL AND embedding = '[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0]'::vector",
                    &[],
                )
                .await
                .ok()
                .and_then(|r| r.try_get::<_, i64>(0).ok())
                .unwrap_or(-1);

            out.push(serde_json::json!({
                "shard": i,
                "connected": true,
                "embedding_column_type": col_ty,
                "total_rows": total,
                "kind_counts": {"semantic": sem, "episodic": epi, "procedural": pro},
                "null_embeddings": null_emb,
                "all_zero_embeddings": zero_vec,
            }));
        }
        out
    }

    /// Background worker: periodically learns from configured RSS feeds.
    ///
    /// Starts NOTHING when no feeds are configured, which is the default. It does not spawn
    /// a task, does not set a timer, and does not touch the network — so a build with no
    /// `ATLAS_INGEST_FEEDS` is inert outbound-wise, and says so in one line. A bot that
    /// silently fetches a particular website on boot is a bot whose behaviour nobody chose.
    pub fn start_silent_worker(self: Arc<Self>) {
        // ── CONFIGURATION, NOT SOURCE (Phase C0) ─────────────────────────────
        // These values used to be rewritten inside the Dockerfile by `sed`
        // substituting text in this file, which meant the deployed binary was not
        // necessarily built from the source that was reviewed. They now come from the
        // environment, so `cargo build` compiles exactly what is checked out.
        let sources = ingest_feeds();
        if sources.is_empty() {
            info!(
                "[Silent Worker] No feeds configured (ATLAS_INGEST_FEEDS unset) — \
                 background ingestion is OFF; this bot fetches nothing on its own"
            );
            return;
        }

        let engine = self.clone();
        tokio::spawn(async move {
            // Initial delay so boot is clean
            tokio::time::sleep(Duration::from_secs(15)).await;

            let interval = ingest_interval_secs();
            info!(
                "[Silent Worker] Started — {} configured feed(s), {}s cadence",
                sources.len(),
                interval
            );

            loop {
                for url in &sources {
                    if let Err(e) = engine.learn_from_rss(url).await {
                        warn!("[Silent Worker] Failed to learn from {}: {}", url, e);
                    }
                }
                tokio::time::sleep(Duration::from_secs(interval)).await;
            }
        });
    }

    /// Fetch an RSS/Atom feed and store its items into long-term memory.
    ///
    /// Returns the number of items that were ACTUALLY written, so the `rss_ingest`
    /// Tool can report a measured count instead of an assumption.
    ///
    /// Public because ingestion is now a Tool the cognitive loop may choose to
    /// invoke (see `tools/builtins/ingest.rs`), rather than a private detail of the
    /// background worker. The worker still uses it; only the ownership changed.
    pub async fn learn_from_rss(&self, feed_url: &str) -> Result<usize, String> {
        let client = reqwest::Client::builder()
            .timeout(Duration::from_secs(20))
            // No site name here. This engine is not that website's client, and hardcoding
            // one domain into the agent string is part of how it came to look like one.
            .user_agent("atlas-engine/1.0")
            .build()
            .map_err(|e| e.to_string())?;

        let resp = client
            .get(feed_url)
            .send()
            .await
            .map_err(|e| e.to_string())?;
        if !resp.status().is_success() {
            return Err(format!("HTTP {}", resp.status()));
        }
        let body = resp.text().await.map_err(|e| e.to_string())?;

        // Extremely lightweight RSS item extraction (title + description)
        let mut items = Vec::new();
        for item_block in body.split("<item>").skip(1) {
            let title = extract_tag(item_block, "title").unwrap_or_default();
            let desc = extract_tag(item_block, "description")
                .or_else(|| extract_tag(item_block, "content:encoded"))
                .unwrap_or_default();
            if !title.is_empty() {
                items.push((title, desc));
            }
            if items.len() >= 25 {
                break;
            }
        }

        let mut ingested = 0usize;
        for (title, desc) in items {
            // Bound by CHARACTERS, not bytes. The previous `&desc[..n]` slice
            // panicked whenever byte offset n landed inside a multi-byte UTF-8
            // character — which live Nigerian feeds hit immediately ("—", "₦",
            // accented names). A panic in the ingest loop killed the worker.
            let phrase = if desc.chars().count() > 40 {
                let head: String = desc.chars().take(280).collect();
                format!("{} — {}", title, head)
            } else {
                title.clone()
            };
            // Count what actually landed, via the checked write.
            //
            // Mechanism is `ExternalIngest`: this text was pulled in from outside and
            // nothing has vouched for it, so it is externally asserted, not trusted.
            let acq =
                Acquisition::internal("rss_worker", Mechanism::ExternalIngest, now_unix());
            if self
                .record_insight_ok(
                    &acq,
                    "site_article",
                    &phrase,
                    &title,
                    "auto-learned from live RSS — unrestricted",
                )
                .await
            {
                ingested += 1;
            }
        }
        info!("[Silent Worker] Ingested {} item(s) from {}", ingested, feed_url);
        Ok(ingested)
    }

    fn serialize_embedding(v: &[f32]) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(v.len() * 4);
        for f in v {
            bytes.extend_from_slice(&f.to_le_bytes());
        }
        bytes
    }

    fn deserialize_embedding(blob: &[u8]) -> Vec<f32> {
        if blob.len() % 4 != 0 {
            return Vec::new();
        }
        blob.chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap_or([0; 4])))
            .collect()
    }

    /// Flatten a Postgres error, including any `source()` chain, so the real
    /// server reason is visible instead of the opaque "db error".
    fn chain_err(e: &tokio_postgres::Error) -> String {
        let mut msg = e.to_string();
        let mut src: Option<&(dyn std::error::Error + 'static)> = std::error::Error::source(e);
        while let Some(s) = src {
            msg.push_str(" <- ");
            msg.push_str(&s.to_string());
            src = s.source();
        }
        msg
    }

    /// Public form of `chain_err`, for subsystems (e.g. the Phase 2.1 migration)
    /// that live outside this module but need the same flattened diagnostics.
    pub fn chain_err_pub(e: &tokio_postgres::Error) -> String {
        Self::chain_err(e)
    }

    /// Read the `embedding` column regardless of its declared Postgres type.
    ///
    /// LIVE-SCHEMA FINDING: the deployed `human_learning_vectors.embedding` is
    /// NOT a `BYTEA`. Every row failed `try_get::<_, Vec<u8>>(7)` with
    /// "error deserializing column 7", so retrieval silently returned nothing
    /// for every query (9,600/9,600 rows skipped in one boot). We now try the
    /// plausible representations in order so a schema drift degrades to *some*
    /// usable vector instead of a total retrieval blackout.
    fn read_embedding(row: &tokio_postgres::Row) -> Option<Vec<f32>> {
        // 1) pgvector `vector(n)`. LIVE SCHEMA: the deployed column is
        //    `vector(64)`, which is exactly our builtin embedding width.
        if let Ok(v) = row.try_get::<_, pgvector::Vector>(7) {
            let v = v.to_vec();
            if !v.is_empty() {
                return Some(v);
            }
        }
        // 2) BYTEA → raw little-endian f32 bytes (the originally intended encoding).
        if let Ok(blob) = row.try_get::<_, Vec<u8>>(7) {
            let v = Self::deserialize_embedding(&blob);
            if !v.is_empty() {
                return Some(v);
            }
        }
        // 3) TEXT / JSONB holding a JSON array, e.g. "[0.1, 0.2, ...]".
        if let Ok(text) = row.try_get::<_, String>(7) {
            if let Ok(parsed) = serde_json::from_str::<Vec<f32>>(text.trim()) {
                if !parsed.is_empty() {
                    return Some(parsed);
                }
            }
        }
        // 4) REAL[] / FLOAT4[] / DOUBLE PRECISION[].
        if let Ok(arr) = row.try_get::<_, Vec<f32>>(7) {
            if !arr.is_empty() {
                return Some(arr);
            }
        }
        if let Ok(arr) = row.try_get::<_, Vec<f64>>(7) {
            if !arr.is_empty() {
                return Some(arr.into_iter().map(|x| x as f32).collect());
            }
        }
        None
    }

    /// Insert a row into `human_learning_vectors`, adapting the `embedding`
    /// value to the live column type.
    ///
    /// LIVE-SCHEMA FINDING: the deployed column is NOT `BYTEA`. Writing raw
    /// little-endian bytes failed on every shard with
    /// "error serializing parameter 5" — so the brain could not remember
    /// anything, and retrieval (which reads the same column) returned nothing.
    /// We first ask Postgres what the column actually is, then bind a value we
    /// know it will accept. This makes the writer self-healing on schema drift.
    async fn insert_with_typed_embedding(
        client: &tokio_postgres::Client,
        category: &str,
        phrase: &str,
        context: &str,
        nuance: &str,
        now: i64,
        embedding: &[f32],
    ) -> Result<u64, String> {
        let col_ty = match client
            .query_opt(
                "SELECT format_type(a.atttypid, a.atttypmod) \
                 FROM pg_attribute a \
                 JOIN pg_class c ON c.oid = a.attrelid \
                 WHERE c.relname = 'human_learning_vectors' AND a.attname = 'embedding'",
                &[],
            )
            .await
        {
            Ok(Some(r)) => r.try_get::<_, String>(0).unwrap_or_default(),
            Ok(None) => String::new(),
            Err(e) => {
                warn!("[Brain] could not introspect embedding column type: {}", e);
                String::new()
            }
        };
        let ty_name = col_ty.to_ascii_lowercase();
        if ty_name.is_empty() {
            warn!(
                "[Brain] embedding column introspection returned no type — \
                 falling back to text/JSON binding (schema may be missing)"
            );
        }

        const INSERT_SQL: &str = "INSERT INTO human_learning_vectors (category, phrase, context, \
             human_nuance, frequency_count, last_updated, rl_reward_score, embedding) \
             VALUES ($1, $2, $3, $4, 1, $5, 0.0, $6)";

        // pgvector `vector(n)` — the live schema. Bind a pgvector value with the
        // exact declared dimension (pgvector rejects mismatched widths).
        if ty_name.contains("vector") {
            let declared: Option<usize> = ty_name
                .split('(')
                .nth(1)
                .and_then(|s| s.split(')').next())
                .and_then(|s| s.trim().parse().ok());
            let mut v = embedding.to_vec();
            if let Some(dim) = declared {
                v.resize(dim, 0.0);
            }
            let vec = pgvector::Vector::from(v);
            return client
                .execute(
                    INSERT_SQL,
                    &[&category, &phrase, &context, &nuance, &now, &vec],
                )
                .await
                .map_err(|e| format!("vector bind (type={ty_name}): {}", Self::chain_err(&e)));
        }

        // BYTEA → raw little-endian f32 bytes (the originally intended encoding).
        if ty_name.contains("bytea") {
            let bytes = Self::serialize_embedding(embedding);
            return client
                .execute(
                    INSERT_SQL,
                    &[&category, &phrase, &context, &nuance, &now, &bytes],
                )
                .await
                .map_err(|e| format!("bytea bind (type={ty_name}): {e}"));
        }

        // REAL[] / FLOAT4[] / DOUBLE PRECISION[]: bind a Postgres array literal.
        if ty_name.contains("[]") {
            let arr: Vec<f32> = embedding.to_vec();
            return client
                .execute(
                    INSERT_SQL,
                    &[&category, &phrase, &context, &nuance, &now, &arr],
                )
                .await
                .map_err(|e| format!("real[] bind (type={ty_name}): {e}"));
        }

        // TEXT / VARCHAR / JSONB / unknown: bind a JSON array literal.
        let json = serde_json::to_string(embedding).unwrap_or_else(|_| "[]".to_string());
        client
            .execute(
                INSERT_SQL,
                &[&category, &phrase, &context, &nuance, &now, &json],
            )
            .await
            .map_err(|e| format!("text/json bind (type={ty_name}): {e}"))
    }

    pub async fn record_insight(
        &self,
        acq: &Acquisition,
        category: &str,
        phrase: &str,
        context: &str,
        nuance: &str,
    ) {
        let _ = self
            .record_insight_ok(acq, category, phrase, context, nuance)
            .await;
    }

    /// Same as `record_insight`, but reports whether the row actually landed.
    ///
    /// The boolean exists so a caller that must not repeat a write — most
    /// importantly the boot-time conversation seed — can distinguish "already
    /// written" from "the database was unreachable". Collapsing that difference
    /// is what previously let the seed re-run on every restart.
    pub async fn record_insight_ok(
        &self,
        acq: &Acquisition,
        category: &str,
        phrase: &str,
        context: &str,
        nuance: &str,
    ) -> bool {
        // THE ingestion boundary. Checked before any hashing, embedding or I/O, so a
        // frozen engine performs no work and cannot reach a database even by mistake.
        if !self.ingestion.is_open() {
            warn!(
                "[Ingestion] REFUSED record_insight({}) category={:?} — {}",
                acq.summary(),
                category,
                self.ingestion.reason()
            );
            return false;
        }
        // Provenance is recorded on EVERY write. `acq` is a required parameter, so a
        // write that has no acquisition cannot be expressed — the compiler refuses it.
        // `acq.principal` and `acq.mechanism` are derived server-side; no request field
        // can set them.
        info!(
            "[Ingestion] WRITE {} category={:?} trust={}",
            acq.summary(),
            category,
            Provenance::unverified(acq.clone()).trust().as_str()
        );
        if self.dbs.is_empty() {
            let embedding = compute_embedding(phrase);
            let insight = LearnedInsight {
                category: category.to_string(),
                phrase: phrase.to_string(),
                context: context.to_string(),
                human_nuance: nuance.to_string(),
                frequency_count: 1,
                last_updated: now_unix(),
                rl_reward_score: 1.0,
                embedding_vector: embedding,
            };
            info!(
                "[Brain] Local mode (0 DB shards) — stored in local_insights: category={:?} phrase={:?}",
                category,
                if phrase.len() > 60 { &phrase[..60] } else { phrase }
            );
            {
                let mut lock = self.local_insights.lock().await;
                lock.push(insight);
                // Persist to disk after every write so memory survives restarts.
                let data: Vec<serde_json::Value> = lock.iter().map(|ins| {
                    serde_json::json!({
                        "category": ins.category,
                        "phrase": ins.phrase,
                        "context": ins.context,
                        "human_nuance": ins.human_nuance,
                        "frequency_count": ins.frequency_count,
                        "last_updated": ins.last_updated,
                        "rl_reward_score": ins.rl_reward_score,
                    })
                }).collect();
                if let Ok(json) = serde_json::to_string(&data) {
                    let _ = std::fs::write(&self.local_memory_path, json);
                }
            }
            return true;
        }
        let embedding = compute_embedding(phrase);
        let idx = get_db_index(phrase) % self.dbs.len();
        let db = &self.dbs[idx];
        let now = now_unix() as i64;

        match db.get_client().await {
            Ok(client) => {
                let res = Self::insert_with_typed_embedding(
                    &client, category, phrase, context, nuance, now, &embedding,
                )
                .await;
                match res {
                    Ok(_) => true,
                    Err(e) => {
                        warn!("[Brain] record_insight insert failed on shard {}: {}", idx, e);
                        false
                    }
                }
            }
            Err(e) => {
                warn!("[Brain] DB connect failed on shard {}: {}", idx, e);
                false
            }
        }
    }

    /// Stores a question/answer pair in three orientations (Q, A, and `"Q | A"`)
    /// so retrieval can match from either side.
    ///
    /// Returns `true` if the primary (question → answer) row landed. That is the
    /// caller's signal that the memory store is actually reachable, which the boot
    /// seed needs in order to distinguish "already written" from "database down"
    /// before it decides whether to mark itself complete.
    pub async fn record_conv_pair(
        &self,
        acq: &Acquisition,
        question: &str,
        answer: &str,
    ) -> bool {
        // Covered transitively by `record_insight_ok`, but checked here too so a frozen
        // boundary produces ONE clear log line instead of three separate refusals.
        if !self.ingestion.is_open() {
            warn!(
                "[Ingestion] REFUSED record_conv_pair({}) — {}",
                acq.summary(),
                self.ingestion.reason()
            );
            return false;
        }
        // Store both directions + combined for better retrieval
        let primary = self
            .record_insight_ok(
                acq,
                "conversation",
                question,
                answer,
                "user question → model answer pair",
            )
            .await;
        self.record_insight(
            acq,
            "conversation",
            answer,
            question,
            "model answer linked to question",
        )
        .await;
        let combined = format!("Q: {} | A: {}", question, answer);
        self.record_insight(acq, "conversation", &combined, question, "full pair")
            .await;
        primary
    }

    pub async fn apply_rlhf_feedback(
        &self,
        acq: &Acquisition,
        category: &str,
        phrase: &str,
        reward: f32,
    ) -> Result<(), String> {
        // Gated EXPLICITLY, not transitively: this is the one writer that issues a bare
        // `UPDATE` of its own and never routes through `record_insight_ok`. It is also
        // the exact field that promoted the contaminated rows in ranking and shielded
        // them from the GC, so it must not be reachable while ingestion is frozen.
        if !self.ingestion.is_open() {
            warn!(
                "[Ingestion] REFUSED apply_rlhf_feedback({}) category={:?} reward={} — {}",
                acq.summary(),
                category,
                reward,
                self.ingestion.reason()
            );
            return Err(self.ingestion.refusal_message());
        }

        // A reward is an OBSERVED OUTCOME, so it is validated as one: finite, and inside
        // [-1, 1]. Malformed input is REJECTED rather than clamped, because clamping
        // would silently accept `1.2` — the value the incident used on 1,066,500 rows.
        //
        // This happens before any database work, so a bad reward costs no I/O.
        let reward = validate_reward(reward)?;

        if self.dbs.is_empty() {
            return Ok(());
        }
        let idx = get_db_index(phrase) % self.dbs.len();
        let db = &self.dbs[idx];
        let now = now_unix() as i64;

        if let Ok(client) = db.get_client().await {
            let _ = client
                .execute(
                    r#"
                    UPDATE human_learning_vectors
                    SET rl_reward_score = rl_reward_score + $1,
                        frequency_count = frequency_count + 1,
                        last_updated = $2
                    WHERE category = $3 AND phrase = $4
                    "#,
                    &[&reward, &now, &category, &phrase],
                )
                .await;
        }
        // Also ensure the phrase exists
        self.record_insight(acq, category, phrase, "", "rlhf signal applied")
            .await;
        Ok(())
    }

    pub async fn get_stats(&self) -> (u64, u64) {
        let mut total_insights = 0u64;
        let mut total_occurrences = 0u64;

        let futs: Vec<_> = self
            .dbs
            .iter()
            .enumerate()
            .map(|(_i, db)| async move {
                match db.get_client().await {
                    Ok(client) => {
                        let row = client
                            .query_one(
                                "SELECT COUNT(*)::BIGINT, COALESCE(SUM(frequency_count),0)::BIGINT FROM human_learning_vectors",
                                &[],
                            )
                            .await;
                        match row {
                            Ok(r) => {
                                let c: i64 = r.get(0);
                                let s: i64 = r.get(1);
                                (c as u64, s as u64)
                            }
                            Err(_) => (0, 0),
                        }
                    }
                    Err(_) => (0, 0),
                }
            })
            .collect();

        let results = join_all(futs).await;
        for (c, s) in results {
            total_insights += c;
            total_occurrences += s;
        }
        (total_insights, total_occurrences)
    }

    /// WHOLE-TABLE reward/category/frequency aggregate across all six shards.
    ///
    /// Deliberately NOT built on `scan_page`. `scan_page` orders by `last_updated DESC`
    /// and is always bounded, so any histogram derived from it describes only the most
    /// recently written rows — a slice, not a sample. This issues a server-side
    /// `GROUP BY` instead, so the answer does not depend on how many rows were paged.
    ///
    /// READ-ONLY: a single `SELECT` per shard. Returns `(buckets, unreadable_shards)`;
    /// unreadable shards are COUNTED rather than skipped, so a partial answer can never
    /// be mistaken for a complete one.
    pub async fn reward_summary(&self) -> (Vec<RewardBucket>, usize) {
        let futs: Vec<_> = self
            .dbs
            .iter()
            .map(|db| async move {
                let client = match db.get_client().await {
                    Ok(c) => c,
                    Err(_) => return None,
                };
                client
                    .query(
                        "SELECT rl_reward_score::FLOAT8, category, \
                                frequency_count::BIGINT, COUNT(*)::BIGINT \
                         FROM human_learning_vectors \
                         GROUP BY 1, 2, 3",
                        &[],
                    )
                    .await
                    .ok()
            })
            .collect();

        let mut buckets = Vec::new();
        let mut unreadable = 0usize;
        for result in join_all(futs).await {
            match result {
                Some(rows) => {
                    for r in &rows {
                        buckets.push(RewardBucket {
                            reward: r.try_get::<_, f64>(0).unwrap_or(0.0),
                            category: r.try_get(1).unwrap_or_default(),
                            frequency: r
                                .try_get::<_, i64>(2)
                                .map(|v| v.max(0) as u32)
                                .unwrap_or(0),
                            rows: r.try_get::<_, i64>(3).unwrap_or(0),
                        });
                    }
                }
                None => unreadable += 1,
            }
        }
        (buckets, unreadable)
    }

    /// READ-ONLY quarantine dry-run across all six shards.
    ///
    /// STEP 1 runs the additive column migration (`ADD COLUMN IF NOT EXISTS`, nullable,
    /// no default, no backfill). It is included here so the dry-run is self-sufficient:
    /// it does not depend on some other code path having prepared the schema first. It
    /// moves no data and rewrites no row — every existing row reads as NULL, which
    /// `QuarantineState` interprets as clear.
    ///
    /// STEP 2 aggregates server-side, so a 1.07M-row table costs one round trip per shard
    /// instead of a million rows over the wire. It reads the quarantine columns so the
    /// plan can report what is ALREADY quarantined — the idempotency figure.
    ///
    /// Performs NO row writes. A shard that cannot be read is recorded in
    /// `shards_unreadable` rather than silently skipped, and `is_safe_to_apply()` then
    /// refuses, because rows on that shard were never examined.
    pub async fn quarantine_dry_run(
        &self,
        predicate: &QuarantinePredicate,
        batch: &str,
        reason: &str,
    ) -> QuarantineDryRun {
        // One bucket = one distinct tuple of the observed characteristics.
        const GROUP_SQL: &str = "SELECT category, \
                                        rl_reward_score::FLOAT8, \
                                        frequency_count::BIGINT, \
                                        (embedding IS NOT NULL), \
                                        (quarantine_reason IS NULL), \
                                        quarantined_at, \
                                        quarantine_batch, \
                                        COUNT(*)::BIGINT \
                                 FROM human_learning_vectors \
                                 GROUP BY 1, 2, 3, 4, 5, 6, 7";

        let futs: Vec<_> = self
            .dbs
            .iter()
            .enumerate()
            .map(|(i, db)| async move {
                let name = format!("shard{}", i + 1);
                let client = match db.get_client().await {
                    Ok(c) => c,
                    Err(_) => return (name, None),
                };
                // Additive, idempotent, no data movement.
                for (column, ty) in crate::memory::quarantine::QUARANTINE_COLUMNS {
                    let ddl = format!(
                        "ALTER TABLE human_learning_vectors ADD COLUMN IF NOT EXISTS {column} {ty}"
                    );
                    let _ = client.execute(ddl.as_str(), &[]).await;
                }
                let rows = client.query(GROUP_SQL, &[]).await.ok();
                (name, rows)
            })
            .collect();

        let mut run = QuarantineDryRun::new(batch, predicate, reason);
        for (name, rows) in join_all(futs).await {
            let Some(rows) = rows else {
                // Unknown, not clear.
                run.shards_unreadable.push(name);
                continue;
            };
            for r in &rows {
                let category: String = r.try_get(0).unwrap_or_default();
                let reward: f64 = r.try_get(1).unwrap_or(0.0);
                let freq: i64 = r.try_get(2).unwrap_or(1);
                let has_embedding: bool = r.try_get(3).unwrap_or(false);
                let reason_null: bool = r.try_get(4).unwrap_or(true);
                let at: Option<i64> = r.try_get(5).ok().flatten();
                let batch_col: Option<String> = r.try_get(6).ok().flatten();
                let n: i64 = r.try_get(7).unwrap_or(0);

                // A NULL reason means "not quarantined"; a row carrying a timestamp or a
                // batch without a reason is still treated as quarantined.
                let reason_col = if reason_null { Ok(None) } else { Ok(Some(String::new())) };
                let state = QuarantineState::from_columns(
                    reason_col,
                    Ok(at),
                    Ok(batch_col.or_else(|| {
                        if reason_null {
                            None
                        } else {
                            Some(crate::memory::quarantine::REASON_PENDING_PROVENANCE.to_string())
                        }
                    })),
                );

                let view = QuarantineView {
                    category,
                    rl_reward_score: reward as f32,
                    frequency_count: freq.max(0) as u32,
                    quarantine: state,
                    has_embedding,
                };
                run.observe_n(&name, &view, predicate, n.max(0) as usize);
            }
        }
        run.finish();
        run
    }

    /// Apply quarantine metadata to every row matching `predicate`.
    ///
    /// METADATA-ONLY: the `SET` clause names the three quarantine columns and nothing
    /// else. No content field — `phrase`, `context`, `human_nuance`, `embedding`,
    /// `rl_reward_score`, `frequency_count` — appears in it, so a row's content cannot be
    /// altered by this call even by mistake. No `DELETE`, `INSERT` or `DROP` appears
    /// anywhere.
    ///
    /// IDEMPOTENT BY CONSTRUCTION: the `WHERE quarantine_batch IS NULL` clause means a row
    /// already carrying a batch is never rewritten, so running the same batch twice leaves
    /// the second run with nothing to do.
    pub async fn quarantine_apply(
        &self,
        predicate: &QuarantinePredicate,
        batch: &str,
        reason: &str,
        operator: &str,
    ) -> QuarantineAudit {
        const APPLY_SQL: &str = "UPDATE human_learning_vectors \
             SET quarantine_reason = $1, quarantined_at = $2, quarantine_batch = $3 \
             WHERE quarantine_batch IS NULL \
               AND ($4::text IS NULL OR category = $4) \
               AND ($5::double precision IS NULL OR rl_reward_score::FLOAT8 = $5) \
               AND ($6::bigint IS NULL OR frequency_count <= $6)";

        let at = now_unix();
        let dry = self.quarantine_dry_run(predicate, batch, reason).await;
        let mut audit = QuarantineAudit::from_dry_run(&dry, operator, at);
        audit.dry_run = false;

        let futs: Vec<_> = self
            .dbs
            .iter()
            .enumerate()
            .map(|(i, db)| {
                let name = format!("shard{}", i + 1);
                let category = predicate.category.clone();
                let reward = predicate.exact_reward.map(|r| r as f64);
                let max_freq = predicate.max_frequency.map(|f| f as i64);
                let batch = batch.to_string();
                let reason = reason.to_string();
                async move {
                    let client = match db.get_client().await {
                        Ok(c) => c,
                        Err(e) => return failed_shard(name, format!("shard unreachable: {e}")),
                    };
                    for (column, ty) in crate::memory::quarantine::QUARANTINE_COLUMNS {
                        let ddl = format!(
                            "ALTER TABLE human_learning_vectors ADD COLUMN IF NOT EXISTS {column} {ty}"
                        );
                        let _ = client.execute(ddl.as_str(), &[]).await;
                    }
                    match client
                        .execute(
                            APPLY_SQL,
                            &[&reason, &(at as i64), &batch, &category, &reward, &max_freq],
                        )
                        .await
                    {
                        Ok(n) => ShardQuarantineResult {
                            shard: name,
                            examined: 0,
                            selected: 0,
                            quarantined: n as usize,
                            skipped_already_quarantined: 0,
                            skipped_unknown_state: 0,
                            errors: Vec::new(),
                        },
                        Err(e) => failed_shard(name, Self::chain_err(&e)),
                    }
                }
            })
            .collect();

        for result in join_all(futs).await {
            audit.rows_quarantined += result.quarantined;
            audit.errors.extend(result.errors.iter().cloned());
            audit.shards.push(result);
        }
        audit
    }

    /// UNDO a quarantine batch: clear the three metadata columns for rows carrying it.
    ///
    /// Still metadata-only. It does not restore or rewrite content, because no content was
    /// ever changed — which is the point of quarantining by metadata rather than deleting.
    pub async fn quarantine_undo(&self, batch: &str, operator: &str) -> QuarantineAudit {
        const UNDO_SQL: &str = "UPDATE human_learning_vectors \
             SET quarantine_reason = NULL, quarantined_at = NULL, quarantine_batch = NULL \
             WHERE quarantine_batch = $1";

        let at = now_unix();
        let mut audit = QuarantineAudit {
            batch: batch.to_string(),
            operator: operator.to_string(),
            at,
            predicate: format!("quarantine_batch = '{batch}'"),
            reason: "unquarantine: restore eligibility for this batch".to_string(),
            dry_run: false,
            ..Default::default()
        };

        let futs: Vec<_> = self
            .dbs
            .iter()
            .enumerate()
            .map(|(i, db)| {
                let name = format!("shard{}", i + 1);
                let batch = batch.to_string();
                async move {
                    match db.get_client().await {
                        Ok(client) => match client.execute(UNDO_SQL, &[&batch]).await {
                            Ok(n) => ShardQuarantineResult {
                                shard: name,
                                examined: 0,
                                selected: 0,
                                quarantined: n as usize,
                                skipped_already_quarantined: 0,
                                skipped_unknown_state: 0,
                                errors: Vec::new(),
                            },
                            Err(e) => failed_shard(name, Self::chain_err(&e)),
                        },
                        Err(e) => failed_shard(name, format!("shard unreachable: {e}")),
                    }
                }
            })
            .collect();

        for result in join_all(futs).await {
            audit.rows_quarantined += result.quarantined;
            audit.errors.extend(result.errors.iter().cloned());
            audit.shards.push(result);
        }
        audit
    }

    /// Read a bounded sample of QUARANTINED rows, for inspection.
    ///
    /// Returns rows that are quarantined and nothing else, and the caller is told they are
    /// not eligible. This is how quarantined material stays visible for forensics without
    /// becoming cognitive context — the alternative, hiding it entirely, would destroy the
    /// evidence the investigation depends on.
    pub async fn quarantine_inspect(
        &self,
        shard: usize,
        limit: i64,
    ) -> Result<Vec<(String, String, String, u64, String)>, String> {
        const SQL: &str = "SELECT category, phrase, quarantine_reason, quarantined_at, \
                                  quarantine_batch \
                           FROM human_learning_vectors \
                           WHERE quarantine_batch IS NOT NULL \
                           ORDER BY quarantined_at DESC \
                           LIMIT $1";
        let db = self
            .dbs
            .get(shard)
            .ok_or_else(|| format!("shard {shard} out of range"))?;
        let client = db
            .get_client()
            .await
            .map_err(|e| format!("shard {shard}: DB connect failed: {e}"))?;
        let rows = client
            .query(SQL, &[&limit.clamp(1, 500)])
            .await
            .map_err(|e| format!("shard {shard} inspect failed: {}", Self::chain_err(&e)))?;
        Ok(rows
            .iter()
            .map(|r| {
                (
                    r.try_get(0).unwrap_or_default(),
                    preview_text(&r.try_get::<_, String>(1).unwrap_or_default(), 120),
                    r.try_get::<_, Option<String>>(2)
                        .ok()
                        .flatten()
                        .unwrap_or_default(),
                    r.try_get::<_, Option<i64>>(3)
                        .ok()
                        .flatten()
                        .unwrap_or(0)
                        .max(0) as u64,
                    r.try_get::<_, Option<String>>(4)
                        .ok()
                        .flatten()
                        .unwrap_or_default(),
                )
            })
            .collect())
    }
    pub async fn retrieve_relevant(&self, query: &str, limit: usize) -> Vec<LearnedInsight> {
        // Unfiltered retrieval keeps the historical behaviour exactly: all rows,
        // any kind. New memory-layer callers use `retrieve_relevant_kind`.
        self.retrieve_scored(query, None, limit).await
    }

    /// Retrieve the most relevant rows restricted to a `kind` column value.
    ///
    /// This is the scan fallback used by the memory layer when the pgvector ANN
    /// index is unavailable. `kind` is bound as a parameter, never interpolated.
    pub async fn retrieve_relevant_kind(
        &self,
        query: &str,
        kind: &str,
        limit: usize,
    ) -> Vec<LearnedInsight> {
        self.retrieve_scored(query, Some(kind), limit).await
    }

    /// Shared retrieval core: candidate fetch + in-Rust cosine scoring.
    ///
    /// `kind` is an optional DB filter. When `None`, behaviour is identical to
    /// the pre-Phase-2 implementation.
    async fn retrieve_scored(
        &self,
        query: &str,
        kind: Option<&str>,
        limit: usize,
    ) -> Vec<LearnedInsight> {
        let query_emb = compute_embedding(query);
        let mut all: Vec<(f32, LearnedInsight)> = Vec::new();

        if self.dbs.is_empty() {
            let items = {
                let lock = self.local_insights.lock().await;
                lock.clone()
            };
            for insight in items {
                if let Some(k) = kind {
                    if insight.category != k && !(k == "semantic" && insight.category == "conversation") {
                        continue;
                    }
                }
                let score = cosine_similarity(&query_emb, &insight.embedding_vector);
                all.push((score, insight));
            }
        }

        let futs: Vec<_> = self
            .dbs
            .iter()
            .map(|db| {
                let qe = query_emb.clone();
                let kind = kind.map(|k| k.to_string());
                async move {
                    let mut local = Vec::new();
                    let mut unreadable = 0usize;
                    if let Ok(client) = db.get_client().await {
                        // Pull recent + high reward candidates, score in Rust.
                        // Two variants: all rows, or one memory kind only.
                        // ── QUARANTINE EXCLUSION (Phase C0) ───────────────────
                        // Load-bearing. A row carrying `quarantine_batch` must never
                        // reach cognitive context: that is the whole point of the
                        // quarantine, and until this filter existed the metadata was
                        // inert (compiler-proved: `QuarantineState::is_eligible` was
                        // never called).
                        //
                        // `IS NULL` is also the FAIL-SAFE form. If the column does not
                        // exist, the query errors, the shard contributes nothing, and
                        // `unreadable` is incremented. Uncertainty yields no rows rather
                        // than yielding every row.
                        let sql_all = r#"
                            SELECT category, phrase, context, human_nuance,
                                   frequency_count, last_updated, rl_reward_score, embedding
                            FROM human_learning_vectors
                            WHERE quarantine_batch IS NULL
                            ORDER BY last_updated DESC
                            LIMIT 400
                        "#;
                        let sql_kind = r#"
                            SELECT category, phrase, context, human_nuance,
                                   frequency_count, last_updated, rl_reward_score, embedding
                            FROM human_learning_vectors
                            WHERE kind = $1
                              AND quarantine_batch IS NULL
                            ORDER BY last_updated DESC
                            LIMIT 400
                        "#;
                        let query_result = match &kind {
                            Some(k) => client.query(sql_kind, &[&k]).await,
                            None => client.query(sql_all, &[]).await,
                        };
                        if let Ok(rows) = query_result {
                            let row_count = rows.len();
                            for row in rows {
                                // Defensive reads: a schema mismatch or NULL must
                                // NOT panic the Tokio worker (that drops the HTTP
                                // connection). Skip rows we cannot read instead.
                                let emb = match Self::read_embedding(&row) {
                                    Some(v) => v,
                                    None => {
                                        unreadable += 1;
                                        continue;
                                    }
                                };
                                let (category, phrase): (String, String) =
                                    match (row.try_get(0), row.try_get(1)) {
                                        (Ok(c), Ok(p)) => (c, p),
                                        _ => continue,
                                    };
                                let context: String = row.try_get(2).unwrap_or_default();
                                let human_nuance: String = row.try_get(3).unwrap_or_default();
                                let frequency_count: i32 = row.try_get(4).unwrap_or(1);
                                let last_updated: i64 = row.try_get(5).unwrap_or(0);
                                let rl_reward_score: f32 = row.try_get(6).unwrap_or(0.0);
                                let score = cosine_similarity(&qe, &emb);
                                let insight = LearnedInsight {
                                    category,
                                    phrase,
                                    context,
                                    human_nuance,
                                    frequency_count: frequency_count.max(0) as u32,
                                    last_updated: last_updated.max(0) as u64,
                                    rl_reward_score,
                                    embedding_vector: emb,
                                };
                                // Boost by reward and frequency lightly
                                let final_score = score
                                    + (insight.rl_reward_score * 0.05)
                                    + ((insight.frequency_count as f32).ln_1p() * 0.02);
                                local.push((final_score, insight));
                            }
                            if unreadable > 0 && unreadable == row_count {
                                warn!(
                                    "[Brain] retrieval degraded: all {} candidate rows had an \
                                     unreadable `embedding` column (schema drift?) — memory cannot \
                                     be scored",
                                    unreadable
                                );
                            }
                        }
                    }
                    local
                }
            })
            .collect();

        let results = join_all(futs).await;
        for batch in results {
            all.extend(batch);
        }

        all.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
        all.into_iter()
            .take(limit)
            .map(|(_, ins)| ins)
            .collect()
    }

    /// Read a page of memory rows for OFFLINE FORENSICS (Phase B).
    ///
    /// Deliberately separate from retrieval. Retrieval returns the best few rows for
    /// ONE query by cosine; forensics needs the whole table and its metadata. Paged
    /// so a large table never has to fit in memory at once and a caller can stop
    /// early.
    ///
    /// Returns `LearnedInsight` rather than a learning-layer type, so the storage
    /// layer stays free of any dependency on `learning`. Every column is read with
    /// `try_get` and tolerates the live schema's type drift (the deployed
    /// `embedding` column already differs from the intended encoding), matching the
    /// approach used by `read_embedding`.
    /// `order` is required rather than defaulted, on purpose: which rows a bounded scan
    /// can reach is a decision the caller must make explicitly, because `Recent` silently
    /// restricts the scan to the newest rows only. See `ScanOrder`.
    ///
    /// Returns `ScannedRow`, which carries the quarantine state PER ROW. Forensics is the
    /// one reader that must see quarantined memory rather than exclude it, so it is the one
    /// reader that has to be told the state. Before Phase C0 this returned a bare
    /// `LearnedInsight`, which meant the historical report and the review route classified
    /// quarantined rows as though they were ordinary — the hole C0 closes.
    ///
    /// FAIL-SAFE: the SELECT names the three quarantine columns, so if they are absent the
    /// query itself fails and the ENTIRE shard is reported unreadable. That is coarser than
    /// marking each row `Unknown`, and deliberately so: the caller cannot mistakenly treat
    /// a partially-read shard as a complete one.
    pub async fn scan_page(
        &self,
        shard: usize,
        offset: i64,
        limit: i64,
        order: ScanOrder,
    ) -> Result<Vec<ScannedRow>, String> {
        let db = self
            .dbs
            .get(shard)
            .ok_or_else(|| format!("shard {shard} out of range"))?;
        let client = db
            .get_client()
            .await
            .map_err(|e| format!("shard {shard}: DB connect failed: {e}"))?;
        // Chosen from a closed enum, never interpolated from caller text.
        let sql = match order {
            ScanOrder::Recent => {
                r#"SELECT category, phrase, context, human_nuance,
                          frequency_count, last_updated, rl_reward_score, embedding,
                          quarantine_reason, quarantined_at, quarantine_batch
                   FROM human_learning_vectors
                   ORDER BY last_updated DESC
                   LIMIT $1 OFFSET $2"#
            }
            ScanOrder::Id => {
                r#"SELECT category, phrase, context, human_nuance,
                          frequency_count, last_updated, rl_reward_score, embedding,
                          quarantine_reason, quarantined_at, quarantine_batch
                   FROM human_learning_vectors
                   ORDER BY id ASC
                   LIMIT $1 OFFSET $2"#
            }
        };
        let rows = client
            .query(sql, &[&limit, &offset])
            .await
            .map_err(|e| format!("shard {shard} scan failed: {}", Self::chain_err(&e)))?;

        let mut out = Vec::with_capacity(rows.len());
        for row in &rows {
            let insight = LearnedInsight {
                category: row.try_get(0).unwrap_or_default(),
                phrase: row.try_get(1).unwrap_or_default(),
                context: row.try_get(2).unwrap_or_default(),
                human_nuance: row.try_get(3).unwrap_or_default(),
                frequency_count: row
                    .try_get::<_, i32>(4)
                    .map(|v| v.max(0) as u32)
                    .or_else(|_| row.try_get::<_, i64>(4).map(|v| v.max(0) as u32))
                    .unwrap_or(0),
                last_updated: row
                    .try_get::<_, i64>(5)
                    .map(|v| v.max(0) as u64)
                    .or_else(|_| row.try_get::<_, f64>(5).map(|v| v.max(0.0) as u64))
                    .unwrap_or(0),
                rl_reward_score: row
                    .try_get::<_, f32>(6)
                    .or_else(|_| row.try_get::<_, f64>(6).map(|v| v as f32))
                    .unwrap_or(0.0),
                embedding_vector: Self::read_embedding(row).unwrap_or_default(),
            };
            // The three quarantine columns, read with the same defensiveness as every other
            // column here. `from_columns` maps "column present, value NULL" to `Clear` and
            // "column could not be read" to `Unknown` — never to `Clear`.
            let reason = row.try_get::<_, Option<String>>(8).map_err(|_| ());
            let at = row.try_get::<_, Option<i64>>(9).map_err(|_| ());
            let batch = row.try_get::<_, Option<String>>(10).map_err(|_| ());
            out.push(ScannedRow {
                insight,
                quarantine: QuarantineState::from_columns(reason, at, batch),
            });
        }
        Ok(out)
    }

    pub async fn get_formatted_human_context(&self, limit: usize) -> String {
        let insights = self.retrieve_relevant("nigeria africa news politics sports tech", limit).await;
        if insights.is_empty() {
            return "No memory loaded yet.".to_string();
        }
        let mut out = String::new();
        for (i, ins) in insights.iter().enumerate() {
            out.push_str(&format!(
                "{}. [{}] {} (reward={:.2}, freq={})\n",
                i + 1,
                ins.category,
                ins.phrase,
                ins.rl_reward_score,
                ins.frequency_count
            ));
        }
        out
    }

}

/// REMOVED — `HumanBrainEngine::chat()` and `native_rust_inference()`.
///
/// Both were duplicates of capabilities the cognitive layer already owns:
///
///   * `chat()` was a SECOND conversation loop (retrieve → generate → concatenate
///     a "(Related knowledge I hold: …)" string). `BrainEngine::think_routed`
///     replaces it, and `/human-brain/chat` now delegates there. Keeping a second
///     oracle would mean two different answers to the same question.
///
///   * `native_rust_inference()` was byte-for-byte the same operation as
///     `brain::brain::TransformerLanguageModel` (tokenize → generate → detokenize
///     → `softmax_max_probability`). The only thing it added was a hidden
///     `train_step` that mutated weights during inference when
///     `ATLAS_ONLINE_TRAIN` was set — the last silent-mutation path in the
///     codebase, and a hazard against reproducible measurement. Local generation
///     now has exactly one implementation, reachable through `ModelRouter` as
///     `LocalBackend<TransformerLanguageModel>`.
///
/// The infrastructure this module provides (shards, embedding, retrieval, writes)
/// is unchanged and is what the cognitive layer builds on.


/// Removed with `native_rust_inference`: `online_train_enabled()` gated an
/// in-inference `train_step` that mutated weights mid-request. Local generation
/// no longer mutates weights at all, so the flag has no meaning.

fn extract_tag(block: &str, tag: &str) -> Option<String> {
    let open = format!("<{}>", tag);
    let open_cdata = format!("<{}><![CDATA[", tag);
    let close = format!("</{}>", tag);

    if let Some(start) = block.find(&open_cdata) {
        let content_start = start + open_cdata.len();
        if let Some(end) = block[content_start..].find("]]></") {
            return Some(
                block[content_start..content_start + end]
                    .trim()
                    .to_string(),
            );
        }
    }
    if let Some(start) = block.find(&open) {
        let content_start = start + open.len();
        if let Some(end) = block[content_start..].find(&close) {
            let raw = &block[content_start..content_start + end];
            // Strip simple HTML
            let cleaned = raw
                .replace("&amp;", "&")
                .replace("&lt;", "<")
                .replace("&gt;", ">")
                .replace("&quot;", "\"")
                .replace("&#39;", "'");
            return Some(cleaned.trim().to_string());
        }
    }
    None
}

#[cfg(test)]
mod embedding_tests {
    use super::{compute_embedding, cosine_similarity};

    #[test]
    fn embedding_is_deterministic() {
        assert_eq!(compute_embedding("red bottle"), compute_embedding("red bottle"));
    }

    #[test]
    fn embedding_is_l2_normalized() {
        let v = compute_embedding("a red bottle on the kitchen table");
        let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-4, "norm was {norm}");
    }

    #[test]
    fn related_sentences_score_above_unrelated() {
        // The regression this guards: word *position* used to be folded into the
        // hash bucket, so "find the red bottle" shared no buckets with
        // "a red bottle on the kitchen table" and retrieval returned nothing.
        let query = compute_embedding("find the red bottle");
        let related = compute_embedding("a red bottle on the kitchen table");
        let unrelated = compute_embedding("the stock market fell sharply today");
        let s_rel = cosine_similarity(&query, &related);
        let s_unrel = cosine_similarity(&query, &unrelated);
        assert!(
            s_rel > s_unrel,
            "related={s_rel} should exceed unrelated={s_unrel}"
        );
        assert!(s_rel > 0.2, "related similarity too low: {s_rel}");
    }
}

#[cfg(test)]
mod ingestion_gate_tests {
    use super::*;

    // ── The fail-closed contract ─────────────────────────────────────────────

    #[test]
    fn the_default_gate_is_frozen() {
        // Fail closed. An incident boundary must not depend on someone remembering to
        // configure a variable before it takes effect.
        assert_eq!(IngestionGate::default().state(), IngestionState::Frozen);
        assert!(!IngestionGate::default().is_open());
    }

    #[test]
    fn the_gate_opens_only_for_the_literal_open() {
        assert!(gate_from(Some("open"), None).is_open());
        for value in [
            None,
            Some(""),
            Some("frozen"),
            Some("opeen"),
            Some("OPEN"),
            Some("Open"),
            Some("true"),
            Some("1"),
            Some("yes"),
        ] {
            assert_eq!(
                gate_from(value, None).state(),
                IngestionState::Frozen,
                "value {value:?} must fail CLOSED, not open"
            );
        }
    }

    #[test]
    fn the_freeze_reason_is_reported_and_has_a_default() {
        assert!(gate_from(Some("frozen"), None)
            .reason()
            .contains("data-integrity"));
        assert_eq!(
            gate_from(Some("frozen"), Some("deploying".into())).reason(),
            "deploying"
        );
        // A blank reason falls back, so a refusal never explains nothing.
        assert!(gate_from(Some("frozen"), Some("   ".into()))
            .reason()
            .contains("data-integrity"));
        // An open gate carries no reason.
        assert!(gate_from(Some("open"), Some("ignored".into()))
            .reason()
            .is_empty());
    }

    #[test]
    fn the_refusal_message_states_that_nothing_was_written() {
        let m = IngestionGate::frozen("testing the boundary").refusal_message();
        assert!(m.contains("No data was written"), "{m}");
        assert!(m.contains("testing the boundary"), "{m}");
        assert!(m.contains("temporarily disabled"), "{m}");
    }

    // ── The substrate boundary refuses BEFORE any I/O ────────────────────────

    /// A synthetic acquisition for the gate tests. The mechanism is irrelevant here —
    /// what matters is that the parameter is REQUIRED, so a write cannot be expressed
    /// without one.
    fn acq() -> Acquisition {
        Acquisition::internal("test", Mechanism::AnonymousHttp, 1_000)
    }

    /// THE test for the substrate boundary.
    ///
    /// The engine is built with ZERO shards. If the gate did not refuse first,
    /// `record_insight_ok` would evaluate `self.dbs[idx]` and PANIC. Reaching the end of
    /// this test therefore proves the refusal happened before any shard lookup — so no
    /// database was contacted and nothing could have been written.
    #[tokio::test]
    async fn a_frozen_engine_refuses_before_it_touches_any_shard() {
        let engine = HumanBrainEngine::for_test(
            IngestionGate::frozen("test freeze"),
            "atlas_test_mem_frozen_shard.json",
        );
        let acq = acq();

        for (category, phrase) in [
            ("manual_teach", "a synthetic teaching phrase"),
            ("conversation", "a question"),
            ("site_article", "a headline"),
        ] {
            assert!(
                !engine.record_insight_ok(&acq, category, phrase, "", "").await,
                "a frozen engine must report that nothing landed"
            );
        }
        // The fire-and-forget wrapper, the pair writer and the reward writer are all
        // covered too — `apply_rlhf_feedback` matters most, because it issues its own
        // bare UPDATE and is the field that shielded the contaminated rows from the GC.
        engine
            .record_insight(&acq, "manual_teach", "another phrase", "", "")
            .await;
        assert!(!engine.record_conv_pair(&acq, "q", "a").await);
        assert!(
            engine
                .apply_rlhf_feedback(&acq, "manual_teach", "another phrase", 0.5)
                .await
                .is_err(),
            "a frozen engine must report the refusal, not silently succeed"
        );
    }

    /// Reward validation happens at the write path, before any database work.
    ///
    /// The engine has ZERO shards and the gate is OPEN, so if validation did not run
    /// first, `get_db_index`/`self.dbs[idx]` would panic. Returning `Err` instead proves
    /// the malformed reward was rejected without touching a shard.
    #[tokio::test]
    async fn a_malformed_reward_is_rejected_before_any_io() {
        let engine = HumanBrainEngine::for_test(
            IngestionGate::open(),
            "atlas_test_mem_reward.json",
        );
        let acq = acq();

        for bad in [1.2f32, -1.5, 11.0, f32::NAN, f32::INFINITY] {
            let err = engine
                .apply_rlhf_feedback(&acq, "manual_teach", "a phrase", bad)
                .await
                .expect_err("a malformed reward must be refused");
            assert!(
                err.contains("reward"),
                "the error must name the field: {err}"
            );
        }
    }

    // ── Credentials are configuration, not source ────────────────────────────

    #[test]
    fn the_shard_set_is_named_and_complete_or_absent() {
        assert_eq!(SHARD_ENV.len(), 6, "the shard index is byte-sum % 6");
        assert_eq!(SHARD_ENV[0], "NEON_DB_1");
        assert_eq!(SHARD_ENV[5], "NEON_DB_6");

        let (present, missing) = shard_urls_from_env();
        assert_eq!(present.len() + missing.len(), SHARD_ENV.len());
        // The two sets partition the names: nothing is reported as both set and unset.
        for (index, _) in &present {
            let name = SHARD_ENV[*index];
            assert!(!missing.contains(&name), "{name} reported as present AND missing");
        }
        for name in &missing {
            assert!(SHARD_ENV.contains(name), "unknown name reported missing: {name}");
        }
    }

    /// An incomplete shard set must be REPORTED, never silently defaulted.
    ///
    /// This is the regression test for the removed hardcoded fallbacks: before, a missing
    /// `NEON_DB_*` was invisible because a password lived in the source file.
    ///
    /// WHAT IT NOW ASSERTS. `.env` documents `NEON_DB_1..6` as *intentionally* unset —
    /// the engine is meant to run in LOCAL-ONLY mode with file-backed memory — so
    /// `new()` correctly builds rather than refusing. The invariant that matters is
    /// therefore not "refuse", it is "default nothing": an unset shard URL must leave
    /// that shard EMPTY, and the count of live DB shards must be zero.
    #[test]
    fn an_incomplete_configuration_is_reported_not_defaulted() {
        let (_, missing) = shard_urls_from_env();
        if missing.is_empty() {
            // This environment is fully configured; the local-only path is not reachable
            // here. Asserting anything about refusal would be testing nothing.
            return;
        }
        let engine = HumanBrainEngine::new()
            .expect("an incomplete shard set must still build the local-only engine");
        assert_eq!(
            engine.shard_count(),
            0,
            "missing shard URLs must yield ZERO db shards, never a defaulted one \
             (hardcoded credentials are the regression this test catches)");
    }
}

/// Regression tests for the seed-completeness contract.
///
/// WHY THESE EXIST
/// ---------------
/// The boot seed (`main.rs::seed_conv_pairs`) used to run on every boot and append
/// 45 fresh rows each time, because `record_conv_pair` returned `()` — it could not
/// tell "already written" from "the database was unreachable". These tests pin the
/// boolean contract that makes the `atlas_seed_v1.done` marker safe:
///
///   * in local mode (`0 DB shards`) a write lands, so the boolean is `true`;
///   * a frozen ingestion gate refuses before any I/O, so the boolean is `false`
///     and the seed must NOT mark itself complete.
///
/// If either flips, the marker logic silently breaks and restarts re-seed forever.
#[cfg(test)]
mod seed_contract_tests {
    use super::*;

    fn boot_seed_acq() -> Acquisition {
        Acquisition::internal("boot_seed", Mechanism::BootSeed, 1_700_000_000)
    }

    /// A throwaway memory path unique to one test, so no test can clobber the
    /// operator's real `atlas_local_memory.json`.
    fn temp_memory_path(tag: &str) -> String {
        let pid = std::process::id();
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        std::env::temp_dir()
            .join(format!("atlas_test_mem_{tag}_{pid}_{nanos}.json"))
            .to_string_lossy()
            .into_owned()
    }

    /// Local mode: no DB shards, ingestion open. The write must land and report `true`.
    #[tokio::test]
    async fn record_insight_ok_is_true_in_local_mode() {
        let path = temp_memory_path("insight");
        let engine = HumanBrainEngine::for_test(IngestionGate::open(), &path);
        let landed = engine
            .record_insight_ok(&boot_seed_acq(), "conversation", "hi", "hello", "pair")
            .await;
        let _ = std::fs::remove_file(&path);
        assert!(
            landed,
            "local-mode write must report success, or the seed would never mark complete"
        );
    }

    /// The seed's actual call: a pair's PRIMARY write must report whether it landed.
    #[tokio::test]
    async fn record_conv_pair_reports_primary_write_in_local_mode() {
        let path = temp_memory_path("pair");
        let engine = HumanBrainEngine::for_test(IngestionGate::open(), &path);
        let landed = engine
            .record_conv_pair(&boot_seed_acq(), "what is atlas", "a rust engine")
            .await;
        let _ = std::fs::remove_file(&path);
        assert!(
            landed,
            "record_conv_pair must return the primary write's success so the seed \
             can distinguish 'already written' from 'store unreachable'"
        );
    }

    /// A frozen gate refuses BEFORE any I/O, so both booleans must be `false`.
    /// A frozen engine must never be able to mark itself seeded.
    #[tokio::test]
    async fn frozen_gate_makes_both_writes_report_false() {
        let path = temp_memory_path("frozen");
        let engine = HumanBrainEngine::for_test(IngestionGate::frozen("test freeze"), &path);
        let insight = engine
            .record_insight_ok(&boot_seed_acq(), "conversation", "hi", "hello", "pair")
            .await;
        let pair = engine
            .record_conv_pair(&boot_seed_acq(), "what is atlas", "a rust engine")
            .await;
        let _ = std::fs::remove_file(&path);
        assert!(!insight, "a frozen gate must refuse the insight write");
        assert!(
            !pair,
            "a frozen gate must refuse the pair write — otherwise the boot seed \
             would write the marker with zero rows on disk"
        );
    }
}


