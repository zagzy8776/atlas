// src/brain/brain.rs
// BrainEngine — the cognitive loop and its adapters.
//
// ADDITIVE DESIGN: this wraps the existing pieces (Transformer, 64-dim embedding,
// Neon-backed retrieval) behind the new interfaces. It does not modify or
// replace `human_brain::HumanBrainEngine`. The existing HTTP endpoints keep
// working exactly as before; new `/brain/*` endpoints read this state.
//
// ZERO-RESTRICTION PRINCIPLE: no refusal, filtering, or value-judging anywhere
// in this file. Language model output is passed through verbatim. Physical
// safety (joint/force/estop limits) is a SEPARATE layer added in a later phase.

use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use tokio::sync::{Mutex, RwLock};

use crate::brain::attention::{AttentionCandidate, AttentionManager};
use crate::brain::decision::{self, MemoryDecision, MemoryEvidence, MemorySource, RelevancePolicy};
use crate::brain::goals::{Goal, GoalStatus};
use crate::brain::state::BrainState;
use crate::cognition::planning::{Plan, Planner};
use crate::learning::model::{EmbeddingModel, LanguageModel};
use crate::learning::ActionOutcome;
use crate::knowledge::KnowledgeIndex;
use crate::memory::episodic::{Episode, EpisodicMemory};
use crate::memory::procedural::{ProceduralMemory, Skill};
use crate::memory::retrieval::{MemoryRetriever, RetrievalPolicy, RetrievalResult};
use crate::memory::semantic::PgVectorStore;
use crate::memory::working::WorkingMemory;
use crate::memory::{MemoryKind, MemoryRecord, MemoryStore};
use crate::neural_network::TransformerWeights;
use crate::tools::{Decision, ToolContext, ToolRegistry};
use crate::identity::Identity;
use crate::perception::{Observation, PerceptionStack};
use crate::world::{Belief, WorldModel};

pub(crate) fn now_unix() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Reply-side stop markers (`SPEC-v13-dialogue-corpus`). The local generator has no
/// EOS: `generate_cached` always samples `max_new` tokens, so turn-taking must be
/// learned as "after my answer comes the next speaker tag" — and the generated
/// tail is cut at the first tag instead of being shown to the user. v13 training
/// ends every assistant turn with `\n[END]`, so a well-trained reply ends there;
/// hallucinated `[USER]`/`[SYSTEM]` continuations are the fallback cut.
const REPLY_STOP_MARKERS: [&str; 8] = [
    "[END]",
    "[USER]",
    "[ASSISTANT]",
    "[SYSTEM]",
    "[GOAL]",
    "[TOOLS]",
    "[MEMORY]",
    "[KNOWLEDGE]",
];

fn truncate_at_reply_marker(reply: &str) -> &str {
    let mut cut = reply;
    for m in REPLY_STOP_MARKERS {
        if let Some(i) = cut.find(m) {
            cut = &cut[..i];
        }
    }
    cut
}

/// Truncate a prompt to fit a fixed context window, keeping the TAIL.
///
/// A backend's window is fixed and shared between the prompt and the reply. If a
/// prompt sized for a larger backend — e.g. an external model that then failed,
/// so generation fell back here — fills the window, the KV-cache generator has
/// no slots left and emits ZERO tokens: an empty reply. Dropping tokens from the
/// FRONT preserves the end of the envelope, which is where the actual `[USER]`
/// request and the `[ASSISTANT]` cue live.
///
/// `reserve` is how many of the `seq_len` slots stay free for generation. It is
/// clamped to at least 1 and at most half the window, so a long `max_new`
/// request can never consume the whole window and starve the prompt.
pub(crate) fn fit_prompt_tokens(mut tokens: Vec<usize>, seq_len: usize, max_new: usize) -> Vec<usize> {
    if seq_len == 0 {
        return Vec::new();
    }
    let reserve = max_new.clamp(1, (seq_len / 2).max(1));
    let max_prompt = seq_len.saturating_sub(reserve).max(1);
    if tokens.len() > max_prompt {
        let drop = tokens.len() - max_prompt;
        tokens.drain(0..drop);
    }
    tokens
}

// ─────────────────────────────────────────────────────────────────────────────
// Adapters over existing implementations
// ─────────────────────────────────────────────────────────────────────────────

/// Adapter: existing pure-Rust Transformer as a `LanguageModel`.
pub struct TransformerLanguageModel {
    weights: Arc<Mutex<TransformerWeights>>,
}

impl TransformerLanguageModel {
    pub fn new(weights: Arc<Mutex<TransformerWeights>>) -> Self {
        Self { weights }
    }
}

impl LanguageModel for TransformerLanguageModel {
    fn name(&self) -> &'static str {
        "rust-transformer-v1"
    }

    fn context_length(&self) -> Option<usize> {
        // `try_lock`, not `lock`: this is a cheap capability query and must never block
        // behind a training pass. Reporting `None` while busy is the honest answer —
        // callers treat it as "unknown" and decline to invent a limit.
        self.weights.try_lock().ok().map(|w| w.config.seq_len)
    }

    fn is_available(&self) -> bool {
        // Free means a caller can generate NOW. A training, eval or seed run holds this
        // lock for minutes, and during that window every reply comes back empty — which
        // the routing layer must be able to label "busy" instead of "silent".
        self.weights.try_lock().is_ok()
    }

    fn tokenize(&self, text: &str) -> Vec<usize> {
        match self.weights.try_lock() {
            Ok(w) => w.tokenize(text),
            Err(_) => tokio::task::block_in_place(|| self.weights.blocking_lock().tokenize(text)),
        }
    }

    fn detokenize(&self, ids: &[usize]) -> String {
        match self.weights.try_lock() {
            Ok(w) => w.detokenize(ids),
            Err(_) => tokio::task::block_in_place(|| self.weights.blocking_lock().detokenize(ids)),
        }
    }

    fn generate(&self, prompt: &str, max_new: usize, temperature: f32) -> String {
        // Try the lock immediately first (zero-cost when idle).
        // If locked (training in progress), wait up to 3 s via block_in_place so
        // we don't block a tokio worker thread. After 3 s, give a polite busy reply
        // instead of hanging the HTTP connection indefinitely.
        let tf_opt = match self.weights.try_lock() {
            Ok(guard) => Some(guard),
            Err(_) => tokio::task::block_in_place(|| {
                let handle = tokio::runtime::Handle::current();
                handle.block_on(async {
                    tokio::time::timeout(
                        std::time::Duration::from_secs(3),
                        self.weights.lock(),
                    )
                    .await
                    .ok()
                })
            }),
        };
        let tf = match tf_opt {
            Some(g) => g,
            None => {
                tracing::warn!(
                    "[Transformer] weights locked by training — returning busy reply"
                );
                return "I'm currently training — please ask me again in a moment."
                    .to_string();
            }
        };

        let raw = tf.tokenize(prompt);
        if raw.is_empty() {
            return String::new();
        }
        let raw_len = raw.len();
        let tokens = fit_prompt_tokens(raw, tf.config.seq_len, max_new);
        if tokens.len() < raw_len {
            tracing::warn!(
                "[Transformer] prompt is {} tokens but the context window is {} \
                 — dropped the first {} token(s) to reserve room for the reply \
                 instead of returning an empty answer",
                raw_len,
                tf.config.seq_len,
                raw_len - tokens.len()
            );
        }

        let generated = tf.generate(&tokens, max_new, temperature);
        let new_tokens = &generated[tokens.len()..];
        let reply = truncate_at_reply_marker(&tf.detokenize(new_tokens))
            .trim()
            .to_string();

        let dropped = tf.tokenizer.undecodable_ids(new_tokens);
        if !dropped.is_empty() {
            tracing::warn!(
                "[Transformer] {} of {} generated token(s) were undecodable and \
                 produced no text (first ids: {:?}) — the sampling mask and the \
                 tokenizer vocabulary disagree",
                dropped.len(),
                new_tokens.len(),
                &dropped[..dropped.len().min(5)]
            );
        }
        reply
    }

    fn confidence(&self, text: &str) -> f32 {
        let tf_opt = match self.weights.try_lock() {
            Ok(guard) => Some(guard),
            Err(_) => tokio::task::block_in_place(|| {
                let handle = tokio::runtime::Handle::current();
                handle.block_on(async {
                    tokio::time::timeout(
                        std::time::Duration::from_secs(2),
                        self.weights.lock(),
                    )
                    .await
                    .ok()
                })
            }),
        };
        let tf = match tf_opt {
            Some(g) => g,
            None => return 0.0,
        };
        let tokens = tf.tokenize(text);
        if tokens.is_empty() {
            return 0.0;
        }
        let logits = tf.forward(&tokens);
        crate::neural_network::softmax_max_probability(&logits)
    }
}

/// Adapter: existing hand-rolled 64-dim embedding as an `EmbeddingModel`.
pub struct BuiltinEmbeddingModel;

impl EmbeddingModel for BuiltinEmbeddingModel {
    fn name(&self) -> &'static str {
        "builtin-64d"
    }

    fn dim(&self) -> usize {
        64
    }

    fn embed(&self, text: &str) -> Vec<f32> {
        crate::human_brain::compute_embedding(text)
    }
}

/// Adapter: existing `human_brain` retrieval as a `MemoryStore`.
///
/// Bridges the async Neon engine into the (sync) `MemoryStore` trait by
/// blocking on a fan-in when a Tokio runtime is present. If there is no
/// runtime, it degrades to empty/false rather than panicking.
pub struct BrainMemoryStore {
    engine: Arc<crate::human_brain::HumanBrainEngine>,
}

impl BrainMemoryStore {
    pub fn new(engine: Arc<crate::human_brain::HumanBrainEngine>) -> Self {
        Self { engine }
    }
}

impl MemoryStore for BrainMemoryStore {
    fn name(&self) -> &'static str {
        "neon-human-learning-vectors"
    }

    fn search(&self, query: &str, limit: usize) -> Vec<MemoryRecord> {
        self.search_kind(query, MemoryKind::Semantic, limit)
    }

    fn store(&self, record: &MemoryRecord) -> bool {
        self.store_kind(record.kind, record)
    }
}

impl BrainMemoryStore {
    /// Kind-restricted search. Long-term layers only (working memory lives in
    /// the engine, not the database).
    pub fn search_kind(&self, query: &str, kind: MemoryKind, limit: usize) -> Vec<MemoryRecord> {
        let engine = self.engine.clone();
        let query = query.to_string();
        let kind_col = crate::memory::schema::long_term_column(kind).unwrap_or("semantic");
        let insights = match tokio::runtime::Handle::try_current() {
            Ok(handle) => tokio::task::block_in_place(|| {
                handle.block_on(async move {
                    engine.retrieve_relevant_kind(&query, kind_col, limit).await
                })
            }),
            Err(_) => return Vec::new(),
        };
        insights
            .into_iter()
            .map(|i| MemoryRecord {
                kind,
                key: i.phrase.clone(),
                value: if i.context.is_empty() { i.human_nuance } else { i.context },
                score: i.rl_reward_score,
                timestamp: i.last_updated,
            })
            .collect()
    }

    /// Kind-aware store. Working memory is never persisted, so it reports
    /// `false` without touching the database.
    pub fn store_kind(&self, kind: MemoryKind, record: &MemoryRecord) -> bool {
        let Some(kind_col) = crate::memory::schema::long_term_column(kind) else {
            return false;
        };
        let engine = self.engine.clone();
        let key = record.key.clone();
        let value = record.value.clone();
        let kind_col = kind_col.to_string();
        match tokio::runtime::Handle::try_current() {
            Ok(handle) => {
                tokio::task::block_in_place(|| {
                    handle.block_on(async move {
                        // `store_kind` writes world state, identity and observations. Those
                        // are ATLAS's own inferences and measurements, so the mechanism is
                        // self-derived rather than a caller assertion.
                        let acq = crate::memory::provenance::Acquisition::internal(
                            "brain_store",
                            crate::memory::provenance::Mechanism::InternalInference,
                            crate::human_brain::now_unix(),
                        );
                        engine.record_insight(&acq, &kind_col, &key, &value, "").await;
                    })
                });
                true
            }
            Err(_) => false,
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// BrainEngine
// ─────────────────────────────────────────────────────────────────────────────

/// The cognitive engine. Holds brain state and composes memory, attention,
/// planning, and the language/embedding models.
pub struct BrainEngine {
    state: Mutex<BrainState>,
    working: Mutex<WorkingMemory>,
    /// Phase 2: episodic buffer (what happened, recently).
    episodic: Mutex<EpisodicMemory>,
    /// Phase 2: procedural registry (skills / how-to).
    procedural: Mutex<ProceduralMemory>,
    /// Phase 2: unified relevance-based retrieval across all layers.
    retriever: MemoryRetriever,
    attention: Mutex<AttentionManager>,
    planner: Planner,
    language: Arc<dyn LanguageModel>,
    embedding: Arc<dyn EmbeddingModel>,
    store: Option<Arc<dyn MemoryStore>>,
    next_goal_id: Mutex<u64>,
    active_goal: Mutex<Option<Goal>>,
    experiences: Mutex<Vec<ActionOutcome>>,
    max_recent_events: usize,
    max_experiences: usize,
    /// Upper bound on tokens generated per cognitive turn when memory cannot
    /// answer. The pure-Rust Transformer has no KV cache and recomputes the
    /// full forward pass per token, so generation is expensive; keep this
    /// small. Override with `BRAIN_MAX_NEW_TOKENS`.
    max_new_tokens: usize,
    /// Increment 3: the tools ATLAS can act through (None until attached).
    tools: Option<ToolRegistry>,
    /// SPEC-v14: the ingested knowledge index. `None` keeps the model path
    /// knowledge-free; when attached, up to a few matching passages are offered
    /// to the prompt builder like memory context is.
    knowledge: Option<Arc<RwLock<KnowledgeIndex>>>,
    /// Filesystem/network/db context injected into every tool call.
    tool_ctx: ToolContext,
    /// Upper bound on tool-calling iterations per turn (loop safety).
    max_tool_iters: usize,
    /// How the answer source is chosen: memory vs language model.
    ///
    /// Replaces the old single `min_memory_relevance` floor. One threshold
    /// conflated similarity, sufficiency and reliability; `RelevancePolicy`
    /// separates them and is documented and tested in `brain::decision`.
    relevance: RelevancePolicy,
    /// Increment 5: structured beliefs about the environment.
    world: Mutex<WorldModel>,
    /// Increment 5: the self-model / personality layer.
    identity: Mutex<Identity>,
    /// Increment 5: attached perception models (honest stubs by default).
    perception: PerceptionStack,
}

/// The full outcome of one cognitive turn, including HOW it was answered.
///
/// `source` distinguishes the four paths explicitly, because "we produced a
/// string" is not the same as "the model answered":
///   * `"memory"`        — memory was judged sufficient and answered directly.
///   * `"model+memory"`  — memory was useful context for the language model.
///   * `"model"`         — memory was irrelevant or absent; the model answered.
///   * `"clarification"` — the input was unusable; no model call was made.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct RoutedAnswer {
    pub reply: String,
    /// Memory records retrieved this turn.
    pub memory_used: usize,
    /// Which answer source the relevance policy selected.
    pub decision: MemoryDecision,
    pub source: String,
    /// Confidence where one is meaningful. `0.0` means "not available", NOT "certain".
    pub confidence: f32,
    /// Best memory similarity this turn; 0.0 when no layer could score.
    pub retrieval_strength: f32,
    /// Memories actually supplied to the model as context (never a dump).
    pub memories_supplied: Vec<String>,
    pub ann_used: bool,
    /// The evidence the decision was made from. Recorded so the decision is auditable.
    pub evidence: MemoryEvidence,
}

/// Choose the answer text from a memory record: prefer the value, fall back to
/// the key for very short values.
fn pick_answer_text(value: &str, key: &str) -> String {
    if value.len() > 20 {
        value.to_string()
    } else {
        key.to_string()
    }
}

impl BrainEngine {
    pub fn new(language: Arc<dyn LanguageModel>, embedding: Arc<dyn EmbeddingModel>) -> Self {
        Self {
            state: Mutex::new(BrainState {
                current_time: now_unix(),
                ..BrainState::default()
            }),
            working: Mutex::new(WorkingMemory::default_config()),
            episodic: Mutex::new(EpisodicMemory::default_config()),
            procedural: Mutex::new(ProceduralMemory::with_planner_skills()),
            retriever: MemoryRetriever::new(None),
            attention: Mutex::new(AttentionManager::new()),
            planner: Planner::new(),
            language,
            embedding,
            store: None,
            next_goal_id: Mutex::new(1),
            active_goal: Mutex::new(None),
            experiences: Mutex::new(Vec::new()),
            max_recent_events: 32,
            max_experiences: 256,
            // Increment 4: the bound is 4096 and generation now uses a KV cache
            // (O(1) attention per step, instead of recomputing the whole
            // sequence). The DEFAULT stays at 32 because this was validated on an
            // unoptimised debug build; the release binary is far faster, so raise
            // this freely via BRAIN_MAX_NEW_TOKENS.
            max_new_tokens: std::env::var("BRAIN_MAX_NEW_TOKENS")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(32)
                .clamp(1, 4096),
            tools: None,
            knowledge: None,
            tool_ctx: ToolContext::new(
                std::env::current_dir().unwrap_or_else(|_| std::path::PathBuf::from(".")),
            ),
            max_tool_iters: std::env::var("BRAIN_MAX_TOOL_ITERS")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(4)
                .clamp(1, 16),
            relevance: RelevancePolicy::from_env(),
            world: Mutex::new(WorldModel::new()),
            identity: Mutex::new(Identity::default_atlas()),
            perception: PerceptionStack::stubs(),
        }
    }

    /// Attach a long-term memory store (the Neon-backed adapter).
    pub fn with_store(mut self, store: Arc<dyn MemoryStore>) -> Self {
        self.store = Some(store);
        self
    }

    /// Replace the relevance policy (the answer-source decision).
    pub fn with_relevance_policy(mut self, p: RelevancePolicy) -> Self {
        self.relevance = p;
        self
    }

    /// The active relevance policy (observability).
    pub fn relevance_policy(&self) -> RelevancePolicy {
        self.relevance
    }

    /// Attach the Phase 2 pgvector semantic store, enabling ANN retrieval.
    pub fn with_semantic_store(mut self, store: Arc<PgVectorStore>) -> Self {
        self.retriever = MemoryRetriever::new(Some(store));
        self
    }

    /// Attach the knowledge index (SPEC-v14) so the model path can quote what
    /// ATLAS has read.
    pub fn with_knowledge(mut self, index: Arc<RwLock<KnowledgeIndex>>) -> Self {
        self.knowledge = Some(index);
        self
    }

    /// Replace the retrieval policy (layer limits, strong-match floor).
    pub fn with_retrieval_policy(mut self, policy: RetrievalPolicy) -> Self {
        self.retriever = std::mem::replace(&mut self.retriever, MemoryRetriever::new(None))
            .with_policy(policy);
        self
    }

    pub fn retriever(&self) -> &MemoryRetriever {
        &self.retriever
    }

    pub fn language_model(&self) -> &dyn LanguageModel {
        self.language.as_ref()
    }

    pub fn embedding_model(&self) -> &dyn EmbeddingModel {
        self.embedding.as_ref()
    }

    pub fn memory_store(&self) -> Option<&dyn MemoryStore> {
        self.store.as_deref()
    }

    /// Snapshot of the current brain state.
    ///
    /// Confidence is decayed to the present before returning, so a stale
    /// estimate reports a low value rather than the frozen value from its last
    /// observation.
    pub async fn snapshot_state(&self) -> BrainState {
        let st = self.state.lock().await;
        let mut out = st.clone();
        out.confidence = out.decayed_confidence(now_unix());
        out
    }

    /// Observability snapshot of working memory: (key, value, salience).
    pub async fn working_snapshot(&self) -> Vec<(String, String, f32)> {
        self.working
            .lock()
            .await
            .snapshot()
            .into_iter()
            .map(|s| (s.key, s.value, s.salience))
            .collect()
    }

    /// Recent episodes, newest first (Phase 2 observability).
    pub async fn recent_episodes(&self, limit: usize) -> Vec<Episode> {
        self.episodic.lock().await.recent(limit)
    }

    /// Search the episodic buffer by summary text.
    pub async fn search_episodes(&self, needle: &str, limit: usize) -> Vec<Episode> {
        self.episodic.lock().await.search(needle, limit)
    }

    /// The registered skills (Phase 2 observability).
    pub async fn skills(&self) -> Vec<Skill> {
        self.procedural.lock().await.all()
    }

    /// Register or replace a skill in procedural memory.
    pub async fn register_skill(&self, skill: Skill) {
        self.procedural.lock().await.register(skill);
    }

    /// Record a skill attempt outcome (seeds skill selection).
    pub async fn record_skill_attempt(&self, name: &str, success: bool) -> Option<f32> {
        self.procedural
            .lock()
            .await
            .record_attempt(name, success, now_unix())
    }

    /// Record an event into episodic memory.
    pub async fn remember_event(&self, summary: &str, detail: &str, salience: f32) {
        let mut em = self.episodic.lock().await;
        em.record(Episode::new(summary, detail, now_unix(), salience));
    }

    /// Run a full relevance-based retrieval pass across every memory layer.
    ///
    /// The in-process buffers are snapshotted under their locks and then
    /// released *before* the database is queried, so retrieval never holds a
    /// lock across an await.
    pub async fn retrieve(&self, query: &str) -> RetrievalResult {
        let working_snapshot = self.working.lock().await.clone();
        let episodic_snapshot = {
            let episodic = self.episodic.lock().await;
            EpisodicMemory::from_episodes(
                &episodic.all(),
                episodic.capacity(),
                std::time::Duration::from_secs(24 * 3600),
            )
        };
        let procedural_snapshot = {
            let mut pm = ProceduralMemory::new();
            for skill in self.procedural.lock().await.all() {
                pm.register(skill);
            }
            pm
        };
        self.retriever
            .retrieve(
                query,
                &working_snapshot,
                &episodic_snapshot,
                &procedural_snapshot,
            )
            .await
    }

    /// The active goal, if any.
    pub async fn active_goal(&self) -> Option<Goal> {
        self.active_goal.lock().await.clone()
    }

    /// Recent experiences, newest first.
    pub async fn recent_experiences(&self, limit: usize) -> Vec<ActionOutcome> {
        let exp = self.experiences.lock().await;
        exp.iter().rev().take(limit).cloned().collect()
    }

    // ── Perception → World model → Identity (Increment 5) ────────────────────

    /// Update the world model from a structured observation (no memory writes).
    pub async fn ingest_world(&self, obs: Observation) -> Vec<Belief> {
        let mut world = self.world.lock().await;
        world.observe(&obs)
    }

    /// Full ingestion: working memory + episodic memory + world model.
    pub async fn ingest(&self, obs: Observation) -> Vec<Belief> {
        let summary = obs.summary();
        {
            let mut wm = self.working.lock().await;
            wm.put(
                &format!("obs:{}", obs.modality.as_str()),
                &summary,
                obs.confidence.max(0.3),
            );
        }
        self.remember_event(
            &format!("[OBS:{}] {}", obs.modality.as_str(), summary),
            &summary,
            obs.confidence.max(0.3),
        )
        .await;
        let beliefs = self.ingest_world(obs).await;
        {
            let mut st = self.state.lock().await;
            st.current_time = now_unix();
            st.push_event(
                format!("[WORLD] {} belief(s) updated", beliefs.len()),
                self.max_recent_events,
            );
        }
        beliefs
    }

    /// Run the attached vision model over a frame, then ingest the result.
    pub async fn perceive_vision(&self, frame: &[u8]) -> (Observation, Vec<Belief>) {
        let obs = self.perception.vision_observation(frame, now_unix());
        let beliefs = self.ingest(obs.clone()).await;
        (obs, beliefs)
    }

    /// Run the attached audio model over PCM, then ingest the result.
    pub async fn perceive_audio(&self, pcm: &[f32]) -> (Observation, Vec<Belief>) {
        let obs = self.perception.audio_observation(pcm, now_unix());
        let beliefs = self.ingest(obs.clone()).await;
        (obs, beliefs)
    }

    /// Read the attached sensors, then ingest the result.
    pub async fn perceive_sensors(&self) -> (Observation, Vec<Belief>) {
        let obs = self.perception.sensor_observation(now_unix());
        let beliefs = self.ingest(obs.clone()).await;
        (obs, beliefs)
    }

    pub fn perception_describe(&self) -> serde_json::Value {
        self.perception.describe()
    }

    pub async fn world_view(&self) -> Vec<serde_json::Value> {
        self.world.lock().await.view(now_unix())
    }

    pub async fn world_summary(&self, top: usize) -> String {
        self.world.lock().await.summary(now_unix(), top)
    }

    pub async fn world_len(&self) -> usize {
        self.world.lock().await.len()
    }

    pub async fn world_half_life(&self) -> u64 {
        self.world.lock().await.half_life_secs()
    }

    /// Drop beliefs whose effective confidence has decayed. Returns the count.
    pub async fn forget_stale_beliefs(&self, min_effective: f32) -> usize {
        self.world.lock().await.forget_stale(now_unix(), min_effective)
    }

    /// Record a derived (INFERRED) belief explicitly.
    pub async fn infer_belief(
        &self,
        subject: &str,
        predicate: &str,
        value: serde_json::Value,
        confidence: f32,
    ) -> Belief {
        let mut world = self.world.lock().await;
        world.infer(subject, predicate, value, confidence, "explicit-inference", now_unix())
    }

    pub async fn identity_view(&self) -> serde_json::Value {
        self.identity.lock().await.view()
    }

    pub async fn identity_summary(&self) -> String {
        self.identity.lock().await.summary()
    }

    /// Revise the identity. `kind` ∈ {self, preference, value, trait}.
    pub async fn identity_set(&self, kind: &str, key: String, value: String) -> u64 {
        let mut id = self.identity.lock().await;
        match kind {
            "self" => id.set_self_property(key, value),
            "preference" => id.set_preference(key, value),
            "value" => id.add_value(value),
            "trait" => id.add_trait(value),
            _ => id.revision,
        }
    }

    // ── Cognitive loop ───────────────────────────────────────────────────────

    /// Record an observation into state + working memory (perception edge).
    pub async fn observe(&self, source: &str, content: &str) {
        let salience = match source {
            "speech" | "user" => 0.9,
            "vision" => 0.7,
            _ => 0.5,
        };
        {
            let mut wm = self.working.lock().await;
            wm.put(&format!("obs:{}", source), content, salience);
        }
        // Phase 2: every observation is also an episodic event.
        self.remember_event(&format!("[OBSERVE:{}] {}", source, content), content, salience)
            .await;
        {
            let mut st = self.state.lock().await;
            st.current_time = now_unix();
            st.push_event(
                format!("[OBSERVE:{}] {}", source, content),
                self.max_recent_events,
            );
            // State-estimate confidence is a recency signal: reinforce it with
            // this observation's salience, decayed for elapsed time. The previous
            // `confidence += 0.02` was a blind, content-free counter that grew
            // monotonically toward 1.0 and never responded to evidence.
            st.reinforce_confidence(salience, now_unix());
        }
        // Increment 5: a text observation also becomes a world-model belief.
        let obs = Observation::note(source, content, salience);
        let _ = self.ingest_world(obs).await;
    }

    /// Run attention selection and write the focus into brain state.
    pub async fn attend(&self, extra: Option<AttentionCandidate>) -> Option<String> {
        let mut cands: Vec<AttentionCandidate> = {
            let wm = self.working.lock().await;
            wm.snapshot()
                .into_iter()
                .map(|s| AttentionCandidate {
                    source: s.key.strip_prefix("obs:").unwrap_or(&s.key).to_string(),
                    target: s.value,
                    weight: s.salience,
                })
                .collect()
        };
        if let Some(c) = extra {
            cands.push(c);
        }
        let focus = self.attention.lock().await.select(&cands);
        let mut st = self.state.lock().await;
        st.attention_target = focus.clone();
        focus
    }

    /// Think about a message. Thin wrapper over `think_routed`.
    pub async fn think(&self, message: &str) -> (String, usize, f32) {
        let a = self.think_routed(message).await;
        (a.reply, a.memory_used, a.confidence)
    }

    /// Think, and report HOW the answer was produced.
    ///
    /// Flow: perceive/parse -> memory retrieval -> relevance evaluation ->
    /// decision -> act. **Memory is evidence, never automatically the answer:**
    /// only a layer that can produce a real similarity score may be judged
    /// sufficient (see `brain::decision`).
    ///
    /// ZERO-RESTRICTION: generation output is never filtered or refused.
    pub async fn think_routed(&self, message: &str) -> RoutedAnswer {
        // Phase 2 path: relevance-ranked retrieval across every layer.
        let retrieval = self.retrieve(message).await;
        let mut memory_used = retrieval.long_term();

        // Legacy path (only when phase-2 retrieval found nothing) so existing
        // deployments keep identical behaviour.
        let legacy: Vec<MemoryRecord> = if retrieval.has_memory() {
            Vec::new()
        } else {
            match &self.store {
                Some(store) => store.search(message, 8),
                None => Vec::new(),
            }
        };
        memory_used += legacy.len();

        {
            let mut wm = self.working.lock().await;
            wm.put("turn:last_user", message, 0.95);
        }

        // ── Answer-source decision ────────────────────────────────────────────
        // "Memory exists" is NOT "memory answers the question". Build the
        // evidence, let the relevance policy decide, then act. Crucially, only a
        // layer that can produce a REAL similarity score may be judged
        // sufficient — procedural/episodic/working/legacy cannot score, so they
        // are context at best.
        let (evidence_source, best_similarity, best_text) =
            if let Some(s) = retrieval.semantic.first() {
                (
                    MemorySource::Semantic,
                    Some(retrieval.retrieval_strength.max(0.0)),
                    pick_answer_text(&s.record.value, &s.record.key),
                )
            } else if let Some(r) = legacy.first() {
                // A legacy scan has NO similarity score, so it can never be
                // sufficient — it is context at best. This branch previously returned
                // `Some(0.95)`, a fabricated score: every legacy hit was then judged
                // "sufficient" and answered FROM MEMORY, bypassing the model entirely
                // (and breaking `unscored_*_memory_*` in the process). `LegacyScan`
                // + `None` is what the policy contract in `brain::decision` requires.
                (MemorySource::LegacyScan, None, pick_answer_text(&r.value, &r.key))
            } else if let Some(r) = retrieval.procedural.first() {
                (MemorySource::Procedural, None, pick_answer_text(&r.value, &r.key))
            } else if let Some(r) = retrieval.episodic.first() {
                (MemorySource::Episodic, None, pick_answer_text(&r.value, &r.key))
            } else if let Some(r) = retrieval.working.first() {
                (MemorySource::Working, None, pick_answer_text(&r.value, &r.key))
            } else {
                (MemorySource::Semantic, None, String::new())
            };

        let evidence = MemoryEvidence {
            best_similarity,
            source: evidence_source,
            hits: retrieval.total() + legacy.len(),
            best_answer_len: best_text.chars().count(),
            query_quality: decision::query_quality(message),
        };
        let decision = self.relevance.decide(&evidence);

        let mut memories_supplied: Vec<String> = Vec::new();
        let (reply, confidence, source) = match decision {
            MemoryDecision::AnswerFromMemory => (best_text, best_similarity.unwrap_or(0.0), "memory"),
            MemoryDecision::AskClarification => (
                "I could not parse that request. Could you rephrase it?".to_string(),
                0.0,
                "clarification",
            ),
            _ => {
                // Model path. Attach BOUNDED memory context only when the decision
                // says the memory is useful, and record exactly what was supplied.
                let context = if decision.supplies_memory() {
                    let (ctx, ids) = self.memory_context(&retrieval, &legacy).await;
                    memories_supplied = ids;
                    ctx
                } else {
                    String::new()
                };
                let knowledge_ctx = self.knowledge_context(message, 1).await;
                let prompt = self.build_prompt(message, &context, &knowledge_ctx).await;
                let generated = self.language.generate(&prompt, self.max_new_tokens, 0.9);
                // An empty reply has three causes: a prompt that filled the window,
                // tokens the tokenizer cannot render, or the weights being held by a
                // training run. Only the last is CONTENTION — and returning "" for it
                // made an engine that was merely BUSY look like one refusing to talk.
                // Probe the backend: if it is still unavailable, say so in words.
                let is_unreadable = {
                    let total = generated.chars().count();
                    if total == 0 {
                        true
                    } else {
                        let valid = generated.chars().filter(|c| c.is_alphanumeric() || c.is_ascii_punctuation() || c.is_whitespace()).count();
                        (valid as f32 / total as f32) < 0.60
                    }
                };
                let mut generated_substituted = false;
                let generated = if generated.trim().is_empty() && !self.language.is_available() {
                    "ATLAS is training right now, so the model weights are locked and this \
                     turn could not be generated. Ask again in a few seconds — this is \
                     contention, not a refusal."
                        .to_string()
                } else if (generated.trim().is_empty() || is_unreadable) && !best_text.trim().is_empty() {
                    generated_substituted = true;
                    best_text.trim().to_string()
                } else {
                    generated.trim().to_string()
                };
                // Confidence comes from the ACTIVE backend. A remote backend
                // honestly reports 0.0 when it has no probability to give.
                let conf = self.language.confidence(&prompt);
                // Abstention gate: if confidence is too low and no strong memory to fall back on, abstain
                let needs_abstain = if decision.supplies_memory() {
                    conf < self.relevance.model_confidence_with_context && generated.trim().is_empty()
                } else {
                    conf < self.relevance.model_confidence_threshold && generated.trim().is_empty()
                };
                if needs_abstain && generated.trim().is_empty() && best_text.trim().is_empty() {
                    let reply = "I don't have enough information to answer that confidently.".to_string();
                    let src = if decision.supplies_memory() { "model+memory" } else { "model" };
                    (reply, conf, src)
                } else if needs_abstain && !best_text.trim().is_empty() && generated.trim().is_empty() {
                    let src = if decision.supplies_memory() { "model+memory" } else { "memory" };
                    (best_text.trim().to_string(), conf.max(best_similarity.unwrap_or(0.0)), src)
                } else {
                    // A substituted memory text must not present as model output:
                    // the teacher-write guard in /brain/chat stores every
                    // source-containing-"model" reply from a remote-served turn, so
                    // "model" here would record a memory hit as if the teacher said
                    // it (provenance lie, and self-poisoning adjacent).
                    let src = if generated_substituted {
                        "memory-substitute"
                    } else if decision.supplies_memory() {
                        "model+memory"
                    } else {
                        "model"
                    };
                    (generated.trim().to_string(), conf, src)
                }
            }
        };

        let think_summary = format!(
            "[THINK] msg='{}' memory_used={} source={} ann={}",
            truncate(message, 80),
            memory_used,
            source,
            retrieval.ann_used
        );
        {
            let mut st = self.state.lock().await;
            st.current_time = now_unix();
            st.push_event(think_summary.clone(), self.max_recent_events);
        }
        // Phase 2: the turn itself becomes an episode.
        self.remember_event(&think_summary, &reply, 0.6).await;

        RoutedAnswer {
            reply,
            memory_used,
            decision,
            source: source.to_string(),
            confidence,
            retrieval_strength: best_similarity.unwrap_or(0.0),
            memories_supplied,
            ann_used: retrieval.ann_used,
            evidence,
        }
    }

    /// BOUNDED memory context for a model prompt. Returns `(text, ids)`.
    ///
    /// This exists so a routed call never receives a memory dump: it takes at
    /// most `MAX_CONTEXT_MEMORIES` records, truncates each, and returns the
    /// record keys so the caller can RECORD which memories were actually supplied.
    async fn memory_context(
        &self,
        retrieval: &RetrievalResult,
        legacy: &[MemoryRecord],
    ) -> (String, Vec<String>) {
        // Sized to the 192-token prompt budget (see build_prompt): [MEMORY] +
        // [KNOWLEDGE] + [SYSTEM] + the request must fit TOGETHER, or the budget
        // drops whole sections — the pre-fix failure mode. 2 × 120 chars ≈ 90
        // tokens; generous hits get clipped by build_prompt, never vanished.
        const MAX_CONTEXT_MEMORIES: usize = 2;
        const MAX_CHARS_PER_MEMORY: usize = 120;

        let mut lines: Vec<String> = Vec::new();
        let mut ids: Vec<String> = Vec::new();

        let mut push = |key: &str, value: &str, lines: &mut Vec<String>, ids: &mut Vec<String>| {
            if lines.len() >= MAX_CONTEXT_MEMORIES || ids.iter().any(|k| k == key) {
                return;
            }
            let text = pick_answer_text(value, key);
            if text.trim().is_empty() {
                return;
            }
            ids.push(key.to_string());
            lines.push(format!("- {}", truncate(&text, MAX_CHARS_PER_MEMORY)));
        };

        for s in retrieval.semantic.iter() {
            push(&s.record.key, &s.record.value, &mut lines, &mut ids);
        }
        for r in legacy.iter() {
            push(&r.key, &r.value, &mut lines, &mut ids);
        }
        for r in retrieval.procedural.iter() {
            push(&r.key, &r.value, &mut lines, &mut ids);
        }
        for r in retrieval.episodic.iter() {
            push(&r.key, &r.value, &mut lines, &mut ids);
        }
        for r in retrieval.working.iter() {
            push(&r.key, &r.value, &mut lines, &mut ids);
        }

        if lines.is_empty() {
            (String::new(), Vec::new())
        } else {
            (
                format!("Relevant memory (bounded, {} item(s)):\n{}", lines.len(), lines.join("\n")),
                ids,
            )
        }
    }

    /// Top knowledge passages for the query (SPEC-v14), rendered as one bounded
    /// string. Each passage is clipped so a few hits cannot swallow the prompt
    /// budget. Empty when no index is attached or nothing matches.
    async fn knowledge_context(&self, query: &str, k: usize) -> String {
        let Some(index) = &self.knowledge else {
            return String::new();
        };
        if query.trim().is_empty() {
            return String::new();
        }
        let hits = index.read().await.search(query, k);
        if hits.is_empty() {
            return String::new();
        }
        let lines: Vec<String> = hits
            .iter()
            .map(|h| format!("- {}", truncate(&h.text, 150)))
            .collect();
        format!(
            "Relevant knowledge ({} passage(s)):\n{}",
            lines.len(),
            lines.join("\n")
        )
    }

    /// Cost of a string in the SERVING tokenizer's tokens — the unit the window
    /// and this budget actually speak. Falls back to bytes when the backend has
    /// no window (the budget is usize::MAX there, so the unit never matters).
    fn token_count(&self, s: &str) -> usize {
        if self.language.context_length().is_none() {
            return s.len();
        }
        match self.language.tokenize(s).len() {
            0 => s.len().div_ceil(4).max(1),
            n => n,
        }
    }

    /// Longest char-prefix of `s` worth at most `max_tokens` — the graceful end
    /// of the budget: a section that cannot fit whole is clipped to what does,
    /// never silently vanished. Measured with the real tokenizer, because BPE is
    /// not prefix-consistent (a prefix can re-merge differently), and a PREFIX —
    /// not a detokenized id-slice — so the `[MEMORY]` head stays readable no
    /// matter how the backend's detokenizer behaves. No-op on backends with no
    /// window.
    fn clip_to_tokens(&self, s: &str, max_tokens: usize) -> String {
        if max_tokens == 0 || self.language.context_length().is_none() {
            return s.to_string();
        }
        if self.token_count(s) <= max_tokens {
            return s.to_string();
        }
        let mut lo = 1usize;
        let mut hi = s.len();
        let mut best = 0usize;
        while lo <= hi {
            let mut mid = (lo + hi) / 2;
            while mid > 0 && !s.is_char_boundary(mid) {
                mid -= 1;
            }
            if mid == 0 {
                break;
            }
            if self.token_count(&s[..mid]) <= max_tokens {
                best = mid;
                lo = mid + 1;
            } else {
                hi = mid - 1;
            }
        }
        s[..best].to_string()
    }

    /// Context envelope for a routed model call: identity, goal, relevant memory,
    /// then the request. Deliberately bounded and explicit.
    async fn build_prompt(&self, message: &str, memory_context: &str, knowledge_context: &str) -> String {
        let identity = { self.state.lock().await.robot_identity.clone() };
        let goal = {
            let g = self.active_goal.lock().await;
            g.as_ref().map(|goal| match &goal.target {
                Some(t) => format!("{} ({})", goal.kind, t),
                None => goal.kind.clone(),
            })
        };
        let tools = self
            .tools
            .as_ref()
            .map(|t| t.names().join(", "))
            .filter(|s| !s.is_empty());

        // ── Budget ───────────────────────────────────────────────────────────────
        // WHY THIS IS BUDGETED AT ALL
        // ---------------------------
        // The serving model has a 256-token window (`brain_weights.bin`: seq_len=256).
        // `generate_cached` caches the prompt until the cache reaches `seq_len` and then
        // exits its generation loop on the first iteration — so a prompt of 256+ tokens
        // produces ZERO generated tokens and an empty reply, silently.
        //
        // UNITS: costs are counted in TOKENS of the serving tokenizer. The served
        // weights carry the learned 16k BPE (15,744 merges, ~3.7 chars/token), so an
        // earlier revision that budgeted BYTES under-admitted ~3.7x and silently
        // dropped every optional section — [MEMORY]/[KNOWLEDGE]/[TOOLS] never reached
        // the model. Byte-counting was only correct while the tokenizer was the empty
        // byte-level one (ONE TOKEN = ONE BYTE); that era is documented here so it is
        // not rediscovered the same way.
        //
        // So: keep three quarters of the window for the prompt and reserve the rest for the
        // reply, then admit each optional section only while budget remains.
        let budget = match self.language.context_length() {
            Some(ctx) => ctx.saturating_mul(3) / 4,
            // Unknown window: do NOT invent a limit for a model we know nothing about.
            // `usize::MAX` reproduces the previous un-budgeted behaviour exactly.
            None => usize::MAX,
        };

        // The request and the cue to answer are never optional.
        let tail = format!("[USER] {message}\n[ASSISTANT]");
        let mut remaining = budget.saturating_sub(self.token_count(&tail));

        // Canonical order is preserved below; the priority number decides only what is
        // dropped first when space runs out. Lower priority = dropped sooner.
        //
        // [TOOLS] is priority 0 because it is by far the largest section — eleven names,
        // 141 bytes, 55% of the entire window — and the least useful to THIS model. A tool
        // list exists so a large model can emit tool-call syntax, which a 50M byte-level
        // model has no way to have learned. Tools are invoked structurally by the harness,
        // not by the model reading a list.
        let mut sections: Vec<(u8, String)> = Vec::new();
        sections.push((
            3,
            format!(
                "[SYSTEM] You are {identity}, an autonomous cognitive agent. \
                 Answer the request directly and completely."
            ),
        ));
        if let Some(g) = goal {
            sections.push((1, format!("[GOAL] {g}")));
        }
        if let Some(t) = tools {
            sections.push((0, format!("[TOOLS] {t}")));
        }
        if !memory_context.is_empty() {
            sections.push((2, format!("[MEMORY] {memory_context}")));
        }
        // Same priority tier as memory: knowledge and memory are both evidence
        // of equal standing, dropped by the budget in insertion order.
        if !knowledge_context.is_empty() {
            sections.push((2, format!("[KNOWLEDGE] {knowledge_context}")));
        }

        // Decide inclusion by priority, then emit in canonical order so the envelope still
        // reads the way it always has.
        let mut by_priority: Vec<usize> = (0..sections.len()).collect();
        by_priority.sort_by_key(|&i| std::cmp::Reverse(sections[i].0));
        let mut keep = vec![false; sections.len()];
        let mut dropped: Vec<String> = Vec::new();
        let mut clipped: Vec<String> = Vec::new();
        for i in by_priority {
            let name = sections[i].1.split(' ').next().unwrap_or("[?]").to_string();
            let cost = self.token_count(&sections[i].1) + 1; // + the section newline
            if cost <= remaining {
                remaining -= cost;
                keep[i] = true;
                continue;
            }
            // CLIP, DON'T DROP: a truncated section still reaches the model; a
            // vanished one is indistinguishable from an empty memory store —
            // which is exactly how "context" silently never arrived pre-fix.
            if remaining >= 5 {
                let shortened = self.clip_to_tokens(&sections[i].1, remaining - 1);
                let clip_cost = self.token_count(&shortened) + 1;
                if !shortened.trim().is_empty() && clip_cost <= remaining {
                    remaining -= clip_cost;
                    sections[i].1 = shortened;
                    keep[i] = true;
                    clipped.push(name);
                    continue;
                }
            }
            dropped.push(name);
        }
        if (!dropped.is_empty() || !clipped.is_empty()) && budget != usize::MAX {
            tracing::debug!(
                "[Prompt] {} dropped, {} clipped to fit the {}-token window: dropped=[{}] clipped=[{}]",
                dropped.len(),
                clipped.len(),
                budget,
                dropped.join(", "),
                clipped.join(", ")
            );
        }

        let mut p = String::new();
        for (i, (_, text)) in sections.iter().enumerate() {
            if keep[i] {
                p.push_str(text);
                p.push('\n');
            }
        }
        p.push_str(&tail);
        p
    }

    /// Create + activate a goal, then plan it. Returns the plan.
    pub async fn set_goal(
        &self,
        kind: &str,
        target: Option<String>,
        destination: Option<String>,
        constraints: Vec<String>,
    ) -> Plan {
        let id = {
            let mut g = self.next_goal_id.lock().await;
            let id = *g;
            *g += 1;
            id
        };

        let mut goal = Goal::new(id, kind, now_unix());
        goal.target = target;
        goal.destination = destination;
        goal.constraints = constraints;
        goal.transition(GoalStatus::Active);

        let plan = self.planner.plan(&goal);
        {
            let mut st = self.state.lock().await;
            st.current_goal = Some(format!("{} (id {})", goal.kind, goal.id));
            st.active_task = plan.steps.first().map(|s| s.skill.clone());
            st.push_event(
                format!("[GOAL] {} id={} → {} steps", goal.kind, goal.id, plan.steps.len()),
                self.max_recent_events,
            );
        }
        if let Some(first) = plan.steps.first() {
            let mut wm = self.working.lock().await;
            wm.put("task:active", &first.skill, 0.85);
        }
        // A finished goal is terminal and can no longer be acted upon, so a new
        // goal simply replaces it (otherwise the engine would keep pointing at a
        // completed goal and replan would operate on it).
        let mut slot = self.active_goal.lock().await;
        if slot.as_ref().map(|g| g.status.is_terminal()).unwrap_or(true) {
            *slot = Some(goal);
        } else {
            // Superseding a still-active goal is a deliberate, recorded event.
            if let Some(old) = slot.replace(goal.clone()) {
                drop(slot);
                let mut st = self.state.lock().await;
                st.push_event(
                    format!("[GOAL] id={} superseded by id={}", old.id, goal.id),
                    self.max_recent_events,
                );
            }
        }
        plan
    }

    /// Re-plan the active goal after a contradiction/observation.
    ///
    /// Returns `None` when there is no goal or the goal is already terminal —
    /// a finished goal has nothing left to plan.
    pub async fn replan(&self, step_index: usize, contradiction: &str) -> Option<Plan> {
        let goal = self.active_goal.lock().await.clone()?;
        if goal.status.is_terminal() {
            return None;
        }
        let plan = self.planner.replan(&goal, step_index, contradiction);
        let mut st = self.state.lock().await;
        st.push_event(
            format!("[REPLAN] step={} reason='{}'", step_index, contradiction),
            self.max_recent_events,
        );
        Some(plan)
    }

    /// Record an action result (act → feedback → learn).
    pub async fn record_experience(
        &self,
        action: &str,
        success: bool,
        after: &str,
        failure_reason: Option<String>,
    ) -> ActionOutcome {
        let before = {
            let st = self.state.lock().await;
            format!("goal={:?} attention={:?}", st.current_goal, st.attention_target)
        };
        let goal = self
            .active_goal
            .lock()
            .await
            .as_ref()
            .map(|g| g.kind.clone())
            .unwrap_or_else(|| "none".to_string());

        let exp = ActionOutcome::new(before, goal, action, after, success, failure_reason, now_unix());
        {
            let mut exps = self.experiences.lock().await;
            exps.push(exp.clone());
            if exps.len() > self.max_experiences {
                let overflow = exps.len() - self.max_experiences;
                exps.drain(0..overflow);
            }
        }
        // Phase 2: every action outcome is an episodic event. Failed actions are
        // slightly more salient — failures carry more to learn from.
        {
            let summary = format!(
                "[ACT] {} → {}",
                action,
                if success { "success" } else { "failure" }
            );
            let detail = if after.is_empty() {
                exp.failure_reason.clone().unwrap_or_default()
            } else {
                after.to_string()
            };
            let mut em = self.episodic.lock().await;
            em.record(Episode::new(summary, detail, exp.timestamp, if success { 0.7 } else { 0.8 }));
        }
        let mut st = self.state.lock().await;
        st.current_time = now_unix();
        st.active_skill = Some(action.to_string());
        st.push_event(
            format!("[ACT] {} → {}", action, if success { "success" } else { "failure" }),
            self.max_recent_events,
        );
        exp
    }

    /// Mark the active goal completed/failed and clear task pointers.
    pub async fn finish_goal(&self, success: bool) -> bool {
        let mut guard = self.active_goal.lock().await;
        let Some(goal) = guard.as_mut() else {
            return false;
        };
        let next = if success { GoalStatus::Completed } else { GoalStatus::Failed };
        if !goal.transition(next) {
            // Already terminal — nothing to finish.
            return false;
        }
        let id = goal.id;
        drop(guard);
        {
            let mut wm = self.working.lock().await;
            wm.remove("task:active");
        }
        let mut st = self.state.lock().await;
        st.current_goal = None;
        st.active_task = None;
        st.push_event(
            format!("[GOAL] id={} {}", id, if success { "completed" } else { "failed" }),
            self.max_recent_events,
        );
        true
    }

    // ── Tool-using cognition (Increment 3) ───────────────────────────────────

    /// Attach the tool registry + execution context.
    pub fn with_tools(mut self, tools: ToolRegistry, ctx: ToolContext) -> Self {
        self.tools = Some(tools);
        self.tool_ctx = ctx;
        self
    }

    /// Names of the registered tools (empty when none attached).
    pub fn tool_names(&self) -> Vec<String> {
        self.tools.as_ref().map(|t| t.names()).unwrap_or_default()
    }

    /// One reasoning step: prefer an explicit tool call, else answer normally.
    async fn decide(&self, message: &str, transcript: &[String]) -> Decision {
        // With tool results in hand, we are ready to answer.
        if !transcript.is_empty() {
            return Decision::Respond { content: String::new() };
        }
        let names = self.tool_names();
        if !names.is_empty() {
            if let Some(d) = crate::tools::infer_from_text(message, &names) {
                return d;
            }
        }
        // No capability requested → memory-first answer (or generation).
        let (reply, _, _) = self.think(message).await;
        Decision::Respond { content: reply }
    }

    /// Full perceive → recall → reason → act → learn turn.
    ///
    /// The model *decides*, the registry *acts*, results feed back, and every
    /// step is recorded as an episode + experience so behaviour improves.
    pub async fn process(&self, message: &str) -> ProcessOutcome {
        self.observe("user", message).await;
        let _ = self
            .attend(Some(AttentionCandidate {
                source: "user".to_string(),
                target: message.to_string(),
                weight: 1.0,
            }))
            .await;

        let retrieval = self.retrieve(message).await;
        let memory_used = retrieval.long_term();
        let retrieval_strength = retrieval.retrieval_strength;

        let mut steps: Vec<ProcessStep> = Vec::new();
        let mut transcript: Vec<String> = Vec::new();
        let mut iterations = 0usize;

        for i in 0..self.max_tool_iters {
            iterations = i + 1;
            let decision = self.decide(message, &transcript).await;
            match decision {
                Decision::CallTool { tool, args, reason, .. } => {
                    let started = std::time::Instant::now();
                    let result = match &self.tools {
                        Some(reg) => reg.execute(&tool, args, &self.tool_ctx).await,
                        None => Err(crate::tools::ToolError::fatal("no tool registry attached")),
                    };
                    let elapsed_ms = started.elapsed().as_millis();
                    match result {
                        Ok(out) => {
                            let text = out.as_text();
                            self.remember_event(&format!("[TOOL] {} ok", tool), &truncate(&text, 500), 0.7).await;
                            let _ = self.record_experience(&format!("tool:{tool}"), true, &truncate(&text, 200), None).await;
                            transcript.push(format!("Tool `{tool}` returned:\n{}", truncate(&text, 2000)));
                            steps.push(ProcessStep { index: i, decision: "call_tool".into(), tool: Some(tool), reason: Some(reason), ok: Some(true), output: Some(truncate(&text, 2000)), error: None, elapsed_ms });
                        }
                        Err(e) => {
                            self.remember_event(&format!("[TOOL] {} failed", tool), &e.message, 0.8).await;
                            let _ = self.record_experience(&format!("tool:{tool}"), false, "", Some(e.message.clone())).await;
                            transcript.push(format!("Tool `{tool}` failed: {}", e.message));
                            steps.push(ProcessStep { index: i, decision: "call_tool".into(), tool: Some(tool), reason: Some(reason), ok: Some(false), output: None, error: Some(e.message), elapsed_ms });
                        }
                    }
                }
                Decision::CreatePlan { goal, steps: plan_steps } => {
                    let plan = self.set_goal(&goal, None, None, Vec::new()).await;
                    let reply = format!(
                        "Planned goal `{}` ({} step(s)): {}",
                        goal,
                        plan.steps.len(),
                        plan_steps.join("; ")
                    );
                    steps.push(ProcessStep { index: i, decision: "create_plan".into(), tool: None, reason: None, ok: Some(true), output: Some(reply.clone()), error: None, elapsed_ms: 0 });
                    return ProcessOutcome { reply, final_decision: "create_plan".to_string(), iterations, memory_used, retrieval_strength, steps };
                }
                Decision::AskClarification { question } => {
                    steps.push(ProcessStep { index: i, decision: "ask_clarification".into(), tool: None, reason: None, ok: Some(true), output: Some(question.clone()), error: None, elapsed_ms: 0 });
                    return ProcessOutcome { reply: question, final_decision: "ask_clarification".to_string(), iterations, memory_used, retrieval_strength, steps };
                }
                Decision::Respond { content } => {
                    let reply = if transcript.is_empty() {
                        content
                    } else {
                        self.synthesize(message, &transcript).await
                    };
                    self.remember_event(&format!("[REPLY] {}", truncate(message, 80)), &truncate(&reply, 500), 0.6).await;
                    steps.push(ProcessStep { index: i, decision: "respond".into(), tool: None, reason: None, ok: Some(true), output: Some(truncate(&reply, 2000)), error: None, elapsed_ms: 0 });
                    return ProcessOutcome { reply, final_decision: "respond".to_string(), iterations, memory_used, retrieval_strength, steps };
                }
            }
        }

        // Exhausted the tool budget → answer with whatever we collected.
        let reply = self.synthesize(message, &transcript).await;
        ProcessOutcome { reply, final_decision: "respond".to_string(), iterations, memory_used, retrieval_strength, steps }
    }

    /// Fold tool results into the final answer.
    ///
    /// Deliberately NON-generative: the tool output *is* the answer, and the
    /// pure-Rust Transformer is (a) untrained and (b) has no KV cache, so
    /// generating prose here would add latency and noise without adding meaning.
    /// Once Increment 4 lands real training + a KV cache, this can optionally
    /// summarise instead of echo.
    async fn synthesize(&self, message: &str, transcript: &[String]) -> String {
        if transcript.is_empty() {
            return String::new();
        }
        let context = transcript.join("\n\n");
        let head = format!("Results for: {}", truncate(message, 120));
        let mut out = format!("{head}\n\n{}", truncate(&context, 4000));
        // Increment 5: ground the answer in what the world model currently believes.
        let world = self.world_summary(4).await;
        if !world.is_empty() {
            out.push_str(&format!("\n\nWorld model: {}", truncate(&world, 600)));
        }
        out
    }
}

/// One step of the reasoning/acting loop (observability).
#[derive(Debug, Clone, serde::Serialize)]
pub struct ProcessStep {
    pub index: usize,
    /// Decision kind taken at this step ("call_tool" | "respond" | ...).
    pub decision: String,
    pub tool: Option<String>,
    pub reason: Option<String>,
    pub ok: Option<bool>,
    pub output: Option<String>,
    pub error: Option<String>,
    pub elapsed_ms: u128,
}

/// The result of a full `process` turn.
#[derive(Debug, Clone, serde::Serialize)]
pub struct ProcessOutcome {
    pub reply: String,
    pub final_decision: String,
    pub iterations: usize,
    pub memory_used: usize,
    pub retrieval_strength: f32,
    pub steps: Vec<ProcessStep>,
}

fn truncate(s: &str, max: usize) -> String {
    if s.chars().count() <= max {
        s.to_string()
    } else {
        let mut out: String = s.chars().take(max).collect();
        out.push('…');
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::MemoryKind;

    /// A prompt that already fits the window is passed through UNCHANGED.
    #[test]
    fn fit_prompt_keeps_a_prompt_that_fits() {
        let toks = vec![1usize, 2, 3, 4];
        assert_eq!(fit_prompt_tokens(toks.clone(), 256, 256), toks);
        assert_eq!(fit_prompt_tokens(toks.clone(), 256, 32), toks);
    }

    /// An overflowing prompt keeps the TAIL — the `[USER]` line and the
    /// `[ASSISTANT]` cue — and leaves room for generation, instead of filling
    /// the cache and emitting ZERO tokens.
    #[test]
    fn fit_prompt_drops_from_the_front_and_reserves_reply_room() {
        // A 300-token prompt into a 256-token window, asking for 256 new tokens.
        let toks: Vec<usize> = (0..300).collect();
        let out = fit_prompt_tokens(toks, 256, 256);
        // Half the window is reserved, so the prompt is capped at 128.
        assert_eq!(out.len(), 128, "prompt must leave room for the reply");
        // The tail survives; the head is gone.
        assert_eq!(out.last(), Some(&299));
        assert_eq!(out.first(), Some(&172));
    }

    /// A small `max_new` reserves proportionally less, keeping more prompt.
    #[test]
    fn fit_prompt_reserve_tracks_max_new() {
        let toks: Vec<usize> = (0..300).collect();
        let out = fit_prompt_tokens(toks, 256, 32);
        assert_eq!(out.len(), 224);
        assert_eq!(out.last(), Some(&299));
    }

    /// Degenerate windows and a zero `max_new` must not panic or return nothing
    /// when the prompt itself is valid.
    #[test]
    fn fit_prompt_handles_degenerate_inputs() {
        assert!(fit_prompt_tokens(vec![1, 2, 3], 0, 10).is_empty());
        let out = fit_prompt_tokens(vec![7, 8, 9, 10], 4, 0);
        assert_eq!(out, vec![8, 9, 10], "max_new=0 still reserves one slot");
    }

    /// v13 turn-taking: the generator has no EOS, so the reply is cut at the first
    /// learned speaker tag instead of showing the hallucinated continuation.
    #[test]
    fn reply_truncates_at_first_stop_marker() {
        // Raw cut: the trailing "\n" survives here — the caller's .trim() drops it.
        assert_eq!(
            truncate_at_reply_marker("Yes, I can help.\n[END]"),
            "Yes, I can help.\n"
        );
        // Fallback cut when no [END] was emitted: the next turn's tag.
        assert_eq!(
            truncate_at_reply_marker("Tope.\n[USER] And then what?"),
            "Tope.\n"
        );
        // Doc-boundary variant: the next document's [SYSTEM] arrives without a newline.
        assert_eq!(
            truncate_at_reply_marker("Because it rains[SYSTEM] You are Atlas"),
            "Because it rains"
        );
        // Earliest of several markers wins (trailing space is the caller's trim()).
        assert_eq!(truncate_at_reply_marker("a [GOAL] b [END] c"), "a ");
        // A clean reply with no markers passes through untouched.
        assert_eq!(truncate_at_reply_marker("Plain answer."), "Plain answer.");
    }

    /// Deterministic fake language model — no Transformer, no randomness.
    struct FakeLm;
    impl LanguageModel for FakeLm {
        fn name(&self) -> &'static str {
            "fake-lm"
        }
        fn tokenize(&self, text: &str) -> Vec<usize> {
            text.bytes().map(|b| b as usize).collect()
        }
        fn detokenize(&self, ids: &[usize]) -> String {
            ids.iter().map(|&i| i as u8 as char).collect()
        }
        fn generate(&self, prompt: &str, _max_new: usize, _t: f32) -> String {
            format!("echo:{}", prompt)
        }
        fn confidence(&self, _text: &str) -> f32 {
            0.42
        }
    }

    /// A model whose weights are held elsewhere (a training run): it produces no
    /// text and says so, exactly like `TransformerLanguageModel` under contention.
    struct BusyLm;
    impl LanguageModel for BusyLm {
        fn name(&self) -> &'static str {
            "busy-lm"
        }
        fn tokenize(&self, text: &str) -> Vec<usize> {
            text.bytes().map(|b| b as usize).collect()
        }
        fn detokenize(&self, ids: &[usize]) -> String {
            ids.iter().map(|&i| i as u8 as char).collect()
        }
        fn generate(&self, _prompt: &str, _max_new: usize, _t: f32) -> String {
            String::new()
        }
        fn confidence(&self, _text: &str) -> f32 {
            0.0
        }
        fn is_available(&self) -> bool {
            false
        }
    }

    /// CONTENTION MUST NOT LOOK LIKE SILENCE.
    ///
    /// An engine whose weights are locked by a training run used to answer "" —
    /// indistinguishable from a model that could not answer at all, which is exactly
    /// how "busy" got reported to the user as "the model refuses to talk".
    #[tokio::test]
    async fn a_busy_model_is_reported_as_busy_instead_of_an_empty_reply() {
        let e = BrainEngine::new(Arc::new(BusyLm), Arc::new(BuiltinEmbeddingModel));
        let a = e.think_routed("tell me about the weather tomorrow").await;
        assert!(
            a.reply.contains("training"),
            "a locked model must say it is busy, got {:?}",
            a.reply
        );
        assert!(
            a.reply.contains("contention"),
            "the reply must name contention as the cause, got {:?}",
            a.reply
        );
    }

    /// A model with a REAL window and a REAL tokenizer ratio — ~4 bytes per
    /// token, the same order as the served 16k BPE (~3.7). The window is what
    /// turns the budget on; the ratio is what makes byte-counting a lie.
    struct TinyWindowLm {
        ctx: usize,
    }
    impl LanguageModel for TinyWindowLm {
        fn name(&self) -> &'static str {
            "tiny-window-lm"
        }
        fn context_length(&self) -> Option<usize> {
            Some(self.ctx)
        }
        fn tokenize(&self, text: &str) -> Vec<usize> {
            (0..text.len()).step_by(4).map(|i| text.as_bytes()[i] as usize).collect()
        }
        fn detokenize(&self, ids: &[usize]) -> String {
            ids.iter().map(|&i| i as u8 as char).collect()
        }
        fn generate(&self, prompt: &str, _max_new: usize, _t: f32) -> String {
            format!("echo:{}", prompt)
        }
        fn confidence(&self, _text: &str) -> f32 {
            0.42
        }
    }

    /// THE BUG THIS LOCKS: the prompt budget was counted in BYTES against a
    /// TOKEN window. With the real BPE (~3.7 chars/token) it under-admitted
    /// ~3.7x and silently dropped [MEMORY]/[KNOWLEDGE]/[TOOLS] on every call —
    /// no context section had reached the model since the tokenizer swap
    /// (`[Prompt] dropped 3 section(s) ... [MEMORY], [KNOWLEDGE], [TOOLS]`).
    #[tokio::test]
    async fn prompt_budget_counts_tokens_and_keeps_context_sections() {
        // 400-token window -> 300-token prompt budget.
        let e = BrainEngine::new(
            Arc::new(TinyWindowLm { ctx: 400 }),
            Arc::new(BuiltinEmbeddingModel),
        );

        // ~609 bytes ≈ 153 tokens: fits the token budget with room to spare,
        // yet 2x over the ~276 byte-remaining the old byte budget would grant.
        let memory = "m".repeat(600);
        // ~369 bytes ≈ 93 tokens: must also fit once memory is admitted.
        let knowledge =
            String::from("Relevant knowledge (1 passage(s)):\n- ") + &"k".repeat(320);

        let p = e.build_prompt("hello", &memory, &knowledge).await;
        assert!(
            p.contains("[MEMORY] "),
            "a ~153-token memory section must FIT a 300-token budget:\n{p}"
        );
        assert!(
            p.contains("[KNOWLEDGE] "),
            "a ~93-token knowledge section must FIT after memory is admitted:\n{p}"
        );
        assert!(p.starts_with("[SYSTEM] "), "canonical order broken:\n{p}");
        assert!(
            p.ends_with("[USER] hello\n[ASSISTANT]"),
            "the request is never optional:\n{p}"
        );

        // And the budget still BOUNDS: 4_009 bytes ≈ 1_003 tokens cannot fit —
        // it is CLIPPED to what fits, never silently vanished, and the whole
        // prompt stays inside the window.
        let huge = "m".repeat(4_000);
        let p2 = e.build_prompt("hello", &huge, "").await;
        assert!(
            p2.contains("[MEMORY] "),
            "an oversized memory section must be clipped, not dropped:\n{p2}"
        );
        assert!(
            e.token_count(&p2) <= 300,
            "the prompt must stay within the 300-token budget, used {}",
            e.token_count(&p2)
        );
        assert!(
            p2.contains("[USER] hello\n[ASSISTANT]"),
            "the request survives even when everything else is clipped:\n{p2}"
        );
    }

    /// Fake memory store so tests never touch Neon.
    struct FakeStore;
    impl MemoryStore for FakeStore {
        fn name(&self) -> &'static str {
            "fake-store"
        }
        fn search(&self, _query: &str, limit: usize) -> Vec<MemoryRecord> {
            vec![MemoryRecord {
                kind: MemoryKind::Semantic,
                key: "bottle".into(),
                value: "the bottle is on the kitchen table".into(),
                score: 0.9,
                timestamp: 1,
            }]
            .into_iter()
            .take(limit)
            .collect()
        }
        fn store(&self, _record: &MemoryRecord) -> bool {
            true
        }
    }

    fn engine() -> BrainEngine {
        BrainEngine::new(Arc::new(FakeLm), Arc::new(BuiltinEmbeddingModel))
            .with_store(Arc::new(FakeStore))
    }

    #[tokio::test]
    async fn observe_updates_state_and_working_memory() {
        let e = engine();
        e.observe("speech", "bring me the bottle").await;
        let st = e.snapshot_state().await;
        assert!(st.recent_events.iter().any(|ev| ev.contains("bring me the bottle")));
        let wm = e.working_snapshot().await;
        assert!(wm.iter().any(|(k, _, _)| k == "obs:speech"));
    }

    #[tokio::test]
    async fn attention_prefers_speech_observation() {
        let e = engine();
        e.observe("sensor", "battery low").await;
        e.observe("speech", "look at the bottle").await;
        let focus = e.attend(None).await;
        assert_eq!(focus.as_deref(), Some("look at the bottle"));
        assert_eq!(e.snapshot_state().await.attention_target.as_deref(), Some("look at the bottle"));
    }

    /// THE INVARIANT AT ENGINE LEVEL: an unscored hit must NEVER answer, no matter
    /// how permissive the policy thresholds are. `answer_at = 0.0` cannot make a
    /// layer that cannot produce a similarity score become sufficient.
    #[tokio::test]
    async fn unscored_memory_never_answers_even_with_a_permissive_policy() {
        let e = BrainEngine::new(Arc::new(FakeLm), Arc::new(BuiltinEmbeddingModel))
            .with_store(Arc::new(FakeStore))
            .with_relevance_policy(RelevancePolicy {
                answer_at: 0.0,
                context_at: 0.0,
                ..RelevancePolicy::default()
            });
        let a = e.think_routed("where is the bottle").await;
        assert_ne!(
            a.decision,
            MemoryDecision::AnswerFromMemory,
            "a layer with no similarity score must never answer"
        );
        assert_eq!(a.source, "model+memory");
        assert!(!a.memories_supplied.is_empty());
    }

    #[tokio::test]
    async fn relevance_policy_is_reported_and_ordered() {
        let e = BrainEngine::new(Arc::new(FakeLm), Arc::new(BuiltinEmbeddingModel));
        let p = e.relevance_policy();
        assert!(p.context_at < p.answer_at);
    }

    /// Under the routing policy an unscored (legacy) hit can no longer ANSWER.
    /// It is context at best, so the language model produces the reply — and it
    /// receives the memory as bounded context.
    #[tokio::test]
    async fn unscored_legacy_memory_is_context_not_an_answer() {
        let e = engine();
        let a = e.think_routed("where is the bottle").await;
        assert!(a.memory_used >= 1, "memory should still be retrieved");
        assert_eq!(
            a.decision,
            MemoryDecision::UseMemoryAsContext,
            "a legacy scan has no similarity score, so it cannot be sufficient"
        );
        assert_eq!(a.source, "model+memory");
        assert!(
            a.reply.contains("Relevant memory"),
            "model must receive memory context; reply was {:?}",
            a.reply
        );
        assert!(a.reply.contains("the bottle is on the kitchen table"));
        assert!(!a.memories_supplied.is_empty(), "supplied memories must be recorded");
    }

    #[tokio::test]
    async fn think_records_the_turn_as_an_episode() {
        let e = engine();
        e.think("where is the bottle").await;
        let episodes = e.recent_episodes(10).await;
        assert!(episodes
            .iter()
            .any(|ep| ep.summary.contains("[THINK]") && ep.summary.contains("bottle")));
    }

    #[tokio::test]
    async fn procedural_skill_matches_are_retrieved() {
        let e = engine();
        let r = e.retrieve("please pick up the cup").await;
        assert!(r.procedural.iter().any(|s| s.key == "grasp"));
        assert_eq!(r.procedural[0].kind, MemoryKind::Procedural);
    }

    #[tokio::test]
    async fn remember_and_search_episodes() {
        let e = engine();
        e.remember_event("apple fell from the table", "kitchen", 0.9).await;
        let hits = e.search_episodes("apple", 5).await;
        assert_eq!(hits.len(), 1);
        assert!(hits[0].summary.contains("apple"));
    }

    #[tokio::test]
    async fn think_falls_back_to_generation_when_memory_empty() {
        // No store attached → memory is empty → the model path with no context.
        let e = BrainEngine::new(Arc::new(FakeLm), Arc::new(BuiltinEmbeddingModel));
        let a = e.think_routed("hello").await;
        assert_eq!(a.decision, MemoryDecision::AskModel);
        assert_eq!(a.source, "model");
        assert!(a.memories_supplied.is_empty(), "nothing to supply");
        // The model receives the context envelope, not the bare message.
        assert!(a.reply.contains("[USER] hello"), "reply was {:?}", a.reply);
        assert_eq!(a.evidence.hits, 0);
    }

    #[tokio::test]
    async fn set_goal_activates_goal_and_plans() {
        let e = engine();
        let plan = e
            .set_goal("retrieve_object", Some("bottle".into()), Some("user".into()), vec![])
            .await;
        assert!(!plan.is_empty());
        assert_eq!(plan.steps[0].skill, "locate");
        let goal = e.active_goal().await.unwrap();
        assert_eq!(goal.kind, "retrieve_object");
        assert_eq!(goal.status, GoalStatus::Active);
    }

    #[tokio::test]
    async fn replan_adds_search_step() {
        let e = engine();
        e.set_goal("retrieve_object", Some("bottle".into()), Some("user".into()), vec![])
            .await;
        let plan = e.replan(2, "bottle missing").await.unwrap();
        assert_eq!(plan.steps[2].skill, "search");
    }

    #[tokio::test]
    async fn experience_recording_and_goal_completion() {
        let e = engine();
        e.set_goal("retrieve_object", Some("bottle".into()), Some("user".into()), vec![])
            .await;
        let exp = e.record_experience("grasp", false, "bottle slipped", Some("slipped".into())).await;
        assert!(!exp.is_success());
        assert_eq!(e.recent_experiences(10).await.len(), 1);
        assert!(e.finish_goal(false).await);
        assert!(e.active_goal().await.unwrap().status == GoalStatus::Failed);
        // finishing again with no active terminal goal is a no-op
        assert!(!e.finish_goal(true).await);
    }

    #[tokio::test]
    async fn finishing_goal_clears_task_pointer() {
        let e = engine();
        e.set_goal("retrieve_object", Some("bottle".into()), Some("user".into()), vec![])
            .await;
        assert!(e.working_snapshot().await.iter().any(|(k, _, _)| k == "task:active"));
        e.finish_goal(true).await;
        assert!(!e.working_snapshot().await.iter().any(|(k, _, _)| k == "task:active"));
    }

    #[tokio::test]
    async fn new_goal_replaces_finished_goal() {
        let e = engine();
        e.set_goal("retrieve_object", Some("bottle".into()), None, vec![]).await;
        e.finish_goal(true).await;
        // A terminal goal must not block a fresh goal from becoming active.
        e.set_goal("retrieve_object", Some("cup".into()), None, vec![]).await;
        let goal = e.active_goal().await.unwrap();
        assert_eq!(goal.target.as_deref(), Some("cup"));
        assert_eq!(goal.status, GoalStatus::Active);
    }

    #[tokio::test]
    async fn replan_refuses_terminal_goal() {
        let e = engine();
        e.set_goal("retrieve_object", Some("bottle".into()), None, vec![]).await;
        e.finish_goal(true).await;
        assert!(e.replan(0, "too late").await.is_none());
    }

    #[tokio::test]
    async fn replan_without_goal_is_none() {
        let e = engine();
        assert!(e.replan(0, "nothing active").await.is_none());
    }
    /// ROUTER REACHABILITY — deterministic, no network, no credentials.
    ///
    /// Proves the chain end-to-end inside the cognitive loop:
    ///   input -> memory retrieval -> insufficient -> ModelRouter -> local backend
    ///
    /// The backend here is IN-PROCESS, and that is not a simplification of a harder
    /// case: it is the only kind ATLAS has. A previous revision of this module drove
    /// a fake OpenAI-compatible endpoint over an `HttpTransport`; that whole seam,
    /// and the provider it pointed at, are gone.
    mod router_reachability {
        use super::*;
        use crate::learning::router::{ModelBackend, ModelRouter};
        use std::sync::atomic::{AtomicU64, Ordering};

        /// A deterministic in-process backend standing in for the local Transformer.
        ///
        /// It records the exact prompt it was handed. That is what lets the
        /// memory-context test assert that retrieval actually REACHED the model,
        /// rather than merely being reported as having reached it.
        struct ScriptedLocal {
            label: &'static str,
            reply: String,
            fail: bool,
            calls: AtomicU64,
            last_prompt: std::sync::Mutex<String>,
        }

        impl ScriptedLocal {
            fn new(label: &'static str, reply: &str, fail: bool) -> Arc<Self> {
                Arc::new(Self {
                    label,
                    reply: reply.to_string(),
                    fail,
                    calls: AtomicU64::new(0),
                    last_prompt: std::sync::Mutex::new(String::new()),
                })
            }
            fn answering(label: &'static str, reply: &str) -> Arc<Self> {
                Self::new(label, reply, false)
            }
            fn failing(label: &'static str) -> Arc<Self> {
                Self::new(label, "", true)
            }
            fn calls(&self) -> u64 {
                self.calls.load(Ordering::Relaxed)
            }
            fn last_prompt(&self) -> String {
                self.last_prompt.lock().unwrap().clone()
            }
        }

        impl LanguageModel for ScriptedLocal {
            fn name(&self) -> &'static str {
                self.label
            }
            fn tokenize(&self, t: &str) -> Vec<usize> {
                t.bytes().map(|b| b as usize).collect()
            }
            fn detokenize(&self, ids: &[usize]) -> String {
                ids.iter().map(|&i| i as u8 as char).collect()
            }
            fn generate(&self, prompt: &str, _max_new: usize, _temperature: f32) -> String {
                self.calls.fetch_add(1, Ordering::Relaxed);
                *self.last_prompt.lock().unwrap() = prompt.to_string();
                if self.fail {
                    String::new()
                } else {
                    self.reply.clone()
                }
            }
            fn confidence(&self, _text: &str) -> f32 {
                0.9
            }
        }

        impl ModelBackend for ScriptedLocal {
            fn available(&self) -> bool {
                true
            }
            fn note(&self) -> String {
                format!("scripted in-process backend '{}'", self.label)
            }
            fn kind(&self) -> &'static str {
                "scripted-local"
            }
            fn stats(&self) -> (u64, u64) {
                (self.calls(), if self.fail { 1 } else { 0 })
            }
            fn last_error(&self) -> Option<String> {
                if self.fail {
                    Some("simulated backend failure".to_string())
                } else {
                    None
                }
            }
        }

        /// An engine whose router serves from ONE in-process backend.
        fn routed_engine(backend: Arc<ScriptedLocal>) -> (BrainEngine, Arc<ModelRouter>) {
            let backends: Vec<Arc<dyn ModelBackend>> = vec![backend as Arc<dyn ModelBackend>];
            let router = Arc::new(ModelRouter::new(backends));
            let e = BrainEngine::new(router.clone(), Arc::new(BuiltinEmbeddingModel));
            (e, router)
        }

        /// INSUFFICIENT MEMORY -> ModelRouter -> the local backend -> final answer.
        #[tokio::test]
        async fn insufficient_memory_routes_to_the_local_backend() {
            let t = ScriptedLocal::answering("local", "MODEL ANSWER");
            let (e, router) = routed_engine(t.clone());

            let a = e.think_routed("write a Rust program that prints hello").await;

            assert_eq!(a.decision, MemoryDecision::AskModel);
            assert_eq!(a.reply, "MODEL ANSWER");
            assert_eq!(a.source, "model");
            assert_eq!(router.served_count(), 1, "exactly one routed request");
            assert_eq!(t.calls(), 1, "the backend must be called exactly once");
            assert_eq!(router.failure_count(), 0, "no fallbacks needed");
            assert_eq!(router.last_served(), "local");
        }

        /// When the model is not needed, it is NOT called.
        ///
        /// `AnswerFromMemory` requires a similarity-scored layer (a live pgvector
        /// store), so it is covered by the decision-level tests and by the live
        /// observation. Here we pin the reachable offline equivalent.
        #[tokio::test]
        async fn unusable_input_does_not_route() {
            let t = ScriptedLocal::answering("local", "SHOULD NEVER BE CALLED");
            let (e, router) = routed_engine(t.clone());

            let a = e.think_routed("!!!").await;

            assert_eq!(a.decision, MemoryDecision::AskClarification);
            assert_eq!(router.served_count(), 0, "no routed request");
            assert_eq!(t.calls(), 0, "the model must not be called for junk input");
        }

        /// MEMORY + MODEL: the model must receive the relevant memory as context.
        #[tokio::test]
        async fn memory_is_supplied_to_the_model_as_bounded_context() {
            let t = ScriptedLocal::answering("local", "OK");
            let (e, _router) = routed_engine(t.clone());
            let e = e.with_store(Arc::new(FakeStore));

            let a = e.think_routed("where is the bottle").await;

            assert_eq!(a.decision, MemoryDecision::UseMemoryAsContext);
            assert_eq!(a.source, "model+memory");
            assert!(
                !a.memories_supplied.is_empty(),
                "supplied memories must be recorded"
            );

            let prompt = t.last_prompt();
            assert!(prompt.contains("[MEMORY]"), "envelope missing memory section");
            assert!(
                prompt.contains("the bottle is on the kitchen table"),
                "the model must actually receive the memory: {prompt}"
            );
            assert!(
                prompt.contains("[USER] where is the bottle"),
                "prompt: {prompt}"
            );
            assert!(prompt.contains("bounded"), "context must be bounded: {prompt}");
        }

        /// A backend that cannot answer falls through, and the failure stays visible.
        #[tokio::test]
        async fn a_backend_that_cannot_answer_falls_through_and_is_counted() {
            let dead = ScriptedLocal::failing("dead");
            let live = ScriptedLocal::answering("live", "live answer");
            let backends: Vec<Arc<dyn ModelBackend>> =
                vec![dead.clone() as Arc<dyn ModelBackend>, live.clone()];
            let router = Arc::new(ModelRouter::new(backends));
            let e = BrainEngine::new(router.clone(), Arc::new(BuiltinEmbeddingModel));

            let a = e.think_routed("write some code").await;

            assert_eq!(dead.calls(), 1, "the dead backend must have been attempted");
            assert_eq!(router.status()[0].failures, 1, "the failure must be counted");
            assert_eq!(router.last_served(), "live", "the next backend must serve");
            assert_eq!(router.fallback_count(), 1);

            let s = router.stats();
            assert!(
                s.selection_reason.contains("fell back"),
                "reason was {:?}",
                s.selection_reason
            );
            let err = s.last_error.expect("the failure must be recorded");
            assert!(err.contains("dead"), "error was {err}");
            assert!(a.reply.contains("live answer"), "reply was {}", a.reply);
        }

        /// ATLAS serves from exactly one backend, and it is a LOCAL one.
        #[tokio::test]
        async fn router_reports_a_single_local_backend() {
            let (_e, router) = routed_engine(ScriptedLocal::failing("local"));
            let st = router.status();
            assert_eq!(st.len(), 1, "one backend, not a fallback chain");
            assert_eq!(st[0].kind, "scripted-local");
            assert!(st[0].available, "an in-process backend is always available");
            assert!(st[0].note.contains("in-process"), "note was {}", st[0].note);
        }

        /// ROUTING MUST NOT TRAIN.
        ///
        /// Generation is read-only: answering a routed turn does not modify weights,
        /// and `ATLAS_ONLINE_TRAIN` stays OFF by default. Inference, memory, feedback
        /// and training remain separate steps. What this pins is that the local model
        /// is invoked for INFERENCE and nothing else.
        #[test]
        fn routing_invokes_the_local_model_for_inference_only() {
            let t = ScriptedLocal::answering("local", "an answer");
            let backends: Vec<Arc<dyn ModelBackend>> = vec![t.clone() as Arc<dyn ModelBackend>];
            let router = ModelRouter::new(backends);

            for _ in 0..3 {
                assert_eq!(router.generate("hi", 4, 0.9), "an answer");
            }
            assert_eq!(t.calls(), 3, "generation is the only call made");
            assert_eq!(router.failure_count(), 0);
            assert_eq!(router.status()[0].requests_served, 3);
        }

        /// Router stats are populated and internally consistent.
        #[tokio::test]
        async fn router_stats_are_reported() {
            let t = ScriptedLocal::answering("local", "fine");
            let (e, router) = routed_engine(t.clone());
            let _ = e.think_routed("write me a function").await;

            let s = router.stats();
            assert_eq!(s.requests_served, 1);
            assert_eq!(s.failures, 0);
            assert_eq!(s.fallbacks, 0);
            assert!(s.avg_latency_ms >= 0.0);
            assert_eq!(s.last_selected_backend, "local");
            assert!(
                s.selection_reason.contains("priority-1"),
                "reason was {:?}",
                s.selection_reason
            );
            assert!(s.last_error.is_none(), "no failure should have occurred");
        }
    }
}

#[cfg(test)]
mod tool_loop_tests {
    use super::*;
    use crate::tools::{ToolContext, ToolRegistry};

    /// A language model that produces nothing, so `synthesize` must fall back to
    /// the raw tool output. This makes the tool path deterministic to assert on.
    struct SilentLm;
    impl LanguageModel for SilentLm {
        fn name(&self) -> &'static str {
            "silent-lm"
        }
        fn tokenize(&self, t: &str) -> Vec<usize> {
            t.bytes().map(|b| b as usize).collect()
        }
        fn detokenize(&self, ids: &[usize]) -> String {
            ids.iter().map(|&i| i as u8 as char).collect()
        }
        fn generate(&self, _p: &str, _m: usize, _t: f32) -> String {
            String::new()
        }
        fn confidence(&self, _t: &str) -> f32 {
            0.1
        }
    }

    fn engine_with_tools() -> BrainEngine {
        let mut reg = ToolRegistry::new();
        reg.register(crate::tools::builtins::CalculatorTool);
        let ctx = ToolContext::new(std::env::temp_dir());
        BrainEngine::new(Arc::new(SilentLm), Arc::new(BuiltinEmbeddingModel)).with_tools(reg, ctx)
    }

    #[tokio::test]
    async fn process_runs_a_tool_call_for_arithmetic() {
        let e = engine_with_tools();
        let out = e.process("calculate 6 * 7").await;
        assert!(out
            .steps
            .iter()
            .any(|s| s.tool.as_deref() == Some("calculator") && s.ok == Some(true)));
        assert!(out.reply.contains("42"), "reply was {:?}", out.reply);
    }

    #[tokio::test]
    async fn process_answers_without_tools_for_plain_chatter() {
        let e = engine_with_tools();
        let out = e.process("hello there").await;
        assert_eq!(out.final_decision, "respond");
        assert!(out.steps.iter().all(|s| s.tool.is_none()));
    }

    #[tokio::test]
    async fn process_records_tool_use_as_experience_and_episode() {
        let e = engine_with_tools();
        e.process("calculate 2 + 2").await;
        let exps = e.recent_experiences(10).await;
        assert!(exps.iter().any(|x| x.action == "tool:calculator" && x.is_success()));
        let eps = e.recent_episodes(10).await;
        assert!(eps.iter().any(|ep| ep.summary.contains("[TOOL] calculator")));
    }

    #[tokio::test]
    async fn process_without_tools_still_responds() {
        // No registry attached → inference finds no usable tool → normal answer.
        let e = BrainEngine::new(Arc::new(SilentLm), Arc::new(BuiltinEmbeddingModel));
        let out = e.process("calculate 6 * 7").await;
        assert_eq!(out.final_decision, "respond");
        assert!(out.steps.iter().all(|s| s.tool.is_none()));
    }
}

#[cfg(test)]
mod increment5_tests {
    use super::*;
    use crate::perception::{Modality, ObsValue};
    use crate::world::Provenance;

    struct NoLm;
    impl LanguageModel for NoLm {
        fn name(&self) -> &'static str {
            "no-lm"
        }
        fn tokenize(&self, t: &str) -> Vec<usize> {
            t.bytes().map(|b| b as usize).collect()
        }
        fn detokenize(&self, ids: &[usize]) -> String {
            ids.iter().map(|&i| i as u8 as char).collect()
        }
        fn generate(&self, _p: &str, _m: usize, _t: f32) -> String {
            String::new()
        }
        fn confidence(&self, _t: &str) -> f32 {
            0.0
        }
    }

    fn engine() -> BrainEngine {
        BrainEngine::new(Arc::new(NoLm), Arc::new(BuiltinEmbeddingModel))
    }

    #[tokio::test]
    async fn observe_feeds_the_world_model() {
        let e = engine();
        assert_eq!(e.world_len().await, 0);
        e.observe("user", "the cup is on the table").await;
        assert!(e.world_len().await >= 1);
        let v = e.world_view().await;
        assert!(v
            .iter()
            .any(|b| b["subject"] == "user" && b["provenance"] == "observed"));
    }

    #[tokio::test]
    async fn perceived_objects_land_in_the_world_model() {
        let e = engine();
        let obs = Observation::new(
            Modality::Vision,
            "cam",
            ObsValue::Objects {
                detections: vec![crate::perception::Detection {
                    label: "cup".into(),
                    confidence: 0.8,
                    bbox: None,
                }],
            },
            0.8,
            now_unix(),
        );
        let made = e.ingest(obs).await;
        // cup.present + scene.object_count
        assert_eq!(made.len(), 2);
        assert!(e.world_view().await.iter().any(|b| b["subject"] == "cup"));
    }

    #[tokio::test]
    async fn inferred_beliefs_are_recorded_as_inferred() {
        let e = engine();
        let b = e
            .infer_belief("room", "occupied", serde_json::json!(true), 0.7)
            .await;
        assert_eq!(b.provenance, Provenance::Inferred);
        let v = e.world_view().await;
        assert!(v
            .iter()
            .any(|x| x["predicate"] == "occupied" && x["provenance"] == "inferred"));
    }

    #[tokio::test]
    async fn identity_can_be_revised_and_revision_advances() {
        let e = engine();
        let r0 = e.identity_view().await["revision"].as_u64().unwrap();
        let r1 = e
            .identity_set("preference", "verbosity".into(), "detailed".into())
            .await;
        assert_eq!(r1, r0 + 1);
        let v = e.identity_view().await;
        assert_eq!(v["preferences"]["verbosity"], "detailed");
    }

    #[tokio::test]
    async fn perception_stack_reports_stub_mode_and_still_produces_observations() {
        let e = engine();
        assert_eq!(e.perception_describe()["mode"], "stub");
        let (obs, beliefs) = e.perceive_sensors().await;
        assert_eq!(obs.modality, Modality::Sensor);
        // A stub sensor invents nothing: the reading is the explicit "none".
        assert!(beliefs.iter().all(|b| b.provenance == Provenance::Observed));
    }
}
