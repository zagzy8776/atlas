// Module tree lives in `src/lib.rs` so the tooling binaries can share it.
// (A `[[bin]]` does not inherit `mod` declarations from another binary; see
// `src/lib.rs` for the full reasoning.) The bindings below are identical to the
// former inline `mod` declarations, so every `train::`/`learning::` path in this
// file resolves exactly as before.
mod types;
mod parser;
mod img;
mod proxy;
mod human_brain;
mod neural_network;
// Tokenizer learning + measurement (Phase 1.5). Additive.
mod tokenizer;
// Cognitive architecture (Phase 1, additive — nothing above is replaced).
mod brain;
mod cognition;
mod learning;
mod memory;
// SPEC-v14: queryable BM25 index over ATLAS's own corpus.
mod knowledge;
mod tools;
mod train;
// Increment 5 — perception → world model → identity.
mod identity;
mod perception;
mod world;
// Terminal mode: talk to ATLAS in the shell that built it (`--chat`).
mod repl;

use axum::{
    extract::{Query, Request, State},
    http::{HeaderMap, HeaderValue, StatusCode},
    middleware::{self, Next},
    response::{Html, IntoResponse, Json, Response},
    routing::{get, post},
    Router,
};
use dashmap::DashMap;
use serde::Deserialize;
use std::{net::SocketAddr, sync::Arc, time::{Duration, Instant}};
use tokio::net::TcpListener;
use tower_http::cors::CorsLayer;
use tracing::{info, warn};

use types::ParseResult;
use human_brain::HumanBrainEngine;
use brain::BrainEngine;
use learning::model::LanguageModel;
use memory::semantic::PgVectorStore;

fn load_env_file(path: &str) {
    if let Ok(content) = std::fs::read_to_string(path) {
        for line in content.lines() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') { continue; }
            if let Some((key, val)) = line.split_once('=') {
                let key = key.trim();
                let val = val.trim().trim_start_matches('"').trim_end_matches('"').trim_start_matches('\'').trim_end_matches('\'');
                std::env::set_var(key, val);
            }
        }
        info!("[Engine] Loaded .env from {}", path);
    }
}

struct CacheEntry<T> { data: T, inserted: Instant }
impl<T> CacheEntry<T> {
    fn new(data: T) -> Self { Self { data, inserted: Instant::now() } }
    fn is_expired(&self, ttl: Duration) -> bool { self.inserted.elapsed() > ttl }
}

struct AppState {
    render_cache: DashMap<String, CacheEntry<ParseResult>>,
    img_cache: DashMap<String, CacheEntry<bytes::Bytes>>,
    engine_base: String,
    human_brain: Arc<HumanBrainEngine>,
    /// Cognitive engine (Phase 1). New `/brain/*` endpoints read this.
    brain: Arc<BrainEngine>,
    /// Phase 2.1 embedding migration job (offline, resumable, operator-driven).
    migration: Arc<memory::migration::ReembedMigration>,
    /// Increment 2: the tool registry ATLAS can act through.
    tools: tools::ToolRegistry,
    /// Filesystem/network/db context injected into every tool call.
    tool_ctx: tools::ToolContext,
    /// SPEC-v14: the ingested knowledge index (BM25 over ATLAS's own corpus).
    knowledge: Arc<tokio::sync::RwLock<knowledge::KnowledgeIndex>>,
    /// Persistent optimizer for `/brain/train`, so momentum and the LR schedule
    /// survive across calls (a fresh optimizer per request would restart Adam's
    /// bias correction and make each call an aggressive sign-step).
    train_opt: Arc<tokio::sync::Mutex<crate::train::AdamW>>,
    /// Phase 2: the model router — which language backend is actually serving.
    router: Arc<learning::router::ModelRouter>,
    /// Phase 2: the connected experience → learning pipeline.
    learning: Arc<tokio::sync::Mutex<learning::pipeline::LearningPipeline>>,
    /// Phase A: the LIVE production model, carrying its architecture fingerprint.
    ///
    /// This is the object that makes promotion real: it owns the handle the router
    /// actually serves from, and it is the only thing permitted to replace it.
    production: Arc<learning::lifecycle::ProductionModel>,
}

/// Global switch for ATLAS's zero-restriction posture.
///
/// Default is **unrestricted**. Set `ATLAS_UNRESTRICTED=0` (or `false`/`off`) to
/// re-arm the SSRF/private-range guard before exposing the engine publicly.
fn unrestricted() -> bool {
    std::env::var("ATLAS_UNRESTRICTED")
        .map(|v| !(v == "0" || v.eq_ignore_ascii_case("false") || v.eq_ignore_ascii_case("off")))
        .unwrap_or(true)
}

/// Increment 1 (restriction removal): the private-range / SSRF guard is DISABLED
/// by default, so ATLAS can reach any host — localhost, LAN, metadata endpoints,
/// `.internal`/`.local` names — just like a human at a browser.
///
/// The only always-enforced rule is that the URL must be `http`/`https`, because
/// `reqwest` cannot fetch other schemes anyway. Set `ATLAS_UNRESTRICTED=0` to
/// restore the original private-range block for a public deployment.
async fn is_safe_url(url_str: &str) -> bool {
    let u = match reqwest::Url::parse(url_str) { Ok(u) => u, Err(_) => return false };
    if !matches!(u.scheme(), "http" | "https") { return false; }
    if unrestricted() { return true; }
    let host = match u.host_str() { Some(h) => h.to_string(), None => return false };
    let private = ["localhost", "127.", "10.", "192.168.", "169.254.", "::1", "0.0.0.0", "fc00:", "fd"];
    if private.iter().any(|p| host.starts_with(p)) { return false; }
    if host.parse::<std::net::IpAddr>().is_ok() { return !private.iter().any(|p| host.starts_with(p)); }
    match tokio::net::lookup_host(format!("{}:80", host)).await {
        Ok(mut addrs) => { if let Some(addr) = addrs.next() { if private.iter().any(|p| addr.ip().to_string().starts_with(p)) { return false; } } true }
        Err(_) => !host.ends_with(".local") && !host.ends_with(".internal"),
    }
}

#[derive(Deserialize)] struct UrlQuery { url: String }
#[derive(Deserialize)] struct ImgQuery {
    url: String,
    #[serde(default = "default_width")] w: u32,
    #[serde(default = "default_quality")] q: u8,
}
fn default_width() -> u32 { 900 }
fn default_quality() -> u8 { 78 }

async fn health(State(state):State<Arc<AppState>>) -> Json<serde_json::Value> {
    // The ingestion state is reported here rather than only in logs, because `/health` is
    // what an operator checks first and "is this system accepting writes?" is now a
    // first-class part of "is this system healthy?".
    let gate=state.human_brain.ingestion();
    let reason=if gate.is_open(){None}else{Some(gate.reason())};
    Json(serde_json::json!({
        "status":"ok",
        "service":"atlas-engine",
        "version":env!("CARGO_PKG_VERSION"),
        "ingestion":gate.state().as_str(),
        "ingestion_frozen":!gate.is_open(),
        "ingestion_reason":reason,
    }))
}

async fn render_page(Query(params): Query<UrlQuery>, axum::extract::State(state): axum::extract::State<Arc<AppState>>) -> Response {
    let url = params.url.trim().to_string();
    let url = if url.starts_with("http") { url } else { format!("https://{}", url) };
    if !is_safe_url(&url).await { return (StatusCode::FORBIDDEN, Json(serde_json::json!({"success":false,"error":"Blocked URL"}))).into_response(); }
    let cache_key = url.to_lowercase();
    if let Some(entry) = state.render_cache.get(&cache_key) {
        if !entry.is_expired(Duration::from_secs(30*60)) { let mut result=entry.data.clone(); result.cached=Some(true); return Json(result).into_response(); }
    }
    let client=reqwest::Client::builder().timeout(Duration::from_secs(12)).user_agent("Mozilla/5.0 (compatible; Googlebot/2.1; +http://www.google.com/bot.html)").redirect(reqwest::redirect::Policy::limited(5)).build().unwrap();
    let html=match client.get(&url).header("Accept","text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8").header("Accept-Language","en-US,en;q=0.9").send().await {
        Ok(r) if r.status().is_success() => {
            let ct=r.headers().get("content-type").and_then(|v|v.to_str().ok()).unwrap_or("").to_string();
            if !ct.contains("text/html") { return Json(types::ParseResult::proxy_fallback(&url,"non_html",Default::default())).into_response(); }
            match r.text().await { Ok(h)=>h, Err(e)=>{warn!("Failed to read body from {}: {}",url,e); return Json(types::ParseResult::proxy_fallback(&url,"read_error",Default::default())).into_response();} }
        }
        Ok(r)=>{warn!("Upstream {} → {}",url,r.status()); return Json(types::ParseResult::proxy_fallback(&url,"upstream_error",Default::default())).into_response();}
        Err(e)=>{warn!("Fetch failed {}: {}",url,e); return Json(types::ParseResult::proxy_fallback(&url,"fetch_error",Default::default())).into_response();}
    };
    let engine_base=state.engine_base.clone(); let url_clone=url.clone();
    let result=tokio::task::spawn_blocking(move||parser::parse_page(&html,&url_clone,&engine_base)).await.unwrap_or_else(|_|types::ParseResult::proxy_fallback(&url,"parse_panic",Default::default()));
    state.render_cache.insert(cache_key.clone(),CacheEntry::new(result.clone()));
    if state.render_cache.len()>500 { let mut keys:Vec<(String,Instant)>=state.render_cache.iter().map(|e|(e.key().clone(),e.value().inserted)).collect(); keys.sort_by_key(|(_,t)|*t); for (k,_) in keys.iter().take(100){state.render_cache.remove(k);} }
    info!("render-page [{}] → requires_proxy={}",url,result.requires_proxy); Json(result).into_response()
}

async fn img_handler(Query(params): Query<ImgQuery>, axum::extract::State(state): axum::extract::State<Arc<AppState>>) -> Response {
    let img_url=params.url.trim().to_string();
    let img_url=if img_url.starts_with("//"){format!("https:{}",img_url)}else if !img_url.starts_with("http"){format!("https://{}",img_url)}else{img_url};
    let max_w=params.w.clamp(1,4096); let quality=params.q.clamp(1,100); // Increment 1: widened (was 50-1200 / 10-90)
    if !is_safe_url(&img_url).await{return(StatusCode::FORBIDDEN,"Blocked").into_response();}
    let cache_key=format!("{}|{}|{}",img_url,max_w,quality);
    if let Some(entry)=state.img_cache.get(&cache_key){if !entry.is_expired(Duration::from_secs(5*60)){let bytes=entry.data.clone();let mut headers=HeaderMap::new();headers.insert("Content-Type",HeaderValue::from_static("image/webp"));headers.insert("Cache-Control",HeaderValue::from_static("public, max-age=300"));headers.insert("X-Atlas-Cache",HeaderValue::from_static("HIT"));return(headers,bytes).into_response();}}
    match img::compress_image(&img_url,max_w,quality).await {
        Ok((webp_bytes,orig_size,compressed_size))=>{let saving=if orig_size>0{100-(compressed_size*100/orig_size)}else{0};info!("[img] {} → {}KB → {}KB WebP ({}% saved)",reqwest::Url::parse(&img_url).map(|u|u.host_str().unwrap_or("?").to_string()).unwrap_or_default(),orig_size/1024,compressed_size/1024,saving);state.img_cache.insert(cache_key.clone(),CacheEntry::new(webp_bytes.clone()));if state.img_cache.len()>200{let mut keys:Vec<(String,Instant)>=state.img_cache.iter().map(|e|(e.key().clone(),e.value().inserted)).collect();keys.sort_by_key(|(_,t)|*t);for(k,_)in keys.iter().take(50){state.img_cache.remove(k);}}let mut headers=HeaderMap::new();headers.insert("Content-Type",HeaderValue::from_static("image/webp"));headers.insert("Cache-Control",HeaderValue::from_static("public, max-age=300"));headers.insert("X-Atlas-Cache",HeaderValue::from_static("MISS"));headers.insert("X-Atlas-Saved",HeaderValue::from_str(&format!("{}%",saving)).unwrap());(headers,webp_bytes).into_response()}
        Err(e)=>{warn!("[img] Failed to compress {}: {}",img_url,e);(StatusCode::BAD_GATEWAY,format!("Image fetch failed: {}",e)).into_response()}
    }
}

async fn proxy_page_handler(headers:HeaderMap,Query(params):Query<UrlQuery>)->Response{
    let url=params.url.trim().to_string();let url=if url.starts_with("http"){url}else{format!("https://{}",url)};if !is_safe_url(&url).await{return(StatusCode::FORBIDDEN,"Blocked").into_response();}
    let cookie_val=headers.get("cookie").and_then(|v|v.to_str().ok()).unwrap_or("");
    match proxy::proxy_page(&url,cookie_val).await{Ok((html,set_cookies))=>{let mut headers=HeaderMap::new();headers.insert("Content-Type",HeaderValue::from_static("text/html; charset=utf-8"));headers.insert("X-Frame-Options",HeaderValue::from_static("ALLOWALL"));for cookie in set_cookies{if let Ok(v)=HeaderValue::from_str(&cookie){headers.append("Set-Cookie",v);}}(headers,html).into_response()}
    Err(e)=>{warn!("[proxy] Failed {}: {}",url,e);let fallback=format!(r#"<h2 style="font-family:sans-serif;padding:2rem;color:#f59e0b;background:#0b0f17">Could not load page. <a href="{}" target="_blank" style="color:#60a5fa">Open directly ↗</a></h2>"#,url);(StatusCode::BAD_GATEWAY,Html(fallback)).into_response()}}
}

#[derive(Deserialize)] struct ChatRequest{message:String}
#[derive(Deserialize)] struct RlhfRequest{category:String,phrase:String,reward:f32}
#[derive(Deserialize)] struct ConvPairRequest{question:String,answer:String}
#[derive(Deserialize)] struct TeachRequest{category:String,phrase:String,#[serde(default)]context:String,#[serde(default)]nuance:String}

// ── Cognitive (Phase 1) request types — additive ─────────────────────────────
#[derive(Deserialize)] struct ObserveRequest{source:String,content:String,#[serde(default)]attend:bool}
#[derive(Deserialize)] struct GoalRequest{kind:String,#[serde(default)]target:Option<String>,#[serde(default)]destination:Option<String>,#[serde(default)]constraints:Vec<String>}
#[derive(Deserialize)] struct ReplanRequest{#[serde(default)]step_index:usize,contradiction:String}
#[derive(Deserialize)] struct ExperienceRequest{action:String,success:bool,#[serde(default)]after:String,#[serde(default)]failure_reason:Option<String>,#[serde(default)]finish_goal:bool}
#[derive(Deserialize)] struct BrainChatRequest{message:String}

// ── Memory (Phase 2) request types — additive ────────────────────────────────
#[derive(Deserialize)] struct MemoryRetrieveRequest{query:String,#[serde(default)]limit:Option<usize>}
#[derive(Deserialize)] struct MemorySearchRequest{query:String,#[serde(default)]kind:Option<String>,#[serde(default)]limit:Option<usize>}
#[derive(Deserialize)] struct MemoryRememberRequest{summary:String,#[serde(default)]detail:String,#[serde(default)]salience:Option<f32>}
#[derive(Deserialize)] struct SkillRegisterRequest{name:String,#[serde(default)]description:String,#[serde(default)]triggers:Vec<String>}
#[derive(Deserialize)] struct SkillAttemptRequest{name:String,success:bool}
// ── Embedding migration (Phase 2.1) request types — additive ────────────────
#[derive(Deserialize)] struct MemoryMigrateRequest{
    /// Run the job in the background and return immediately (default: true).
    /// `false` = block until the job finishes (use only for a bounded slice).
    #[serde(default)] async_mode: Option<bool>,
    /// Stop after this many batches per shard. `None` = run to completion.
    #[serde(default)] max_batches: Option<usize>,
}

// ── Cognitive (Phase 1) handlers ─────────────────────────────────────────────

/// GET /brain/state — inspect the current cognitive state (observability).
async fn brain_state_handler(State(state):State<Arc<AppState>>)->impl IntoResponse{
    let snapshot=state.brain.snapshot_state().await;
    let working=state.brain.working_snapshot().await;
    let goal=state.brain.active_goal().await;
    Json(serde_json::json!({
        "success":true,
        "state":snapshot,
        "working_memory":working.into_iter().map(|(k,v,s)|serde_json::json!({"key":k,"value":v,"salience":s})).collect::<Vec<_>>(),
        "active_goal":goal,
        "language_model":state.brain.language_model().name(),
        "embedding_model":state.brain.embedding_model().name(),
    }))
}

/// POST /brain/observe — feed an observation into perception → working memory.
async fn brain_observe_handler(State(state):State<Arc<AppState>>,Json(payload):Json<ObserveRequest>)->impl IntoResponse{
    state.brain.observe(&payload.source,&payload.content).await;
    let focus=if payload.attend{state.brain.attend(None).await}else{None};
    Json(serde_json::json!({"success":true,"source":payload.source,"attention_target":focus}))
}

/// POST /brain/goal — create + activate a goal and return its plan.
async fn brain_goal_handler(State(state):State<Arc<AppState>>,Json(payload):Json<GoalRequest>)->impl IntoResponse{
    let plan=state.brain.set_goal(&payload.kind,payload.target,payload.destination,payload.constraints).await;
    let goal=state.brain.active_goal().await;
    Json(serde_json::json!({"success":true,"plan":plan,"goal_status":goal.map(|g|g.status)}))
}

/// POST /brain/replan — re-plan the active goal after a contradiction.
async fn brain_replan_handler(State(state):State<Arc<AppState>>,Json(payload):Json<ReplanRequest>)->impl IntoResponse{
    match state.brain.replan(payload.step_index,&payload.contradiction).await{
        Some(plan)=>Json(serde_json::json!({"success":true,"plan":plan})).into_response(),
        None=>Json(serde_json::json!({"success":false,"error":"no active goal"})).into_response(),
    }
}

/// POST /brain/chat — cognitive chat: memory retrieval + attention + generation.
async fn brain_chat_handler(State(state):State<Arc<AppState>>,Json(payload):Json<BrainChatRequest>)->impl IntoResponse{
    state.brain.observe("user",&payload.message).await;
    let attention=state.brain.attend(Some(brain::attention::AttentionCandidate{source:"user".to_string(),target:payload.message.clone(),weight:1.0})).await;
    let mut a=state.brain.think_routed(&payload.message).await;
    // ── Competence gate ──────────────────────────────────────────────────────
    // When the ONLY backend is our own local Transformer, an `ignore_memory`
    // turn has no memory worth using AND no competent model to improvise with.
    // Measured live on 2026-10-10: `"im curious"` burned **55.7 s** and then
    // invented "You need to learn how to apologize" — confident nonsense that
    // the teacher-write below then stored as a fact. An engine that does not
    // know something must say so, instantly, instead of generating filler.
    // A router with a REAL external teacher serving is exempt.
    let served = state.router.last_served().to_lowercase();
    let served_by_local = served.contains("local") || served.contains("transformer");
    if served_by_local && a.decision.as_str() == "ignore_memory" {
        a.reply = "I don't know that yet — and I would rather tell you than invent \
                   something. My language model is still early in training, so this \
                   is a gap in me, not in the question. Teach me with \
                   `/teach <question> = <answer>` and I will remember it."
            .to_string();
        a.source = "local-competence-gate".to_string();
        a.confidence = 0.0;
    }
    // NEVER learn from our own (untrained) local Transformer.
    //
    // This guard used to be `a.source.contains("model")`, which also matches the
    // LOCAL model — and that closed a self-poisoning loop, proven live:
    //   1. "im curious" routed to `ignore_memory · model`, the untrained model
    //      hallucinated "you need to learn how to apologize";
    //   2. this block stored it as a `teacher-llm` pair;
    //   3. one turn later retrieval returned it at similarity 1.000, the policy
    //      saw suff >= answer_at, and the router served the fabrication back as
    //      `answer_from_memory` with confidence 1.000.
    // A hallucination had become a "fact" that can never self-correct. Only an
    // EXTERNAL teacher's answer is worth storing; if we cannot prove a remote
    // backend served this turn, we do not teach from it.
    let served_by_local = served.contains("local") || served.contains("transformer");
    if !served_by_local
        && !a.reply.trim().is_empty()
        && a.source.contains("model")
        && !a.reply.contains("ATLAS is training right now")
    {
        let acq = write_acquisition("/brain/chat", "teacher");
        let _ = state.human_brain.record_conv_pair(&acq, &payload.message, &a.reply).await;
        let _ = observe_teaching(&state, "teacher-llm", &payload.message, &a.reply).await;
    }
    // Phase 2: this turn becomes a REAL experience.
    let experience={let mut lp=state.learning.lock().await;
        lp.observe(
            learning::record::ExperienceRecord::new(now_secs(),"http",
                learning::record::ExperienceKind::Conversation,
                &payload.message,&a.reply,
                learning::record::SourceCategory::ModelGenerated,"ds-live")
                .with_decision(a.decision.as_str())
                .with_model(a.source.clone())
                .with_memory(a.memories_supplied.clone()),
            now_secs())};
    Json(serde_json::json!({
        "success":true,
        "reply":a.reply,
        "memory_used":a.memory_used,
        // The ANSWER confidence, where one is meaningful. Where a backend has no
        // honest probability to report it says 0.0 rather than inventing one.
        "confidence":a.confidence,
        // Memory similarity — a DIFFERENT quantity, no longer conflated with confidence.
        "retrieval_strength":a.retrieval_strength,
        // HOW the answer was produced, and the evidence behind the decision.
        "decision":a.decision,
        "source":a.source,
        "memories_supplied":a.memories_supplied,
        "ann_used":a.ann_used,
        "evidence":a.evidence,
        "attention_target":attention,
        // Phase 2: what happened to this turn in the learning pipeline.
        "experience":experience,
    }))
}

/// POST /learning/experience — record an action result (act → feedback → learn).
async fn learning_experience_handler(State(state):State<Arc<AppState>>,Json(payload):Json<ExperienceRequest>)->impl IntoResponse{
    let exp=state.brain.record_experience(&payload.action,payload.success,&payload.after,payload.failure_reason.clone()).await;
    let goal_finished=if payload.finish_goal{state.brain.finish_goal(payload.success).await}else{false};
    // Phase 2: experiences are recorded as episodes by `record_experience`, and
    // they update procedural skill statistics.
    let skill_success_rate=state.brain.record_skill_attempt(&payload.action,payload.success).await;
    Json(serde_json::json!({"success":true,"experience":exp,"goal_finished":goal_finished,"skill_success_rate":skill_success_rate}))
}

// ── Memory (Phase 2) handlers ────────────────────────────────────────────────

/// POST /memory/retrieve — full relevance-based retrieval across every layer.
async fn memory_retrieve_handler(State(state):State<Arc<AppState>>,Json(payload):Json<MemoryRetrieveRequest>)->impl IntoResponse{
    let result=state.brain.retrieve(&payload.query).await;
    Json(serde_json::json!({
        "success":true,
        "query":payload.query,
        "retrieval_strength":result.retrieval_strength,
        "ann_used":result.ann_used,
        "long_term":result.long_term(),
        "total":result.total(),
        "semantic":result.semantic,
        "procedural":result.procedural,
        "episodic":result.episodic,
        "working":result.working,
    }))
}

/// POST /memory/search — kind-restricted long-term search (ANN or scan).
async fn memory_search_handler(State(state):State<Arc<AppState>>,Json(payload):Json<MemorySearchRequest>)->impl IntoResponse{
    let kind=payload.kind.as_deref().and_then(memory::MemoryKind::parse).unwrap_or(memory::MemoryKind::Semantic);
    let limit=payload.limit.unwrap_or(8).clamp(1,1000); // Increment 1: widened (was 1-100)
    let Some(store)=state.brain.retriever().semantic_store() else {
        return Json(serde_json::json!({"success":false,"error":"semantic store not attached"})).into_response();
    };
    let (hits,ann_used)=store.search_diagnostics(&payload.query,kind,limit).await;
    Json(serde_json::json!({
        "success":true,
        "query":payload.query,
        "kind":kind.as_str(),
        "ann_used":ann_used,
        "count":hits.len(),
        "hits":hits,
    })).into_response()
}

/// POST /memory/remember — append an episodic event to in-process memory.
async fn memory_remember_handler(State(state):State<Arc<AppState>>,Json(payload):Json<MemoryRememberRequest>)->impl IntoResponse{
    let salience=payload.salience.unwrap_or(0.6).clamp(0.0,1.0);
    state.brain.remember_event(&payload.summary,&payload.detail,salience).await;
    Json(serde_json::json!({"success":true,"summary":payload.summary,"salience":salience}))
}

/// GET /memory/layers — the memory architecture: what each layer holds, how it
/// is populated, and how many entries are live right now.
async fn memory_layers_handler(State(state):State<Arc<AppState>>)->impl IntoResponse{
    let working=state.brain.working_snapshot().await;
    let episodic=state.brain.recent_episodes(1000).await;
    let skills=state.brain.skills().await;
    let ann_used=state.brain.retriever().semantic_store().is_some();
    Json(serde_json::json!({
        "success":true,
        "layers":[
            {"kind":"working","bounded":true,"persisted":false,"count":working.len(),
             "retrieval":"salience-ordered in-process snapshot"},
            {"kind":"episodic","bounded":true,"persisted":false,"count":episodic.len(),
             "retrieval":"summary match, salience then recency"},
            {"kind":"semantic","bounded":false,"persisted":true,"count":serde_json::Value::Null,
             "retrieval":"pgvector cosine ANN (kind='semantic')"},
            {"kind":"procedural","bounded":true,"persisted":false,"count":skills.len(),
             "retrieval":"trigger match, success-rate ranked"},
        ],
        "semantic_store":"pgvector-hlv",
        "semantic_store_attached":ann_used,
    }))
}

/// GET /memory/status — storage-level diagnostics for the semantic layer.
///
/// Deliberately reports *facts about the stored vectors*, because the failure
/// mode that matters here is "the table contains vectors that carry no signal"
/// — which looks identical to a healthy system from the retrieval API alone.
async fn memory_status_handler(State(state):State<Arc<AppState>>)->impl IntoResponse{
    let Some(store)=state.brain.retriever().semantic_store() else {
        return Json(serde_json::json!({"success":false,"error":"semantic store not attached"})).into_response();
    };
    let diag=store.diagnose().await;
    Json(serde_json::json!({
        "success":true,
        "table":"human_learning_vectors",
        "shard_count":store.shard_count(),
        "ranking_weights":store.weights(),
        "shards":diag,
    })).into_response()
}

/// POST /memory/introspect — column types and per-kind row counts.
async fn memory_introspect_handler(State(state):State<Arc<AppState>>)->impl IntoResponse{
    let result=state.human_brain.introspect().await;
    Json(serde_json::json!({"success":true,"shards":result}))
}

// ── Embedding migration (Phase 2.1) handlers ─────────────────────────────────

/// GET /memory/migrate — current migration status: per-shard cursors, counters,
/// states, and the live runtime flags. Read-only; safe to poll.
async fn memory_migrate_status_handler(State(state):State<Arc<AppState>>)->impl IntoResponse{
    let cp=state.migration.snapshot().await;
    let rt=state.migration.runtime();
    let (updated,skipped,errors)=cp.totals();
    let shards:Vec<serde_json::Value>=cp.shards.iter().map(|s|serde_json::json!({
        "shard":s.shard,
        "state":s.state.as_str(),
        "cursor":s.cursor,
        "updated":s.updated,
        "skipped":s.skipped,
        "errors":s.errors,
        "total_candidates":s.total_candidates,
        "percent":s.percent(),
        "last_error":s.last_error,
    })).collect();
    Json(serde_json::json!({
        "success":true,
        "checkpoint_version":cp.version,
        "batch_size":cp.batch_size,
        "checkpoint_path":state.migration.config().checkpoint_path,
        "running":rt.is_running(),
        "batches_completed":rt.batches.load(std::sync::atomic::Ordering::Relaxed),
        "totals":{"updated":updated,"skipped":skipped,"errors":errors},
        "all_shards_complete":cp.all_complete(),
        "shards":shards,
    }))
}

/// POST /memory/migrate — start the re-embedding job.
///
/// Defaults to async (returns immediately; poll `/memory/migrate` for progress)
/// because a full run over ~1M rows far exceeds an HTTP timeout.
async fn memory_migrate_start_handler(State(state):State<Arc<AppState>>,Json(payload):Json<MemoryMigrateRequest>)->impl IntoResponse{
    if state.migration.runtime().is_running(){
        return Json(serde_json::json!({"success":false,"error":"migration already running","running":true})).into_response();
    }
    let job=state.migration.clone();
    let async_mode=payload.async_mode.unwrap_or(true);
    let max_batches=payload.max_batches;
    if async_mode{
        tokio::spawn(async move{
            // `run_with` is internally re-entrancy guarded, so a double POST is
            // a no-op rather than two concurrent writers.
            job.run_with(max_batches).await;
        });
        Json(serde_json::json!({"success":true,"started":true,"async":true})).into_response()
    }else{
        let cp=job.run_with(max_batches).await;
        let (updated,skipped,errors)=cp.totals();
        Json(serde_json::json!({"success":true,"started":true,"async":false,
            "totals":{"updated":updated,"skipped":skipped,"errors":errors},
            "all_shards_complete":cp.all_complete()})).into_response()
    }
}

/// GET /memory/verify — post-migration vector distribution + semantic proof.
///
/// Runs the read-only acceptance probe and reports, per query, the best cosine
/// similarity the live ANN path actually returns. This is the evidence that the
/// migration worked, rather than an assumption that it did.
async fn memory_verify_handler(State(state):State<Arc<AppState>>)->impl IntoResponse{
    let dist=memory::migration::verify_distribution(&state.human_brain).await;
    let integrity=memory::migration::verify_embedding_integrity(&state.human_brain).await;
    let queries=memory::migration::acceptance_queries();
    let probes=memory::migration::probe_retrieval(&state.human_brain,&queries,12).await;
    Json(serde_json::json!({
        "success":true,
        "distribution":dist,
        "integrity":integrity,
        "probes":probes,
    }))
}

/// GET /memory/integrity — fast stored-vs-current embedding and ANN sanity check.
async fn memory_integrity_handler(State(state):State<Arc<AppState>>)->impl IntoResponse{
    let integrity=memory::migration::verify_embedding_integrity(&state.human_brain).await;
    Json(serde_json::json!({
        "success":true,
        "integrity":integrity,
    }))
}

async fn skills_list_handler(State(state):State<Arc<AppState>>)->impl IntoResponse{
    let skills=state.brain.skills().await;
    Json(serde_json::json!({"success":true,"count":skills.len(),"skills":skills}))
}

/// POST /skills/register — add or replace a procedural-memory skill.
async fn skill_register_handler(State(state):State<Arc<AppState>>,Json(payload):Json<SkillRegisterRequest>)->impl IntoResponse{
    let skill=memory::Skill::new(payload.name.clone(),payload.description.clone(),payload.triggers.clone());
    state.brain.register_skill(skill).await;
    Json(serde_json::json!({"success":true,"name":payload.name,"triggers":payload.triggers}))
}

/// POST /skills/attempt — record a skill outcome and return its success rate.
async fn skill_attempt_handler(State(state):State<Arc<AppState>>,Json(payload):Json<SkillAttemptRequest>)->impl IntoResponse{
    match state.brain.record_skill_attempt(&payload.name,payload.success).await{
        Some(rate)=>Json(serde_json::json!({"success":true,"name":payload.name,"success_rate":rate})).into_response(),
        None=>Json(serde_json::json!({"success":false,"error":"unknown skill"})).into_response(),
    }
}

async fn human_brain_insights_handler(State(state):State<Arc<AppState>>)->impl IntoResponse{let memory=state.human_brain.get_formatted_human_context(15).await;let(total_insights,occurrences)=state.human_brain.get_stats().await;Json(serde_json::json!({"success":true,"memory":memory,"total_insights":total_insights,"total_occurrences":occurrences}))}
/// POST /human-brain/chat — LEGACY NAME, thin alias, ONE cognitive loop.
///
/// The legacy path is kept because live clients call it (`chat.py:6`,
/// `teacher/index.html:251`, `teach.html:254`). There is no longer a second
/// conversation implementation: this delegates to the cognitive engine, so the
/// answer-source decision, the router, and the recorded experience are byte-for-byte
/// the same as `/brain/chat`. The response keeps `reply` / `memory_used` /
/// `total_insights` for those clients and adds the routing evidence.
async fn human_brain_chat_handler(State(state):State<Arc<AppState>>,Json(payload):Json<ChatRequest>)->impl IntoResponse{
    let a=state.brain.think_routed(&payload.message).await;
    // One loop ⇒ one place records experiences. Mirrors brain_chat_handler exactly
    // (unverified model output is collected as UNREVIEWED and never trained on).
    {let mut lp=state.learning.lock().await;
        lp.observe(
            learning::record::ExperienceRecord::new(now_secs(),"http-legacy",
                learning::record::ExperienceKind::Conversation,
                &payload.message,&a.reply,
                learning::record::SourceCategory::ModelGenerated,"ds-live")
                .with_decision(a.decision.as_str())
                .with_model(a.source.clone())
                .with_memory(a.memories_supplied.clone()),
            now_secs());}
    let(total_insights,occurrences)=state.human_brain.get_stats().await;
    Json(serde_json::json!({
        "success":true,
        "reply":a.reply,
        "memory_used":a.memory_used,
        "total_insights":total_insights,
        "total_occurrences":occurrences,
        "confidence":a.confidence,
        "retrieval_strength":a.retrieval_strength,
        "decision":a.decision,
        "source":a.source,
        "alias_of":"/brain/chat",
        "deprecated":"/human-brain/chat is an alias for /brain/chat; prefer /brain/chat",
    }))
}
async fn human_brain_rlhf_handler(State(state):State<Arc<AppState>>,Json(payload):Json<RlhfRequest>)->Response{
    // A reward is an OBSERVED OUTCOME. The acquisition says where the write came from;
    // it does not say the reward makes the content trustworthy — nothing can.
    let acq=write_acquisition("/human-brain/rlhf","human_brain");
    match state.human_brain.apply_rlhf_feedback(&acq,&payload.category,&payload.phrase,payload.reward).await{
        Ok(())=>Json(serde_json::json!({
            "success":true,
            "message":"reward recorded as an observed outcome",
            "category":payload.category,
            "phrase":payload.phrase,
            "observed_reward":payload.reward,
            "provenance":{"acquisition":acq.summary(),"mechanism":acq.mechanism.as_str()},
            "trust_note":"a reward is an outcome signal; it grants no trust, no ranking priority and no GC immunity",
        })).into_response(),
        // Distinguish "your input is malformed" from "the boundary is closed". The
        // middleware normally intercepts the frozen case, so this is defence in depth.
        Err(e)=>{
            let code=if state.human_brain.ingestion().is_open(){StatusCode::BAD_REQUEST}else{StatusCode::SERVICE_UNAVAILABLE};
            (code,Json(serde_json::json!({"success":false,
                "error":if code==StatusCode::BAD_REQUEST{"invalid_reward"}else{"ingestion_frozen"},
                "message":e}))).into_response()
        }
    }
}
// ── Step 5: the human-teaching → learning-pipeline bridge ────────────────────

/// Turn HUMAN-AUTHORED content into an `ExperienceRecord` and observe it.
///
/// WHY THIS EXISTS
/// ---------------
/// `/human-brain/teach` and `/human-brain/conv-pair` used to write rows into
/// `human_learning_vectors` and stop there. Nothing carried them into the
/// `ReplayBuffer`, so the existing ~9,600 rows — the highest-quality,
/// human-authored material the system has — never influenced the model at all.
///
/// The verification is `UserApproved` and the source is `HumanAuthored`. That is
/// a statement of fact, not an invented score: a human typed the content, which
/// is exactly the strongest evidence available, and `evaluate()` (in
/// `learning/record.rs`) derives eligibility from it under its existing rules.
/// `HumanAuthored` is also `SourceCategory::is_external()`, so this is precisely
/// the material that counters self-training collapse.
///
/// `input` is what the knowledge is *for* (the question / topic) and `response`
/// is the knowledge itself, so the pair trains question → answer.
async fn observe_teaching(
    state:&Arc<AppState>,
    session:&str,
    input:&str,
    response:&str,
) -> learning::pipeline::ObserveOutcome {
    let now=now_secs();
    let mut rec=learning::record::ExperienceRecord::new(now,session,
        learning::record::ExperienceKind::Conversation,
        input,response,
        learning::record::SourceCategory::HumanAuthored,"ds-live")
        .with_verification(learning::record::VerificationResult::UserApproved)
        .with_model("human-teaching");
    // A human authored this, so the observed signal is positive rather than the
    // silence that `UserFeedback::None` means. This is what raises the inferred
    // quality above "unreviewed" and makes the record eligible.
    rec.observed.user_feedback=learning::record::UserFeedback::Positive;
    let mut lp=state.learning.lock().await;
    lp.observe(rec,now)
}

async fn human_brain_conv_pair_handler(State(state):State<Arc<AppState>>,Json(payload):Json<ConvPairRequest>)->impl IntoResponse{
    let acq=write_acquisition("/human-brain/conv-pair","human_brain");
    let stored=state.human_brain.record_conv_pair(&acq,&payload.question,&payload.answer).await;
    // Step 5: the pair now ALSO becomes training signal, not just a memory row.
    let learned=observe_teaching(&state,"human-conv-pair",&payload.question,&payload.answer).await;
    let(total_insights,_)=state.human_brain.get_stats().await;
    Json(serde_json::json!({
        "success":true,
        "message":"Conversation pair trained & saved",
        "question":payload.question,
        "answer":payload.answer,
        "total_insights":total_insights,
        "memory_stored":stored,
        "learning":{"experience_id":learned.experience_id,"eligibility":learned.eligibility,
            "use_as":learned.use_as,"entered_replay":learned.entered_replay,"reason":learned.reason},
    }))
}
async fn human_brain_teach_handler(State(state):State<Arc<AppState>>,Json(payload):Json<TeachRequest>)->impl IntoResponse{
    let acq=write_acquisition("/human-brain/teach","human_brain");
    state.human_brain.record_insight(&acq,&payload.category,&payload.phrase,&payload.context,&payload.nuance).await;
    // The taught fact is the ANSWER; the phrase is what it answers.
    let answer=if payload.context.trim().is_empty(){
        payload.nuance.clone()
    }else if payload.nuance.trim().is_empty(){
        payload.context.clone()
    }else{
        format!("{}\n{}",payload.context,payload.nuance)
    };
    let learned=observe_teaching(&state,"human-teach",&payload.phrase,&answer).await;
    let(total_insights,occurrences)=state.human_brain.get_stats().await;
    Json(serde_json::json!({
        "success":true,
        "message":"Knowledge taught & saved to Rust persistent memory",
        "category":payload.category,
        "phrase":payload.phrase,
        "total_insights":total_insights,
        "total_occurrences":occurrences,
        "learning":{"experience_id":learned.experience_id,"eligibility":learned.eligibility,
            "use_as":learned.use_as,"entered_replay":learned.entered_replay,"reason":learned.reason},
    }))
}

// ── Tool layer (Increment 2) ─────────────────────────────────────────────────

#[derive(Deserialize)] struct ToolCallRequest { tool: String, #[serde(default)] args: serde_json::Value }
#[derive(Deserialize)] struct ProcessRequest { message: String }
#[derive(Deserialize)] struct TrainTextRequest {
    /// Training pairs: [prompt, completion].
    #[serde(default)] pairs: Vec<(String, String)>,
    /// Optional raw corpus, split into sliding next-token examples.
    #[serde(default)] corpus: Option<String>,
    #[serde(default)] lr: Option<f32>,
    #[serde(default)] steps: Option<usize>,
    #[serde(default)] batch_size: Option<usize>,
    #[serde(default)] save: Option<bool>,
    /// Optional cap on how many examples to build from the corpus. `None`
    /// (default) means the ENTIRE corpus is used — no silent truncation.
    #[serde(default)] max_examples: Option<usize>,
    /// Number of full passes over the dataset. When provided, `steps` is
    /// derived as `epochs * ceil(total / batch_size)` and the index order is
    /// re-shuffled at every epoch boundary (seeded, reproducible). When `None`,
    /// the legacy `% total` wrap-around loop is used unchanged.
    #[serde(default)] epochs: Option<usize>,
    /// Seed for the per-epoch shuffle. `None` ⇒ a fixed default so a run is
    /// reproducible by default.
    #[serde(default)] seed: Option<u64>,
    /// Phase Gamma: number of length buckets for the epoch sampler. `None` ⇒ the
    /// default (`DEFAULT_BUCKETS`). `1` disables bucketing and falls back to the
    /// flat per-epoch shuffle of Phase Beta. Bucketing keeps each batch's
    /// sequences near-equal in length so padding is minimised; it is deterministic
    /// and seeded, so convergence/determinism proofs still hold.
    #[serde(default)] buckets: Option<usize>,
    /// Phase Delta: train on contiguous `seq_len` segments (ONE forward pass per
    /// segment, EVERY position supervised) instead of sliding windows. This makes
    /// the per-token compute linear. `false` (default) keeps the sliding-window
    /// path, which is still used by evaluation.
    #[serde(default)] segmented: Option<bool>,
    /// Foundation #2 — THE FUEL LINE: train straight from a memory-mapped token
    /// SHARD instead of raw text. The engine maps the file, checks its tokenizer
    /// fingerprint against our own, and reads `u32` ids out of the map — no JSON,
    /// no re-tokenization. A mismatch REFUSES to load.
    #[serde(default)] shard: Option<String>,
}
#[derive(Deserialize)] struct EvalRequest {
    #[serde(default)] pairs: Vec<(String, String)>,
    #[serde(default)] corpus: Option<String>,
    #[serde(default)] limit: Option<usize>,
}
// ── Phase 1.5 tokenizer request type ─────────────────────────────────────────
#[derive(Deserialize)] struct TokenizerRequest {
    #[serde(default)] corpus: Vec<String>,
    #[serde(default)] target_vocab: Option<usize>,
    #[serde(default)] model_vocab_size: Option<usize>,
    /// Write the trained merges back to `brain_weights.bin`. OFF by default.
    ///
    /// `brain_weights.bin` is a bincode dump of `TransformerWeights` INCLUDING its
    /// tokenizer, so persisting merges rewrites the model file. The shipped model was
    /// trained against byte-level ids (0..=255), while learned merges emit ids from 256
    /// up to `target_vocab` — so persisting merges without also re-embedding hands the
    /// model token ids it has never seen. Opt in only when that retraining is planned.
    #[serde(default)] persist: Option<bool>,
}
// ── Learning / perception / agency request types ─────────────────────────────
#[derive(Deserialize)] struct LearnDoc { text: String }
#[derive(Deserialize)] struct LearnRequest {
    #[serde(default)] documents: Vec<LearnDoc>,
    #[serde(default)] steps: Option<usize>,
    #[serde(default)] seq_len: Option<usize>,
    #[serde(default)] lr: Option<f32>,
    #[serde(default)] batch_size: Option<usize>,
    #[serde(default)] val_frac: Option<f32>,
    #[serde(default)] vocab_size: Option<usize>,
    #[serde(default)] embed_dim: Option<usize>,
    #[serde(default)] hidden_dim: Option<usize>,
    #[serde(default)] num_layers: Option<usize>,
    #[serde(default)] num_heads: Option<usize>,
}
#[derive(Deserialize)] struct PerceiveRequest {
    #[serde(default)] url: Option<String>,
    #[serde(default)] text: Option<String>,
    #[serde(default)] limit: Option<usize>,
    #[serde(default)] ingest: Option<bool>,
}
#[derive(Deserialize)] struct AgencyRequest {
    #[serde(default)] ticks: Option<u64>,
    /// Sources the agent may choose to perceive.
    #[serde(default)] sources: Vec<String>,
    #[serde(default)] steps: Option<usize>,
    #[serde(default)] seq_len: Option<usize>,
}

// ── Increment 5 request types ────────────────────────────────────────────────
#[derive(Deserialize)] struct WorldObserveRequest { observation: perception::Observation }
#[derive(Deserialize)] struct WorldInferRequest {
    subject: String,
    predicate: String,
    #[serde(default)] value: serde_json::Value,
    #[serde(default)] confidence: Option<f32>,
}
#[derive(Deserialize)] struct WorldForgetRequest { #[serde(default)] min_effective: Option<f32> }
#[derive(Deserialize)] struct IdentityReviseRequest {
    kind: String,
    #[serde(default)] key: String,
    #[serde(default)] value: String,
}
#[derive(Deserialize)] struct VisionRequest { #[serde(default)] bytes: Option<Vec<u8>> }
#[derive(Deserialize)] struct AudioRequest { #[serde(default)] pcm: Vec<f32> }

/// POST /brain/process — the full perceive → reason → act → learn turn.
async fn brain_process_handler(State(state):State<Arc<AppState>>,Json(payload):Json<ProcessRequest>)->impl IntoResponse{
    let outcome=state.brain.process(&payload.message).await;

    // Phase 2: a tool call has REAL verification evidence — the tool either worked
    // or it did not. That makes this the POSITIVE path: a verified experience is
    // eligible and enters the replay buffer.
    let (kind,verif,source)=(match outcome.steps.iter().rev().find(|s|s.tool.is_some()){
        Some(step) if step.ok==Some(true)=>(learning::record::ExperienceKind::ToolUse,
            learning::record::VerificationResult::ToolSucceeded,
            learning::record::SourceCategory::VerifiedToolResult),
        Some(_)=>(learning::record::ExperienceKind::ToolUse,
            learning::record::VerificationResult::ToolFailed,
            learning::record::SourceCategory::VerifiedToolResult),
        None=>(learning::record::ExperienceKind::Conversation,
            learning::record::VerificationResult::Unverified,
            learning::record::SourceCategory::ModelGenerated),
    });
    let tools_called:Vec<String>=outcome.steps.iter().filter_map(|s|s.tool.clone()).collect();
    let tools_args:Vec<String>=outcome.steps.iter().filter_map(|s|s.reason.clone().or(s.decision.clone().into())).collect();
    let tools_out:Vec<String>=outcome.steps.iter().filter_map(|s|s.output.clone().or(s.error.clone())).collect();
    let experience={let mut lp=state.learning.lock().await;
        let mut rec=learning::record::ExperienceRecord::new(now_secs(),"http",kind,
            &payload.message,&outcome.reply,source,"ds-live")
            .with_verification(verif)
            .with_model("process-loop")
            .with_decision(outcome.final_decision.clone())
            .with_tools(tools_called,tools_args,tools_out);
        rec.observed.tool_succeeded=match verif{
            learning::record::VerificationResult::ToolSucceeded=>Some(true),
            learning::record::VerificationResult::ToolFailed=>Some(false),
            _=>None};
        lp.observe(rec, now_secs())};

    Json(serde_json::json!({
        "success":true,
        "reply":outcome.reply,
        "final_decision":outcome.final_decision,
        "iterations":outcome.iterations,
        "memory_used":outcome.memory_used,
        "retrieval_strength":outcome.retrieval_strength,
        "steps":outcome.steps,
        "experience":experience,
    }))
}

/// Build next-token examples from prompt→completion pairs and/or a raw corpus.
/// Shared by `/brain/train` (which updates) and `/brain/eval` (which only scores).
///
/// `cap` bounds the number of examples returned. `None` means NO cap — the whole
/// corpus is available, which is what training needs. There is deliberately no
/// hard-coded ceiling here: silently dropping data made coverage impossible to
/// reason about.
fn build_examples(
    w: &neural_network::TransformerWeights,
    pairs: &[(String, String)],
    corpus: Option<&str>,
    cap: Option<usize>,
) -> Vec<(Vec<usize>, usize)> {
    let maxc = w.config.seq_len.saturating_sub(1).max(1);
    let mut ex: Vec<(Vec<usize>, usize)> = Vec::new();
    for (prompt, completion) in pairs {
        let text = format!("{} {}", prompt, completion);
        let toks = w.tokenize(&text);
        for i in 1..toks.len() {
            let start = i.saturating_sub(maxc);
            ex.push((toks[start..i].to_vec(), toks[i]));
        }
    }
    if let Some(c) = corpus {
        let toks = w.tokenize(c);
        for i in 1..toks.len() {
            let start = i.saturating_sub(maxc);
            ex.push((toks[start..i].to_vec(), toks[i]));
        }
    }
    if let Some(n) = cap {
        ex.truncate(n);
    }
    ex
}

/// Phase Delta: build contiguous, non-overlapping training SEGMENTS from the same
/// inputs `build_examples` accepts.
///
/// Each document is split by [`crate::train::segments_of`] into runs of at most
/// `seq_len` tokens, so a token is processed by exactly one forward pass. Each
/// element is `(segment_tokens, 0)` — the trailing `0` is the unused target slot
/// of the shared example tuple.
fn build_segments(
    w: &neural_network::TransformerWeights,
    pairs: &[(String, String)],
    corpus: Option<&str>,
) -> Vec<(Vec<usize>, usize)> {
    let seq = w.config.seq_len;
    let mut out: Vec<(Vec<usize>, usize)> = Vec::new();
    for (prompt, completion) in pairs {
        let text = format!("{} {}", prompt, completion);
        let toks = w.tokenize(&text);
        for seg in crate::train::segments_of(&toks, seq) {
            out.push((seg, 0));
        }
    }
    if let Some(c) = corpus {
        let toks = w.tokenize(c);
        for seg in crate::train::segments_of(&toks, seq) {
            out.push((seg, 0));
        }
    }
    out
}

/// Foundation #2 — the offline PACKER.
///
/// `<bin> --pack-shard <in.jsonl> <out.shard>` turns a corpus of
/// `{"prompt":..,"response":..}` rows into a token shard: every row is tokenized
/// ONCE with the SERVING tokenizer and the ids are written as raw `u32`. Training
/// then reads them through an mmap with no JSON and no re-tokenization, and the
/// fingerprint gate refuses any shard built by a different tokenizer.
fn pack_shard_cli(input: &str, output: &str) -> Result<(), String> {
    let model_path = neural_network::model_write_path();
    let w = neural_network::TransformerWeights::load_verified(&model_path)
        .map_err(|e| format!("cannot load {} for the tokenizer: {e}", model_path.display()))?;
    let text = std::fs::read_to_string(input).map_err(|e| format!("{input}: {e}"))?;
    let mut ids: Vec<u32> = Vec::new();
    let mut docs = 0usize;
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let row: serde_json::Value =
            serde_json::from_str(line).map_err(|e| format!("{input}: bad json: {e}"))?;
        let p = row.get("prompt").and_then(|v| v.as_str()).unwrap_or("");
        let r = row.get("response").and_then(|v| v.as_str()).unwrap_or("");
        if p.is_empty() && r.is_empty() {
            continue;
        }
        for t in w.tokenize(&format!("{p} {r}")) {
            ids.push(t as u32);
        }
        docs += 1;
    }
    let fp = learning::lifecycle::tokenizer_fingerprint(&w.tokenizer);
    let meta = crate::train::shard::write_shard(output, &ids, w.config.vocab_size as u32, &fp)
        .map_err(|e| format!("{output}: {e}"))?;
    println!(
        "[pack-shard] {docs} docs -> {} tokens -> {output} (vocab={} fingerprint={})",
        meta.token_count,
        meta.vocab_size,
        &meta.fingerprint[..meta.fingerprint.len().min(12)]
    );
    Ok(())
}

/// POST /brain/train — real gradient descent (backprop + AdamW) on the Transformer.
///
/// Training is CPU-bound, so it runs on a blocking thread while holding the
/// weights lock (inference pauses for the duration — keep `steps` small).
/// Accepts `pairs` (prompt→completion) and/or a raw `corpus` (sliding windows).
/// Where the optimizer checkpoint lives (weights go to `brain_weights.bin`).
const OPTIMIZER_CKPT: &str = "atlas_optimizer.bin";

/// Default number of length buckets for the epoch sampler. Chosen so a corpus of
/// a few thousand token windows yields buckets of tens of examples: narrow enough
/// to group similar lengths, wide enough to keep batches full.
const DEFAULT_BUCKETS: usize = 8;

async fn brain_train_handler(State(state):State<Arc<AppState>>,Json(payload):Json<TrainTextRequest>)->impl IntoResponse{
    let weights=state.human_brain.transformer_handle();
    let lr=payload.lr.unwrap_or(1e-3).clamp(1e-6,1.0);
    let legacy_steps=payload.steps.unwrap_or(1).clamp(1,1000);
    let epochs=payload.epochs.filter(|&e|e>0);
    let max_examples=payload.max_examples;
    let seed=payload.seed.unwrap_or(0x41544C4153); // "ATLAS" default seed
    let batch_size=payload.batch_size.unwrap_or(4).clamp(1,256);
    let buckets=payload.buckets;
    let segmented=payload.segmented.unwrap_or(false);
    let shard_path=payload.shard.clone();
    let save=payload.save.unwrap_or(false);
    let pairs=payload.pairs.clone();
    let corpus=payload.corpus.clone();
    let train_opt=state.train_opt.clone();
    let out=tokio::task::block_in_place(||{
        tokio::runtime::Handle::current().block_on(async move{
            let mut w=weights.lock().await;
            let mut opt=train_opt.lock().await;
            // Phase Delta: segmented training builds contiguous `seq_len` chunks
            // (one forward pass per chunk, linear compute). Otherwise the sliding
            // window builds one example per token position. No hard ceiling:
            // `max_examples=None` uses the WHOLE corpus.
            // Foundation #2 — THE FUEL LINE: a `shard` path short-circuits text
            // entirely. The file is MAPPED, its fingerprint gated against OUR
            // tokenizer, and the ids are read straight out of the map.
            let mut shard_tokens=0usize;
            let mut shard_mapped=false;
            let mut ex=if let Some(p)=shard_path.as_deref(){
                let fp=learning::lifecycle::tokenizer_fingerprint(&w.tokenizer);
                let s=match crate::train::shard::Shard::open(p,w.config.vocab_size as u32,&fp){
                    Ok(s)=>s,
                    Err(e)=>return serde_json::json!({"success":false,"error":format!("shard refused: {e}")}),
                };
                shard_tokens=s.len();
                shard_mapped=s.is_mapped();
                let mut out:Vec<(Vec<usize>,usize)>=Vec::new();
                for g in crate::train::shard::segments_of_shard(s.tokens(),w.config.seq_len){
                    out.push((g,0));
                }
                out
            }else if segmented{
                build_segments(&w,&pairs,corpus.as_deref())
            }else{
                build_examples(&w,&pairs,corpus.as_deref(),max_examples)
            };
            if let Some(n)=max_examples{ ex.truncate(n); }
            if ex.is_empty(){
                return serde_json::json!({"success":false,"error":"no training examples (provide pairs or corpus)"});
            }
            let total_examples=ex.len();
            // Token length of every example: the Phase Gamma sampler buckets on this
            // so a batch groups sequences of similar size.
            let lengths:Vec<usize>=ex.iter().map(|(ctx,_)|ctx.len()).collect();
            // Epoch mode derives the schedule from the tested pure planners, so
            // ordering and coverage have exactly one definition. `buckets>1` uses the
            // length-bucketed planner (Phase Gamma); `buckets<=1` falls back to the
            // flat per-epoch shuffle (Phase Beta). Legacy mode (no `epochs`) keeps its
            // original `% total` wrap-around for backward compatibility.
            let n_buckets=buckets.unwrap_or(DEFAULT_BUCKETS);
            let plan:Vec<crate::train::PlannedStep>=match epochs{
                Some(e) if n_buckets>1=>crate::train::plan_epochs_bucketed(
                    &lengths,
                    batch_size,
                    e,
                    n_buckets,
                    seed,
                    crate::train::corpus::Corpus::shuffle_indices,
                ),
                Some(e)=>crate::train::plan_epochs(
                    total_examples,
                    batch_size,
                    e,
                    seed,
                    crate::train::corpus::Corpus::shuffle_indices,
                ),
                None=>Vec::new(),
            };
            let steps=if epochs.is_some(){plan.len()}else{legacy_steps};
            // Batches per epoch. In epoch mode this is read back off the plan, which
            // is exact even when bucketing makes bucket sizes indivisible by the batch
            // size; legacy mode keeps the ceil estimate.
            let steps_per_epoch=if let Some(e)=epochs{
                steps/e.max(1)
            }else{
                (total_examples+batch_size-1)/batch_size
            };
            let seq=w.config.seq_len;
            let mut losses:Vec<f32>=Vec::new();
            let mut lrs:Vec<f32>=Vec::new();
            let mut consumed=0usize;
            // Phase Gamma telemetry: real (unpadded) tokens processed vs the tokens a
            // fixed-width padded kernel would have processed for the same batches.
            // `padding_overhead_pct` is the fraction of that work that padding adds.
            let mut real_tokens=0usize;
            let mut padded_tokens=0usize;
            // Coverage: which distinct example indices have been fed to the model
            // at least once. Length is bounded by the corpus size.
            let mut seen:Vec<bool>=vec![false;total_examples];
            let mut visited=0usize;
            let mark=|i:usize,seen:&mut Vec<bool>,visited:&mut usize|{
                if !seen[i]{seen[i]=true;*visited+=1;}
            };
            for s in 0..steps{
                // Warmup → cosine schedule, continuing ACROSS calls via the
                // persistent optimizer's global step counter.
                let global=opt.step_count();
                let sched=crate::train::lr_at(global,lr,10,10+steps as u32);
                // Phase Gamma: move POINTERS, not data. The batch is a vector of
                // references into `ex`; the context windows are never cloned.
                let batch:Vec<&(Vec<usize>,usize)>=match epochs{
                    Some(_)=>{
                        // Planner already decided the indices (and reshuffled at each
                        // epoch boundary / within each length bucket).
                        plan[s].batch.iter().map(|&i|{
                            mark(i,&mut seen,&mut visited);
                            &ex[i]
                        }).collect()
                    }
                    None=>{
                        let start=(s*batch_size)%total_examples;
                        (0..batch_size).map(|k|{
                            let i=(start+k)%total_examples;
                            mark(i,&mut seen,&mut visited);
                            &ex[i]
                        }).collect()
                    }
                };
                // Padding telemetry: what a fixed-width kernel would pad this batch to.
                let batch_max=batch.iter().map(|e|e.0.len().min(seq)).max().unwrap_or(0);
                real_tokens+=batch.iter().map(|e|e.0.len().min(seq)).sum::<usize>();
                padded_tokens+=batch_max*batch.len();
                let r=if segmented{
                    crate::train::train_on_batch_segmented_ref(&mut w,&mut opt,&batch,sched,1.0)
                }else{
                    crate::train::train_on_batch_ref(&mut w,&mut opt,&batch,sched,1.0)
                };
                if r.examples==0{break;}
                consumed+=r.examples;
                losses.push(r.loss);
                lrs.push(sched);
            }
            // A completed epoch is one full pass over the dataset, i.e. `total`
            // examples consumed. Using total (not steps_per_epoch * batch_size)
            // keeps the count exact when the corpus is not a multiple of the
            // batch size (the last batch of each epoch is short).
            let epochs_completed=consumed/total_examples.max(1);
            let pct_of_corpus=if total_examples>0{
                (visited as f64/total_examples as f64)*100.0
            }else{0.0};
            let first=losses.first().copied().unwrap_or(0.0);
            let last=losses.last().copied().unwrap_or(0.0);
            // Persist the FULL training state — weights AND optimizer moments — so a
            // restart RESUMES this run instead of starting a new one.
            let (saved,saved_opt)=if save{
                let mp=crate::neural_network::model_write_path();
                (w.save_to_file(&mp.to_string_lossy()).is_ok(),
                 opt.save_to_file(OPTIMIZER_CKPT).is_ok())
            }else{(false,false)};
            serde_json::json!({
                "success":true,
                "examples":total_examples,
                "steps":steps,
                "steps_per_epoch":steps_per_epoch,
                "batch_size":batch_size,
                "optimizer_steps":opt.step_count(),
                "examples_consumed":consumed,
                "epochs_completed":epochs_completed,
                "unique_examples_seen":visited,
                "pct_of_corpus":pct_of_corpus,
                "first_loss":first,
                "last_loss":last,
                "loss_delta":first-last,
                "base_lr":lr,
                "seed":seed,
                "buckets":n_buckets,
                "segmented":segmented,
                "real_tokens":real_tokens,
                "padded_tokens":padded_tokens,
                "padding_overhead_pct":if padded_tokens>0{
                    (1.0-real_tokens as f64/padded_tokens as f64)*100.0
                }else{0.0},
                "saved":saved,
                "optimizer_saved":saved_opt,
                "shard_tokens":shard_tokens,
                "shard_mapped":shard_mapped,
                "losses":losses,
                "lrs":lrs,
            })
        })
    });
    Json(out)
}

/// POST /brain/eval — score loss WITHOUT updating weights.
///
/// Used to measure a training run against held-out examples, and to verify that
/// a checkpoint still carries its learning after a process restart.
async fn brain_eval_handler(State(state):State<Arc<AppState>>,Json(payload):Json<EvalRequest>)->impl IntoResponse{
    let weights=state.human_brain.transformer_handle();
    let pairs=payload.pairs.clone();
    let corpus=payload.corpus.clone();
    let limit=payload.limit.unwrap_or(64).clamp(1,2000);
    let out=tokio::task::block_in_place(||{
        tokio::runtime::Handle::current().block_on(async move{
            let w=weights.lock().await;
            let mut ex=build_examples(&w,&pairs,corpus.as_deref(),None);
            ex.truncate(limit);
            if ex.is_empty(){
                return serde_json::json!({"success":false,"error":"no examples (provide pairs or corpus)"});
            }
            let mut total=0.0f64;
            let mut scored=0usize;
            let mut sample:Vec<f32>=Vec::new();
            for (ctx,tgt) in &ex{
                let loss=crate::train::forward_loss_only(&w,ctx,*tgt);
                if loss.is_finite(){ total+=loss as f64; scored+=1; }
                if sample.len()<8 { sample.push((loss*1000.0).round()/1000.0); }
            }
            let mean=if scored>0 { total/scored as f64 } else { 0.0 };
            serde_json::json!({
                "success":true,
                "examples":ex.len(),
                "scored":scored,
                "mean_loss":mean,
                "perplexity":mean.exp(),
                "sample_losses":sample,
            })
        })
    });
    Json(out)
}

// ── Increment 5 handlers: perception → world model → identity ────────────────

/// GET /world — the world model: observed vs inferred beliefs, with freshness.
async fn world_view_handler(State(state):State<Arc<AppState>>)->impl IntoResponse{
    let beliefs=state.brain.world_view().await;
    let observed=beliefs.iter().filter(|b| b["provenance"]=="observed").count();
    let inferred=beliefs.iter().filter(|b| b["provenance"]=="inferred").count();
    Json(serde_json::json!({
        "success":true,
        "count":beliefs.len(),
        "observed":observed,
        "inferred":inferred,
        "half_life_secs":state.brain.world_half_life().await,
        "summary":state.brain.world_summary(6).await,
        "beliefs":beliefs,
    }))
}

/// POST /world/observe — ingest a structured observation into the world model.
async fn world_observe_handler(State(state):State<Arc<AppState>>,Json(payload):Json<WorldObserveRequest>)->impl IntoResponse{
    let beliefs=state.brain.ingest(payload.observation).await;
    Json(serde_json::json!({
        "success":true,
        "beliefs_updated":beliefs.len(),
        "beliefs":beliefs,
        "world_size":state.brain.world_len().await,
    }))
}

/// POST /world/infer — record a derived (INFERRED) belief.
async fn world_infer_handler(State(state):State<Arc<AppState>>,Json(payload):Json<WorldInferRequest>)->impl IntoResponse{
    let conf=payload.confidence.unwrap_or(0.6).clamp(0.0,1.0);
    let belief=state.brain.infer_belief(&payload.subject,&payload.predicate,payload.value,conf).await;
    Json(serde_json::json!({"success":true,"belief":belief}))
}

/// POST /world/forget — decay-prune stale beliefs.
async fn world_forget_handler(State(state):State<Arc<AppState>>,Json(payload):Json<WorldForgetRequest>)->impl IntoResponse{
    let min=payload.min_effective.unwrap_or(0.05).clamp(0.0,1.0);
    let removed=state.brain.forget_stale_beliefs(min).await;
    Json(serde_json::json!({"success":true,"removed":removed,"world_size":state.brain.world_len().await}))
}

/// GET /identity — the self-model / personality layer.
async fn identity_view_handler(State(state):State<Arc<AppState>>)->impl IntoResponse{
    Json(serde_json::json!({"success":true,"identity":state.brain.identity_view().await}))
}

/// POST /identity/revise — update a self-property, preference, value or trait.
async fn identity_revise_handler(State(state):State<Arc<AppState>>,Json(payload):Json<IdentityReviseRequest>)->impl IntoResponse{
    let rev=state.brain.identity_set(&payload.kind,payload.key.clone(),payload.value.clone()).await;
    Json(serde_json::json!({
        "success":true,
        "kind":payload.kind,
        "key":payload.key,
        "value":payload.value,
        "revision":rev,
        "identity":state.brain.identity_view().await,
    }))
}

/// GET /perception — which perception models are attached (stubs by default).
async fn perception_view_handler(State(state):State<Arc<AppState>>)->impl IntoResponse{
    Json(serde_json::json!({"success":true,"models":state.brain.perception_describe()}))
}

/// POST /perception/vision — run the vision model over raw frame bytes.
async fn perception_vision_handler(State(state):State<Arc<AppState>>,Json(payload):Json<VisionRequest>)->impl IntoResponse{
    let bytes=payload.bytes.unwrap_or_default();
    let (obs,beliefs)=state.brain.perceive_vision(&bytes).await;
    Json(serde_json::json!({"success":true,"observation":obs,"beliefs":beliefs}))
}

/// POST /perception/audio — run the audio model over PCM samples.
async fn perception_audio_handler(State(state):State<Arc<AppState>>,Json(payload):Json<AudioRequest>)->impl IntoResponse{
    let (obs,beliefs)=state.brain.perceive_audio(&payload.pcm).await;
    Json(serde_json::json!({"success":true,"observation":obs,"beliefs":beliefs}))
}

/// POST /perception/sensors — read the attached sensors.
async fn perception_sensors_handler(State(state):State<Arc<AppState>>)->impl IntoResponse{
    let (obs,beliefs)=state.brain.perceive_sensors().await;
    Json(serde_json::json!({"success":true,"observation":obs,"beliefs":beliefs}))
}

/// GET /tools — every capability ATLAS can invoke, with its argument schema.
// ── Phase 1.5: tokenizer observability ───────────────────────────────────────
// Measures / learns BPE merges on a supplied corpus. Nothing here is inferred:
// every number returned comes from a real encode/decode pass.
async fn tokenizer_metrics_handler(State(state):State<Arc<AppState>>,Json(payload):Json<TokenizerRequest>)->impl IntoResponse{
    let weights=state.human_brain.transformer_handle();
    let corpus=payload.corpus.clone();
    let model_vocab=payload.model_vocab_size.unwrap_or(16000);
    let out=tokio::task::block_in_place(||{
        tokio::runtime::Handle::current().block_on(async move{
            if corpus.is_empty(){
                return serde_json::json!({"success":false,"error":"empty corpus: provide {\"corpus\":[\"doc\", ...]}"});
            }
            let w=weights.lock().await;
            let m=w.tokenizer.measure(&corpus,model_vocab);
            let lossless=m.roundtrip_lossless();
            let merges=w.tokenizer.merges.len();
            serde_json::json!({
                "success":true,
                "metrics":m,
                "merges":merges,
                "roundtrip_lossless":lossless,
            })
        })
    });
    Json(out)
}
async fn tokenizer_train_handler(State(state):State<Arc<AppState>>,Json(payload):Json<TokenizerRequest>)->impl IntoResponse{
    let weights=state.human_brain.transformer_handle();
    let corpus=payload.corpus.clone();
    let target=payload.target_vocab.unwrap_or(16000);
    let persist=payload.persist.unwrap_or(false);
    let out=tokio::task::block_in_place(||{
        tokio::runtime::Handle::current().block_on(async move{
            if corpus.is_empty(){
                return serde_json::json!({"success":false,"error":"empty corpus: provide {\"corpus\":[\"doc\", ...]}"});
            }
            let mut w=weights.lock().await;
            let report=w.tokenizer.train(&corpus,target);
            let m=w.tokenizer.measure(&corpus,target);
            let lossless=m.roundtrip_lossless();
            let gain=report.compression_gain();
            // Merges live INSIDE the model file, so training without saving is discarded on
            // the next restart -- which is precisely how the shipped model came to have 0
            // merges and a 100% byte-level tokenizer. Report persistence explicitly rather
            // than leaving the caller to assume it happened.
            let saved={let mp=crate::neural_network::model_write_path();persist&&w.save_to_file(&mp.to_string_lossy()).is_ok()};
            serde_json::json!({
                "success":true,
                "report":report,
                "metrics":m,
                "compression_gain":gain,
                "roundtrip_lossless":lossless,
                "persisted":saved,
                "note":if saved {
                    "merges written to brain_weights.bin"
                } else {
                    "merges are IN THIS PROCESS ONLY and are lost on restart; resend with {\"persist\":true} to write them to brain_weights.bin"
                },
            })
        })
    });
    Json(out)
}

// ── Learning: corpus → training → MEASURED proof ─────────────────────────────
/// Config for a learning run. Defaults are deliberately modest: the transformer
/// is pure-CPU and the 50M model costs ~7.4 s per step in release (see
/// `train::bench`), so a proof run uses a small model on purpose.
fn learn_config(req: &LearnRequest) -> neural_network::TransformerConfig {
    let embed = req.embed_dim.unwrap_or(64).clamp(16, 1024);
    let heads = req.num_heads.unwrap_or(4).clamp(1, 32);
    let head_dim = (embed / heads).max(1);
    neural_network::TransformerConfig {
        // Byte-level ids need >= 258 slots.
        vocab_size: req.vocab_size.unwrap_or(260).clamp(258, 4096),
        embed_dim: embed,
        hidden_dim: req.hidden_dim.unwrap_or(192).clamp(16, 8192),
        seq_len: req.seq_len.unwrap_or(32).clamp(2, 256),
        num_layers: req.num_layers.unwrap_or(3).clamp(1, 24),
        num_heads: heads,
        head_dim,
    }
}

/// POST /learn — train a model on the supplied corpus and report MEASURED
/// before/after performance on held-out documents.
async fn learn_handler(State(_s):State<Arc<AppState>>,Json(req):Json<LearnRequest>)->impl IntoResponse{
    if req.documents.is_empty(){
        return Json(serde_json::json!({"success":false,"error":"no documents: provide {\"documents\":[{\"text\":\"...\"}, ...]}"}));
    }
    let raw:Vec<(String,String)>=req.documents.iter().map(|d|(d.text.clone(),"request".to_string())).collect();
    let cfg=learn_config(&req);
    let seq_len=cfg.seq_len;
    let steps=req.steps.unwrap_or(200).clamp(0,20_000);
    let lr=req.lr.unwrap_or(0.03).clamp(1e-6,1.0);
    let batch=req.batch_size.unwrap_or(4).clamp(1,256);
    let val_frac=req.val_frac.unwrap_or(0.25).clamp(0.0,0.5);
    let out=tokio::task::block_in_place(||{
        let report=crate::train::learn::train_and_prove(raw,cfg,seq_len,steps,lr,batch,7,val_frac);
        let learned=report.learned();
        let summary=report.summary();
        serde_json::json!({"success":true,"learned":learned,"summary":summary,"report":report})
    });
    Json(out)
}

/// POST /perceive — REAL text perception. Fetch a URL (or accept text), reduce it
/// to readable text, emit structured observations and ingest them into the world
/// model. Reports measured counts, not estimates.
async fn perceive_handler(State(state):State<Arc<AppState>>,Json(req):Json<PerceiveRequest>)->impl IntoResponse{
    let limit=req.limit.unwrap_or(32).clamp(1,512);
    let doc=if let Some(url)=req.url.clone(){
        let p=perception::web::TextPerceiver::new();
        match p.fetch(&url).await{
            Ok(d)=>d,
            Err(e)=>return Json(serde_json::json!({"success":false,"error":e})),
        }
    }else if let Some(text)=req.text.clone(){
        perception::web::perceive("inline",&text)
    }else{
        return Json(serde_json::json!({"success":false,"error":"provide \"url\" or \"text\""}));
    };
    let obs=doc.observations(limit);
    let mut beliefs_created=0usize;
    if req.ingest.unwrap_or(true){
        for o in &obs{
            beliefs_created+=state.brain.ingest(o.clone()).await.len();
        }
    }
    Json(serde_json::json!({
        "success":true,
        "document":doc,
        "observations":obs.len(),
        "beliefs_created":beliefs_created,
        "world_size":state.brain.world_len().await,
    }))
}

/// POST /agency/tick — the autonomous loop.
///
/// With NO inbound goal, the agent chooses its own drive from internal state:
/// curiosity (perceive a source) or consolidation (train on what it gathered).
/// Every tick's decision, reason and outcome are returned.
async fn agency_tick_handler(State(state):State<Arc<AppState>>,Json(req):Json<AgencyRequest>)->impl IntoResponse{
    let ticks=req.ticks.unwrap_or(4).clamp(1,64);
    let steps=req.steps.unwrap_or(80).clamp(0,5000);
    let seq_len=req.seq_len.unwrap_or(24).clamp(2,256);
    let policy=cognition::agency::AgencyPolicy::default();
    let mut st=cognition::agency::AgentState{
        unseen_sources:req.sources.clone(),
        ..Default::default()
    };
    let perceiver=perception::web::TextPerceiver::new();
    let mut corpus:Vec<String>=Vec::new();
    let mut log:Vec<serde_json::Value>=Vec::new();
    let mut learning:Option<serde_json::Value>=None;

    for _ in 0..ticks{
        let action=policy.decide(&st);
        let drive=cognition::agency::drive_of(&action);
        let is_idle=matches!(action,cognition::agency::Action::Idle{..});
        let (ok,outcome)=match action{
            cognition::agency::Action::Perceive{url,..}=>{
                match perceiver.fetch(&url).await{
                    Ok(doc)=>{
                        corpus.push(doc.text.clone());
                        st.unseen_sources.retain(|u|u!=&url);
                        let mut created=0usize;
                        for o in doc.observations(16){ created+=state.brain.ingest(o).await.len(); }
                        st.pending_observations+=1;
                        st.documents_available=corpus.len();
                        (true,format!("perceived {url}: {} chars, {} sentences, {} belief(s)",doc.chars,doc.sentences,created))
                    }
                    Err(e)=>{
                        // LIVE-TESTING FINDING: without this, a dead source stays at
                        // the head of the queue and is retried every curiosity tick
                        // forever, so the agent never makes progress and never
                        // reaches consolidation. Drop the source and move on.
                        st.unseen_sources.retain(|u|u!=&url);
                        (false,format!("perceive failed for {url} (source dropped): {e}"))
                    }
                }
            }
            cognition::agency::Action::Consolidate{..}=>{
                if corpus.len()<2{
                    (false,format!("not enough material to consolidate ({} document(s))",corpus.len()))
                }else{
                    let raw:Vec<(String,String)>=corpus.iter().map(|t|(t.clone(),"perceived".to_string())).collect();
                    let cfg=neural_network::TransformerConfig{
                        vocab_size:260,embed_dim:64,hidden_dim:192,
                        seq_len,num_layers:3,num_heads:4,head_dim:16,
                    };
                    let r=crate::train::learn::train_and_prove(raw,cfg,seq_len,steps,0.03,2,7,0.25);
                    let learned=r.learned();
                    let summary=r.summary();
                    st.pending_observations=0;
                    learning=Some(serde_json::json!({"learned":learned,"summary":summary,"report":r}));
                    (true,format!("consolidated {} document(s): {summary}",corpus.len()))
                }
            }
            cognition::agency::Action::Idle{..}=>(true,"idle: nothing actionable".to_string()),
        };
        let productive=ok&&!is_idle;
        st.ticks+=1;
        if productive{ st.productive_ticks+=1; }
        log.push(serde_json::json!({
            "tick":st.ticks,
            "drive":drive,
            "productive":productive,
            "outcome":outcome,
        }));
    }
    Json(serde_json::json!({
        "success":true,
        "ticks":st.ticks,
        "productive_ticks":st.productive_ticks,
        "documents_gathered":corpus.len(),
        "log":log,
        "learning":learning,
    }))
}

// ── Phase 2: model router observability ──────────────────────────────────────
/// GET /router — which language backend is serving, and its measured health.
///
/// This is the honest answer to "what is actually generating the words": if no
/// real model is configured, the local Transformer is named, and the remote
/// backend reports exactly what is missing.
async fn router_handler(State(state):State<Arc<AppState>>)->impl IntoResponse{
    let status=state.router.status();
    let active=state.router.active_backend().map(|b|b.name().to_string());
    // The note is DERIVED from the backend actually serving, never hardcoded. A
    // fixed string here previously claimed "ATLAS runs entirely locally ... There
    // is no remote language model" while a configured remote teacher was in fact
    // the active backend — an observability endpoint that lied about the words.
    let note=match active.as_deref(){
        Some("remote-llm")=>"A configured remote teacher LLM is the ACTIVE backend and is \
            generating the replies; the local Transformer is the always-on fallback. Secrets \
            are never reported.".to_string(),
        Some(other)=>format!("The active backend is '{}'. Priority order is top-down: the \
            first AVAILABLE backend answers. Secrets are never reported.",other),
        None=>"No backend is available right now, so generation would return empty. Configure \
            ATLAS_LLM_URL + ATLAS_LLM_KEY for a remote teacher, or ensure brain_weights.bin is \
            loadable for the local Transformer. Secrets are never reported.".to_string(),
    };
    Json(serde_json::json!({
        "success":true,
        "router":state.router.name(),
        "active_backend":active,
        "stats":state.router.stats(),
        "backends":status,
        "note":note,
    }))
}

// ── Phase 2: learning pipeline endpoints ─────────────────────────────────────
fn now_secs()->u64{std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d|d.as_secs()).unwrap_or(0)}

/// GET /learning/status — the whole pipeline, including what is NOT happening.
async fn learning_status_handler(State(state):State<Arc<AppState>>)->impl IntoResponse{
    let lp=state.learning.lock().await;
    let s=lp.replay_stats();
    Json(serde_json::json!({
        "success":true,
        "dataset_version":lp.dataset_version,
        "dataset_hash":lp.dataset_hash(),
        "experiences_collected":lp.experiences.len(),
        "eligibility":lp.eligibility_counts(),
        "replay":s,
        // Phase C0 — the SAME admission decision the training path enforces, reported BEFORE
        // a run is attempted. `MIN_EXTERNAL_FRACTION` used to be checked only inside
        // `sample_train`, which had no production caller, so the guard never actually ran on
        // the real path. Reporting it here means an operator sees the refusal in advance
        // instead of discovering it by attempting a training run.
        "training_admission":lp.replay.admission(),
        "training_jobs":lp.jobs.len(),
        "latest_job":lp.jobs.last(),
        "promotion_decisions":lp.decisions.len(),
        "latest_decision":lp.decisions.last(),
        "production_checkpoint":lp.registry.production,
        "production_weights_loadable":lp.registry.production.as_ref()
            .map(|c|crate::learning::checkpoint::weights_loadable(&c.content_hash)),
        "production_weights_path":lp.registry.production.as_ref()
            .map(|c|crate::learning::checkpoint::weights_path(&c.content_hash)),
        "candidate_checkpoint":lp.registry.candidate,
        "rollback_available":lp.registry.can_rollback(),
        "history_len":lp.registry.history.len(),
        "note":"An experience is collected regardless of eligibility; only ELIGIBLE records enter replay. \
                Promotion requires finite held-out evaluation, no regression beyond 1%, a passing capability \
                suite, and at least one improvement.",
    }))
}

/// GET /learning/experiences — the per-experience trace, so the negative path is auditable.
async fn learning_experiences_handler(State(state):State<Arc<AppState>>)->impl IntoResponse{
    let lp=state.learning.lock().await;
    let traces:Vec<_>=lp.experiences.iter().rev().take(50).collect();
    Json(serde_json::json!({"success":true,"count":lp.experiences.len(),"showing":traces.len(),"experiences":traces}))
}

/// POST /learning/rollback — restore the previous production checkpoint.
async fn learning_rollback_handler(State(state):State<Arc<AppState>>)->impl IntoResponse{
    let mut lp=state.learning.lock().await;
    match lp.rollback(){
        Ok(id)=>Json(serde_json::json!({"success":true,"restored":id})),
        Err(e)=>Json(serde_json::json!({"success":false,"error":e})),
    }
}

// ── Phase A: production model lifecycle endpoints ────────────────────────────

#[derive(Deserialize)] struct ModelInstallRequest {
    /// Install by weights content hash...
    #[serde(default)] weights_hash: Option<String>,
    /// ...or by a checkpoint id known to the registry.
    #[serde(default)] checkpoint_id: Option<String>,
}

/// GET /model/production — what is ACTUALLY serving, and what could be installed.
async fn model_production_handler(State(state):State<Arc<AppState>>)->impl IntoResponse{
    let lp=state.learning.lock().await;
    let serving=state.production.current_fingerprint().await;
    let prod=lp.registry.production.clone();
    // Cheap checks: read the stored fingerprint only, never the model.
    let stored_fp=prod.as_ref()
        .and_then(|c|learning::lifecycle::ModelArtifact::load_fingerprint(&c.content_hash).ok());
    let installable=stored_fp
        .as_ref()
        .map(|fp|fp.is_compatible_with(state.production.fingerprint()));
    // Are the ARTIFACTS still on disk? The registry records a hash; the files behind
    // it can be missing (they were, after a checkpoint directory that never got
    // written). Without this field the API kept claiming a production checkpoint whose
    // next boot would refuse it — reported as installable: null with no reason.
    let (artifacts_present,artifacts_detail)=match prod.as_ref(){
        None=>(None,Some("no production checkpoint recorded".to_string())),
        Some(c)=>{
            let fp_ok=learning::lifecycle::ModelArtifact::load_fingerprint(&c.content_hash).is_ok();
            let w_ok=crate::learning::checkpoint::weights_loadable(&c.content_hash);
            let detail=match (fp_ok,w_ok){
                (true,true)=>"present",
                (false,false)=>"MISSING: no fingerprint and no weights — a restart cannot restore this checkpoint",
                (false,_)=>"MISSING: <hash>.fp.json — restart recovery and install will REFUSE it",
                (_,false)=>"MISSING or corrupt: <hash>.bin — restart recovery will REFUSE it",
            };
            (Some(fp_ok&&w_ok),Some(detail.to_string()))
        }
    };
    Json(serde_json::json!({
        "success":true,
        "serving":serving,
        "serving_description":serving.describe(),
        "boot_architecture":state.production.fingerprint(),
        "architecture_hash":state.production.fingerprint().hash(),
        "boot_file":state.production.boot_file(),
        "production_checkpoint":prod,
        "production_checkpoint_fingerprint":stored_fp,
        "production_checkpoint_installable":installable,
        "production_checkpoint_artifacts":artifacts_present,
        "production_checkpoint_artifacts_detail":artifacts_detail,
        "candidate_checkpoint":lp.registry.candidate,
        "rollback_available":lp.registry.can_rollback(),
        "history_len":lp.registry.history.len(),
        "note":"An artifact is installable only when its recorded architecture matches the boot \
                architecture exactly. A mismatch is refused, with every differing field named.",
    }))
}

/// POST /model/install — install a checkpoint into the LIVE model.
///
/// Gated twice: the supplied hash must resolve to a verifiable artifact, and its
/// architecture must match production. A refusal never mutates anything.
async fn model_install_handler(State(state):State<Arc<AppState>>,Json(req):Json<ModelInstallRequest>)->impl IntoResponse{
    let hash={let lp=state.learning.lock().await;
        let by_id=|id:&str|->Option<String>{
            lp.registry.production.as_ref().filter(|c|c.checkpoint_id==id).map(|c|c.content_hash.clone())
                .or_else(||lp.registry.candidate.as_ref().filter(|c|c.checkpoint_id==id).map(|c|c.content_hash.clone()))
                .or_else(||lp.registry.history.iter().find(|c|c.checkpoint_id==id).map(|c|c.content_hash.clone()))
        };
        match (&req.weights_hash,&req.checkpoint_id){
            (Some(h),_) if !h.is_empty()=>Some(h.clone()),
            (_,Some(id)) if !id.is_empty()=>by_id(id),
            _=>None,
        }};
    let Some(hash)=hash else{
        return Json(serde_json::json!({"success":false,
            "error":"provide \"weights_hash\", or a \"checkpoint_id\" known to the registry",
            "hint":"GET /model/production lists the production, candidate and history checkpoints"}));
    };
    // Gate, hash-verify and load BEFORE anything is mutated.
    let weights=match learning::lifecycle::ProductionModel::load_for_install(&hash,state.production.fingerprint()){
        Ok(w)=>w,
        Err(v)=>return Json(serde_json::json!({"success":false,"refused":true,
            "weights_hash":hash,"reason":v.reason,"mismatches":v.mismatches})),
    };
    match state.production.install(weights).await{
        learning::lifecycle::InstallOutcome::Installed(r)=>Json(serde_json::json!({
            "success":true,"installed":r,
            "note":"The serving model is now this one, and brain_weights.bin was updated so a \
                    restart converges on the same model."})),
        learning::lifecycle::InstallOutcome::Refused(v)=>Json(serde_json::json!({
            "success":false,"refused":true,"reason":v.reason,"mismatches":v.mismatches})),
    }
}

/// POST /model/rollback — restore the previous PRODUCTION MODEL (not just the registry).
///
/// Order matters: the target is loaded and gated FIRST, then installed into the live
/// model, and only then does the registry move. A failure therefore leaves the
/// registry describing what is actually serving.
async fn model_rollback_handler(State(state):State<Arc<AppState>>)->impl IntoResponse{
    let target={let lp=state.learning.lock().await;
        lp.registry.history.last().map(|c|(c.checkpoint_id.clone(),c.content_hash.clone()))};
    let Some((id,hash))=target else{
        return Json(serde_json::json!({"success":false,
            "error":"no previous production checkpoint is recorded, so there is nothing to roll back to"}));
    };
    let weights=match learning::lifecycle::ProductionModel::load_for_install(&hash,state.production.fingerprint()){
        Ok(w)=>w,
        Err(v)=>return Json(serde_json::json!({"success":false,"refused":true,"intended":id,
            "reason":v.reason,"mismatches":v.mismatches})),
    };
    let report=match state.production.install(weights).await{
        learning::lifecycle::InstallOutcome::Installed(r)=>r,
        learning::lifecycle::InstallOutcome::Refused(v)=>return Json(serde_json::json!({
            "success":false,"refused":true,"intended":id,"reason":v.reason,"mismatches":v.mismatches})),
    };
    // Move the registry only after the runtime has actually changed.
    let registry={let mut lp=state.learning.lock().await; lp.rollback()};
    Json(serde_json::json!({"success":true,"restored":id,"install":report,"registry":registry}))
}

// ── Phase B: data forensics over existing memory ─────────────────────────────

#[derive(Deserialize)] struct HistoricalReportRequest {
    /// How many rows to read. Bounded, because this walks the whole table.
    #[serde(default)] max_rows: Option<usize>,
    #[serde(default)] shortlist: Option<usize>,
    /// Walk order for the paged scan.
    ///
    /// `recent` (the default) reads the newest rows first, which makes any bounded scan a
    /// BIASED slice — every write stamps `last_updated`, so it returns what was written
    /// last rather than a sample. `id` walks insertion order instead, which is what lets a
    /// bounded scan reach populations the recency ordering cannot see.
    #[serde(default)] order: Option<human_brain::ScanOrder>,
    /// Narrow the report to one population.
    ///
    /// Without this, one dominant reward value can monopolise the shortlist and hide
    /// every other population in the table.
    #[serde(default)] filter: Option<learning::forensics::ForensicFilter>,
    /// Also run a whole-table `GROUP BY` (one `SELECT` per shard) and report the TRUE
    /// reward/category/frequency distribution, independent of `max_rows`.
    ///
    /// Defaults to `true`, because the paged slice is not a sample and must not be read
    /// as one.
    #[serde(default = "default_true_opt")] whole_table: Option<bool>,
}

fn default_true_opt() -> Option<bool> { Some(true) }

#[derive(Deserialize)] struct HistoricalReviewRequest {
    /// Content keys from the forensic shortlist.
    row_keys: Vec<String>,
    /// Must match the `order` used to produce that shortlist.
    ///
    /// The re-read has to reach the same rows the report showed; a shortlist built with
    /// `id` ordering cannot be resolved by a `recent`-ordered re-read.
    #[serde(default)] order: Option<human_brain::ScanOrder>,
    /// WHO is vouching. Required — an anonymous approval is not evidence.
    reviewer: String,
    /// `false` records an explicit rejection instead.
    #[serde(default = "default_true")] approve: bool,
    #[serde(default)] reason: String,
    #[serde(default)] session: Option<String>,
}

fn default_true()->bool{true}

/// Read up to `max_rows` memory rows across all shards, for offline forensics.
///
/// Bounded and per-shard so a large table cannot exhaust memory. Unreadable shards
/// are COUNTED rather than silently skipped: the report must be able to say how much
/// of the table it could not read.
async fn read_history(
    engine:&std::sync::Arc<HumanBrainEngine>,
    max_rows:usize,
    order:human_brain::ScanOrder,
)->(Vec<learning::forensics::HistoricalRow>,usize){
    const PAGE:i64=500;
    let per_shard=((max_rows.max(1)/6)+1) as i64;
    let mut out:Vec<learning::forensics::HistoricalRow>=Vec::new();
    let mut unreadable=0usize;
    for shard in 0..6usize{
        let mut offset=0i64;
        loop{
            if out.len()>=max_rows||offset>=per_shard{break;}
            let take=PAGE.min(per_shard-offset).max(1);
            match engine.scan_page(shard,offset,take,order).await{
                Ok(page)=>{
                    if page.is_empty(){break;}
                    offset+=page.len() as i64;
                    for r in page{
                        // `scan_page` now returns the quarantine state per row, so the
                        // forensic report and the review route can both tell a withdrawn row
                        // from an ordinary one. Before Phase C0 this information was dropped
                        // here, which is exactly how quarantined rows reached the shortlist.
                        let i=r.insight;
                        out.push(learning::forensics::HistoricalRow{
                            category:i.category,phrase:i.phrase,context:i.context,
                            nuance:i.human_nuance,frequency_count:i.frequency_count,
                            rl_reward_score:i.rl_reward_score,last_updated:i.last_updated,
                            quarantine:r.quarantine});
                        if out.len()>=max_rows{break;}
                    }
                }
                Err(e)=>{warn!("[Forensics] shard {shard} scan stopped: {e}");unreadable+=1;break;}
            }
        }
    }
    (out,unreadable)
}

/// POST /learning/historical/report — the Phase B forensic inventory.
///
/// Answers "which past experiences are trustworthy enough to become learning
/// examples?", NOT "how do we train on all of it?". `automatically_eligible` is
/// always 0, and that is the finding rather than a bug.
async fn learning_historical_report_handler(State(state):State<Arc<AppState>>,Json(req):Json<HistoricalReportRequest>)->impl IntoResponse{
    let max_rows=req.max_rows.unwrap_or(5000).clamp(1,100_000);
    let cap=req.shortlist.unwrap_or(50).clamp(1,500);
    let order=req.order.unwrap_or_default();
    let filter=req.filter.unwrap_or_default();
    let want_whole_table=req.whole_table.unwrap_or(true);
    let(table_rows,occurrences)=state.human_brain.get_stats().await;
    let t0=Instant::now();
    let(rows,unreadable_shards)=read_history(&state.human_brain,max_rows,order).await;
    let report=learning::forensics::scan_filtered(&rows,cap,&filter);

    // Whole-table aggregates. Deliberately computed from a server-side GROUP BY rather
    // than from the paged rows above: a bounded scan ordered by `last_updated DESC`
    // describes the newest rows only, and reading that as a description of the table is
    // the exact error this field exists to prevent.
    let(reward_summary,summary_unreadable)=if want_whole_table{
        let(buckets,bad)=state.human_brain.reward_summary().await;
        let mut s=learning::forensics::RewardSummary::default();
        for b in buckets{
            s.add_n(b.category,b.reward as f32,b.frequency,b.rows.max(0) as usize);
        }
        (Some(s),bad)
    }else{(None,0usize)};

    let gc_immune=reward_summary.as_ref().map(|s|s.positively_rewarded()).unwrap_or(0);
    let gc_immune_fraction=reward_summary.as_ref().map(|s|s.gc_immune_fraction()).unwrap_or(0.0);
    let reinforcement_events=reward_summary.as_ref().map(|s|s.reinforcement_events()).unwrap_or(0);

    Json(serde_json::json!({
        "success":true,
        "order":order,
        "filter_applied":!filter.is_empty(),
        "table_rows":table_rows,
        "table_occurrences":occurrences,
        "rows_read":rows.len(),
        "rows_sampled_only":(table_rows as usize)>rows.len(),
        "unreadable_shards":unreadable_shards,
        "quarantined_withheld":report.quarantined_withheld,
        "elapsed_ms":t0.elapsed().as_millis(),
        "reward_summary":reward_summary,
        "reward_summary_unreadable_shards":summary_unreadable,
        "gc_immune_rows":gc_immune,
        "gc_immune_fraction":gc_immune_fraction,
        "reinforcement_events":reinforcement_events,
        "report":report,
        "next_step":"Nothing here is trainable as-is. Rows reported under `quarantined` or \
                     `quarantine_unknown` are WITHDRAWN and cannot be approved into training \
                     while that state stands — quarantine is a statement about provenance, and \
                     no reviewer can establish where a row came from. For every other row, \
                     approve it with POST /learning/historical/review and a \"reviewer\" name; \
                     approved rows become ExperienceRecords and pass through the ordinary \
                     eligibility rules.",
    }))
}

/// POST /learning/historical/review — the ONLY route from history into training.
///
/// Requires a named reviewer. The server re-reads the table and matches rows by their
/// CONTENT key, so client-supplied text is never trusted as training material.
///
/// Scope note: matching requires re-scanning the table, which is why the read is
/// bounded. Beyond that bound a deployment needs a durable content-key column rather
/// than a wider scan — stated here rather than hidden.
async fn learning_historical_review_handler(State(state):State<Arc<AppState>>,Json(req):Json<HistoricalReviewRequest>)->impl IntoResponse{
    if req.reviewer.trim().is_empty(){
        return Json(serde_json::json!({"success":false,
            "error":"a \"reviewer\" name is required: an anonymous approval is not evidence"}));
    }
    if req.row_keys.is_empty(){
        return Json(serde_json::json!({"success":false,
            "error":"provide \"row_keys\" taken from the shortlist at POST /learning/historical/report"}));
    }
    let wanted:std::collections::HashSet<String>=req.row_keys.iter().cloned().collect();
    // Re-read and match by content key; the client never supplies the content itself.
    let(rows,_)=read_history(&state.human_brain,100_000,req.order.unwrap_or_default()).await;
    let session=req.session.clone().unwrap_or_else(||"historical-review".to_string());
    let now=now_secs();
    let mut approved=Vec::new();
    let mut rejected=Vec::new();
    let mut matched:std::collections::HashSet<String>=std::collections::HashSet::new();
    let mut seen=std::collections::HashSet::new();

    for row in &rows{
        let key=row.row_key();
        if !wanted.contains(&key){continue;}
        matched.insert(key.clone());
        if req.approve{
            // The classifier's own rules decide reviewability — not a second policy.
            let cls=learning::forensics::classify(row,&mut seen);
            if !cls.verdict.is_reviewable(){
                rejected.push(serde_json::json!({"row_key":key,"verdict":cls.verdict,
                    "reason":cls.reason}));
                continue;
            }
            let rec=learning::forensics::to_approved_record(row,&req.reviewer,&session,now);
            let outcome={let mut lp=state.learning.lock().await; lp.observe(rec,now)};
            approved.push(serde_json::json!({"row_key":key,
                "eligibility":outcome.eligibility,"use_as":outcome.use_as,
                "entered_replay":outcome.entered_replay,"reason":outcome.reason}));
        }else{
            rejected.push(serde_json::json!({"row_key":key,"verdict":"reviewer_rejected",
                "reason":format!("rejected by {}: {}",req.reviewer,
                    if req.reason.trim().is_empty(){"(no reason given)"}else{req.reason.as_str()})}));
        }
    }
    let not_found:Vec<String>=wanted.iter().filter(|k|!matched.contains(*k)).cloned().collect();
    Json(serde_json::json!({
        "success":true,
        "reviewer":req.reviewer,
        "approve":req.approve,
        "approved":approved,
        "approved_count":approved.len(),
        "rejected":rejected,
        "rejected_count":rejected.len(),
        "not_found":not_found,
        "note":"Approved rows became ExperienceRecords and passed through the ordinary \
                eligibility rules — they were NOT fast-tracked. Rejected and unmatched rows \
                were not converted, and remain memory.",
    }))
}

#[derive(Deserialize)] struct LearningTrainRequest {
    #[serde(default)] documents: Vec<LearnDoc>,
    #[serde(default)] steps: Option<usize>,
    #[serde(default)] seq_len: Option<usize>,
    #[serde(default)] val_frac: Option<f32>,
    #[serde(default)] test_frac: Option<f32>,
    #[serde(default)] seed: Option<u64>,
    /// Train the PRODUCTION architecture, continuing from the production model.
    ///
    /// This is what closes the loop. Without it the pipeline trains a fixed
    /// 260/64/3 model that can never be installed, so "promotion" could not reach
    /// the runtime. With it, a promoted candidate carries the production
    /// fingerprint and is genuinely installable.
    #[serde(default)] production_architecture: Option<bool>,
    /// Base learning rate for this run. Absent means "pick the default for the shape
    /// being trained", which is deliberately NOT one number for every shape.
    #[serde(default)] lr: Option<f32>,
}

/// Everything measured by one training run.
struct TrainRun {
    base_hash: String,
    cand_hash: String,
    cfg_hash: String,
    /// Which checkpoint this run continued from — or why it could not.
    base_source: String,
    /// Path the candidate weights were persisted to, if the write succeeded.
    weights_saved: Option<String>,
    /// Path the candidate's ARCHITECTURE FINGERPRINT was persisted to.
    ///
    /// A checkpoint is only reloadable when both this and `weights_saved` exist:
    /// `load_for_install` reads `<hash>.fp.json` first and refuses without it.
    fingerprint_saved: Option<String>,
    /// Mean gradient norm over the run, MEASURED from `train_on_batch`.
    ///
    /// Reported as 0.0 before, which is indistinguishable from a model whose
    /// gradients have died — the exact failure a trainee needs to see.
    mean_grad_norm: f32,
    /// The architecture the candidate was trained on.
    fingerprint: crate::learning::lifecycle::ArchitectureFingerprint,
    before_val: f32,
    before_test: f32,
    after_val: f32,
    after_test: f32,
    last_loss: f32,
    wall: f32,
    n_train: usize,
    n_val: usize,
    n_test: usize,
    s_train: usize,
    s_val: usize,
    s_test: usize,
}

/// POST /learning/train — train a candidate, evaluate on held-out data, and
/// promote ONLY if the evidence supports it.
///
/// Honest scope: the base is a FRESH initialisation — this path has no loader that
/// continues from the previous production checkpoint. What is compared is therefore
/// "untrained base vs trained candidate" on three leak-proof splits. Capability
/// metrics are NOT invented: `regression_suite_passed` is derived from whether the
/// candidate still produces finite held-out loss; the rest are carried over.
async fn learning_train_handler(State(state):State<Arc<AppState>>,Json(req):Json<LearningTrainRequest>)->impl IntoResponse{
    use crate::train::corpus::Split;

    let mut raw:Vec<(String,String)>=Vec::new();
    if !req.documents.is_empty(){
        for d in &req.documents{ raw.push((d.text.clone(),"request".to_string())); }
    }else{
        // ── ANTI-COLLAPSE GATE (Phase C0) ────────────────────────────────────
        // This used to call `in_split(Split::Train)` directly, so the production training
        // path never consulted `MIN_EXTERNAL_FRACTION` — the guard was enforced only inside
        // `sample_train`, which nothing called. `training_dataset()` applies the same rule
        // here, and the refusal is REPORTED rather than swallowed: a guard that fires
        // silently is indistinguishable from a bug.
        let lp=state.learning.lock().await;
        match lp.replay.training_dataset(){
            Ok(dataset)=>{
                for s in dataset{
                    raw.push((format!("{}\n{}",s.example.input,s.example.target),"replay".to_string()));
                }
            }
            Err(rejection)=>{
                let report=lp.replay.admission();
                drop(lp);
                let code=rejection.code();
                let error=rejection.reason();
                return Json(serde_json::json!({"success":false,
                    "stage":"dataset_admission",
                    "code":code,
                    "error":error,
                    "rejection":rejection,
                    "admission":report,
                    "note":"This refusal is the anti-collapse guard WORKING, not a malfunction. \
                            Training on a corpus dominated by ATLAS's own generated output would \
                            reinforce the model's own mistakes. Provide an explicit `documents` \
                            array to train on external material instead, or collect more \
                            eligible experience that originated outside ATLAS."}));
            }
        }
    }
    if raw.len()<12{
        return Json(serde_json::json!({"success":false,
            "error":format!("need >= 12 documents to form three splits, have {}",raw.len()),
            "hint":"provide {\"documents\":[{\"text\":\"...\"}]} or collect eligible experiences first"}));
    }

    let val_frac=req.val_frac.unwrap_or(0.2).clamp(0.0,0.4);
    let test_frac=req.test_frac.unwrap_or(0.2).clamp(0.0,0.4);
    let steps=req.steps.unwrap_or(400).clamp(1,20_000);
    let seed=req.seed.unwrap_or(7);
    let seq_len=req.seq_len.unwrap_or(32).clamp(2,256);
    // ── Phase A (moved up): which architecture does this run target? ─────────
    let prod_arch=req.production_architecture.unwrap_or(false);
    // ── Learning rate, sized to the SHAPE being trained ──────────────────────
    // 0.03 is correct for the 260/64/3 pipeline model, and was hard-coded for every
    // shape including the ~50M-parameter production model — around 30x too hot, so a
    // run could finish with a HIGHER loss than it started and still be recorded as
    // an improvement. Default by shape; the caller can always override.
    let lr=req.lr.unwrap_or(if prod_arch {1e-3} else {0.03}).clamp(1e-6,1.0);

    // ── Provenance fix (D10) ─────────────────────────────────────────────────
    // Hash the corpus THIS run will train on, before the closure consumes it.
    // Previously the job recorded `lp.dataset_hash()`, which hashes the REPLAY
    // train split — so a run driven by an explicit `documents` array published a
    // `dataset_hash` for data it never actually saw.
    let corpus_source:&str=if req.documents.is_empty(){"replay"}else{"documents"};
    let dataset_hash=crate::learning::pipeline::hash_corpus(&raw);
    // ── Base restore (D9) ────────────────────────────────────────────────────
    // Which checkpoint this run should continue from. Read BEFORE the blocking
    // section so the async lock is never held across CPU-bound work.
    let production_hash=state.learning.lock().await
        .registry.production.as_ref().map(|c|c.content_hash.clone());

    let cfg=if prod_arch{
        state.production.fingerprint().to_config()
    }else{
        crate::neural_network::TransformerConfig{vocab_size:260,embed_dim:64,hidden_dim:192,seq_len,num_layers:3,num_heads:4,head_dim:16}
    };
    // In production mode the base is a snapshot of the model ACTUALLY SERVING —
    // strictly better than continuing from a file, because it is identical to what
    // the runtime is using right now.
    let base_weights=if prod_arch{
        match state.production.snapshot().await{
            Ok(w)=>Some(w),
            Err(e)=>return Json(serde_json::json!({"success":false,
                "error":format!("could not snapshot the production model: {e}")})),
        }
    }else{None};

    let run=tokio::task::block_in_place(||{
        use crate::neural_network::TransformerWeights;
        use crate::train::corpus::{Corpus,mean_loss};
        let corpus=Corpus::build(raw,val_frac,test_frac,0.0,0);
        // ── D9: continue from the production checkpoint when it is loadable ───
        // This previously ALWAYS started from `TransformerWeights::new(cfg)`, so a
        // promoted checkpoint was never actually used and its learning was silently
        // discarded on the next run. `base_source` records which path was taken,
        // including the two legitimate ways a restore can decline to happen.
        let mut base_source=String::from("fresh_init (no production checkpoint)");
        let mut w=match base_weights{
            // PRODUCTION MODE: continue from the model that is actually serving.
            Some(snap)=>{
                base_source=format!("live_production_snapshot ({} params)",
                    crate::learning::lifecycle::ArchitectureFingerprint::of(&snap).parameter_count);
                snap
            }
            // PIPELINE MODE: continue from the previous pipeline checkpoint if loadable.
            None=>match &production_hash{
            Some(h)=>{
                let attempt=crate::learning::checkpoint::load_weights(h).and_then(|bytes|{
                    bincode::deserialize::<TransformerWeights>(&bytes)
                        .map_err(|e| format!("checkpoint {h} did not deserialize: {e}"))
                });
                match attempt{
                    Ok(loaded)=>{
                        let c=&loaded.config;
                        let same=c.vocab_size==cfg.vocab_size&&c.embed_dim==cfg.embed_dim
                            &&c.hidden_dim==cfg.hidden_dim&&c.seq_len==cfg.seq_len
                            &&c.num_layers==cfg.num_layers&&c.num_heads==cfg.num_heads
                            &&c.head_dim==cfg.head_dim;
                        if same{
                            base_source=format!("production_checkpoint:{h}");
                            loaded
                        }else{
                            // Installing mismatched weights would be silent
                            // corruption, so refuse and state both shapes.
                            base_source=format!("fresh_init (checkpoint {h} CONFIG MISMATCH: stored vocab={} embed={} hidden={} seq={} layers={} heads={} head_dim={})",
                                c.vocab_size,c.embed_dim,c.hidden_dim,c.seq_len,c.num_layers,c.num_heads,c.head_dim);
                            TransformerWeights::new(cfg.clone())
                        }
                    }
                    Err(e)=>{
                        base_source=format!("fresh_init (production checkpoint {h} NOT loadable: {e})");
                        TransformerWeights::new(cfg.clone())
                    }
                }
            }
            None=>TransformerWeights::new(cfg.clone()),
            },
        };
        let tok=w.tokenizer.clone();
        let train=corpus.pack(Split::Train,|t|tok.encode(t),seq_len,seq_len);
        let val=corpus.pack(Split::Validation,|t|tok.encode(t),seq_len,seq_len);
        let test=corpus.pack(Split::Test,|t|tok.encode(t),seq_len,seq_len);
        if train.is_empty()||val.is_empty()||test.is_empty(){
            return Err("a split is empty; splits are content-hashed, so small corpora can leave one empty".to_string());
        }
        let base_hash=crate::learning::checkpoint::content_hash(&bincode::serialize(&w).unwrap_or_default());
        let before_val=mean_loss(&w,&val);
        let before_test=mean_loss(&w,&test);
        let mut opt=crate::train::AdamW::new(lr).with_weight_decay(0.01);
        let batches=Corpus::batches(&train,4,seed);
        let t0=std::time::Instant::now();
        let mut last=0.0f32;
        let mut grad_sum=0.0f32;
        let mut grad_n=0usize;
        if !batches.is_empty(){
            for step in 0..steps{
                let b=&batches[step%batches.len()];
                let r=crate::train::train_on_batch(&mut w,&mut opt,b,lr,1.0);
                last=r.loss;
                if r.grad_norm.is_finite(){
                    grad_sum+=r.grad_norm;
                    grad_n+=1;
                }
            }
        }
        let mean_grad_norm=if grad_n>0{grad_sum/grad_n as f32}else{0.0};
        let wall=t0.elapsed().as_secs_f32();
        let after_val=mean_loss(&w,&val);
        let after_test=mean_loss(&w,&test);
        // Serialize ONCE: the same bytes yield the hash AND the persisted file, so
        // the file on disk can never disagree with the recorded content_hash.
        let weights_bytes=bincode::serialize(&w).unwrap_or_default();
        let cand_hash=crate::learning::checkpoint::content_hash(&weights_bytes);
        // D9: persist the candidate, so that if it is promoted the NEXT run and the
        // next boot can actually load it. Without this, "promotion" was bookkeeping.
        let weights_saved=crate::learning::checkpoint::save_weights(&cand_hash,&weights_bytes).ok();
        let st=corpus.stats();
        let fingerprint=crate::learning::lifecycle::ArchitectureFingerprint::of(&w);
        // Persist the fingerprint NEXT TO the weights — the half that makes a
        // promotion survive a restart. `save_weights` writes only `<hash>.bin`, while
        // restart recovery and the install gate both start by reading `<hash>.fp.json`
        // (`ModelArtifact::load_fingerprint`). Without that file the next boot refuses
        // the checkpoint with "fingerprint not readable" and serves the boot model,
        // even though training, promotion and installation all succeeded. A failed
        // write is REPORTED, never dropped with `.ok()`.
        let fingerprint_saved=if weights_saved.is_some(){
            let path=crate::learning::lifecycle::ModelArtifact::fingerprint_path(&cand_hash);
            let written=serde_json::to_string_pretty(&fingerprint)
                .ok()
                .and_then(|json|std::fs::write(&path,json).ok())
                .map(|_|path.clone());
            if written.is_none(){
                tracing::warn!(
                    "[Checkpoint] weights saved but the fingerprint is NOT writable at \
                     {path} — restart recovery will refuse this checkpoint"
                );
            }
            written
        }else{None};
        Ok(TrainRun{base_hash,cand_hash,base_source,weights_saved,fingerprint_saved,fingerprint,
            mean_grad_norm,
            cfg_hash:crate::learning::checkpoint::hash_str(&format!("{},{},{},{},{},{},{}",
                cfg.vocab_size,cfg.embed_dim,cfg.hidden_dim,cfg.seq_len,cfg.num_layers,cfg.num_heads,cfg.head_dim)),
            before_val,before_test,after_val,after_test,last_loss:last,wall,
            n_train:train.len(),n_val:val.len(),n_test:test.len(),
            s_train:st.train,s_val:st.validation,s_test:st.test})
    });

    let run=match run{Ok(r)=>r,Err(e)=>return Json(serde_json::json!({"success":false,"error":e}))};

    // A real sanity gate, derived from measurement — not an invented pass.
    let suite_passed=run.after_val.is_finite()&&run.after_test.is_finite();
    let before=crate::learning::checkpoint::EvaluationSummary{
        validation_loss:run.before_val,test_loss:run.before_test,
        perplexity:crate::train::corpus::perplexity(run.before_val),
        code_compile_success:0.0,unit_test_success:0.0,instruction_following:0.0,
        regression_suite_passed:true};
    let after=crate::learning::checkpoint::EvaluationSummary{
        validation_loss:run.after_val,test_loss:run.after_test,
        perplexity:crate::train::corpus::perplexity(run.after_val),
        code_compile_success:0.0,unit_test_success:0.0,instruction_following:0.0,
        regression_suite_passed:suite_passed};

    let mut lp=state.learning.lock().await;
    // `dataset_hash` (the corpus actually trained on) was computed above.
    // `replay_hash` is reported alongside it so the two are never conflated again.
    let replay_hash=lp.dataset_hash();
    let tok_hash=crate::learning::checkpoint::hash_str("byte-level-bpe-v1");
    let job_id=crate::learning::checkpoint::hash_str(&format!("{}|{}|{}|{}",dataset_hash,run.cand_hash,seed,steps));
    let t_now=now_secs();
    let job=crate::learning::checkpoint::TrainingJob::new(
        job_id.clone(),lp.dataset_version.clone(),dataset_hash.clone(),tok_hash.clone(),
        run.base_hash.clone(),
        crate::learning::checkpoint::HyperParams{lr,steps,batch_size:4,seq_len},seed,t_now)
        .finish(        crate::learning::checkpoint::JobMetrics{
            // Both endpoints are HELD-OUT validation loss, before and after. The old
            // pairing mixed a final training-batch loss with a held-out test loss, so
            // the two numbers were not comparable and "improved" could be an artifact
            // of the swap rather than of learning.
            loss_start:run.before_val,loss_end:run.after_val,steps,
            tokens:steps*4*seq_len,
            tokens_per_sec:if run.wall>0.0{(steps*4*seq_len) as f32/run.wall}else{0.0},
            mean_grad_norm:run.mean_grad_norm,wall_seconds:run.wall},t_now);
    let job_json=serde_json::to_value(&job).unwrap_or(serde_json::Value::Null);
    lp.add_job(job);

    let ck_id=format!("ck_{}",&run.cand_hash[..8.min(run.cand_hash.len())]);
    let candidate=crate::learning::checkpoint::CheckpointMeta{
        checkpoint_id:ck_id.clone(),
        content_hash:run.cand_hash.clone(),
        dataset_hash:dataset_hash.clone(),tokenizer_hash:tok_hash,
        base_checkpoint_hash:run.base_hash.clone(),
        config_hash:run.cfg_hash.clone(),
        created_at:t_now,job_id:job_id.clone(),
        // The architecture this candidate was trained on. In production mode this IS
        // the production fingerprint, so the gate passes and the candidate is
        // installable; in pipeline mode it records the small model's shape, which the
        // gate compares and refuses.
        fingerprint:Some(run.fingerprint.clone())};
    let accepted=lp.set_candidate(candidate);
    let report=lp.evaluate_and_maybe_promote(&before,&after);
    let promoted=report.as_ref()
        .map(|r|r.decision==crate::learning::checkpoint::PromotionDecision::Promote)
        .unwrap_or(false);
    let prod=lp.registry.production.as_ref().map(|c|c.checkpoint_id.clone());
    let prov=lp.registry.production.as_ref().map(|c|c.provenance());
    let prod_weights_loadable=lp.registry.production.as_ref()
        .map(|c|crate::learning::checkpoint::weights_loadable(&c.content_hash));
    // Release the pipeline lock BEFORE awaiting an install, so the two locks are
    // never held simultaneously.
    drop(lp);
    // ── Phase A: a promotion that never reaches the RUNTIME is not a promotion ──
    // The candidate is re-loaded from the artifact it was just written to, so a
    // successful install also proves the checkpoint on disk is loadable.
    let installed=if promoted{
        Some(match learning::lifecycle::ProductionModel::load_for_install(
            &run.cand_hash,state.production.fingerprint()){
            Ok(w)=>state.production.install(w).await,
            Err(v)=>learning::lifecycle::InstallOutcome::Refused(v),
        })
    }else{None};

    Json(serde_json::json!({
        "success":true,
        "job_id":job_id,
        "job":job_json,
        "documents":{"train":run.s_train,"validation":run.s_val,"test":run.s_test},
        "packed_examples":{"train":run.n_train,"validation":run.n_val,"test":run.n_test},
        "base_checkpoint_hash":run.base_hash,
        "candidate_checkpoint_hash":run.cand_hash,
        "before":before,
        "after":after,
        "candidate_accepted":accepted.is_ok(),
        "report":report,
        "production_checkpoint":prod,
        "production_provenance":prov,
        "dataset_source":corpus_source,
        "dataset_hash":dataset_hash,
        "replay_train_hash":replay_hash,
        "base_source":run.base_source.clone(),
        "candidate_weights_path":run.weights_saved.clone(),
        "candidate_fingerprint_path":run.fingerprint_saved.clone(),
        // A checkpoint only survives a restart when BOTH files are on disk.
        "restart_survivable":run.weights_saved.is_some()&&run.fingerprint_saved.is_some(),
        "mean_grad_norm":run.mean_grad_norm,
        "learning_rate":lr,
        "production_weights_loadable":prod_weights_loadable,
        "production_architecture":prod_arch,
        "promoted":promoted,
        // Whether the promoted model reached the RUNTIME. `null` = not promoted, so
        // nothing was installed — by design, not by failure.
        "installed":installed,
        "wall_seconds":run.wall,
        "note":"Set \"production_architecture\":true to train the PRODUCTION shape from the live \
                model: only such a candidate can pass the architecture gate and be installed into \
                the runtime. Without it the run targets the pipeline's own small model, which is \
                evaluable but NOT installable — promotion would be bookkeeping. `base_source` names \
                the base actually used; `installed` reports whether a promoted model reached the \
                runtime. Capability metrics carry over at 0.0 and are NOT invented.",
    }))
}

async fn tools_list_handler(State(state):State<Arc<AppState>>)->impl IntoResponse{
    let tools=state.tools.describe();
    Json(serde_json::json!({
        "success":true,
        "count":tools.len(),
        "tools":tools,
        "allow_net":state.tool_ctx.allow_net,
        "root":state.tool_ctx.root.display().to_string(),
    }))
}

/// POST /tools/call — execute one tool by name with JSON args.
async fn tools_call_handler(State(state):State<Arc<AppState>>,Json(payload):Json<ToolCallRequest>)->impl IntoResponse{
    let ctx=state.tool_ctx.clone();
    let started=Instant::now();
    let result=state.tools.execute(&payload.tool,payload.args,&ctx).await;
    let ms=started.elapsed().as_millis();
    match result{
        Ok(out)=>Json(serde_json::json!({"success":true,"tool":payload.tool,"elapsed_ms":ms,"output":out})).into_response(),
        Err(e)=>Json(serde_json::json!({"success":false,"tool":payload.tool,"elapsed_ms":ms,"error":e.message,"recoverable":e.recoverable})).into_response(),
    }
}

// ── Phase B.8: quarantine ────────────────────────────────────────────────────
//
// METADATA-ONLY. These handlers never delete a row and never touch row content. The
// dry-run is the only one intended to be used now; apply and unquarantine additionally
// require an explicit opt-in flag and are refused without it.

/// Set to `1` to permit a quarantine APPLY. Unset means the operation is impossible.
const ALLOW_QUARANTINE_APPLY_ENV: &str = "ATLAS_ALLOW_QUARANTINE_APPLY";

fn allow_quarantine_apply() -> bool {
    std::env::var(ALLOW_QUARANTINE_APPLY_ENV)
        .map(|v| v.trim() == "1")
        .unwrap_or(false)
}

#[derive(Deserialize)]
struct QuarantineRequest {
    /// The batch identifier. Required: an unnamed batch cannot be audited or undone.
    batch: String,
    #[serde(default)]
    reason: Option<String>,
    /// Omit for the incident predicate (`manual_teach` AND `rl_reward_score = 1.2`).
    #[serde(default)]
    predicate: Option<memory::quarantine::QuarantinePredicate>,
    /// For `/unquarantine`: the operator's stated reason. Required there.
    #[serde(default)]
    operator_reason: Option<String>,
}

fn quarantine_parts(
    req: &QuarantineRequest,
) -> (memory::quarantine::QuarantinePredicate, String) {
    let predicate = req
        .predicate
        .clone()
        .unwrap_or_else(memory::quarantine::QuarantinePredicate::ingestion_anomaly_v1);
    let reason = req
        .reason
        .clone()
        .unwrap_or_else(|| memory::quarantine::REASON_PENDING_PROVENANCE.to_string());
    (predicate, reason)
}

/// POST /memory/quarantine/dry-run — report the population. WRITES NOTHING.
async fn quarantine_dry_run_handler(State(state):State<Arc<AppState>>,Json(req):Json<QuarantineRequest>)->Response{
    if req.batch.trim().is_empty(){
        return (StatusCode::BAD_REQUEST,Json(serde_json::json!({"success":false,
            "error":"batch_required",
            "message":"a batch identifier is required: it is how a quarantine is audited and undone"}))).into_response();
    }
    let(predicate,reason)=quarantine_parts(&req);
    let run=state.human_brain.quarantine_dry_run(&predicate,&req.batch,&reason).await;
    let audit=memory::quarantine::QuarantineAudit::from_dry_run(&run,"operator",now_secs());
    Json(serde_json::json!({
        "success":true,
        "dry_run":true,
        "applied":false,
        "wrote_anything":false,
        "note":"NOTHING WAS MODIFIED. No row was deleted, no row content was changed, no \
                embedding, reward or frequency value was touched. This reports the \
                population an apply WOULD select.",
        "plan":run,
        "audit":audit,
        "next_step":"Review the plan. An APPLY requires ATLAS_ALLOW_QUARANTINE_APPLY=1 to be \
                     set deliberately, and applies quarantine metadata only.",
    })).into_response()
}

/// POST /memory/quarantine/apply — metadata-only, idempotent, and OFF by default.
async fn quarantine_apply_handler(State(state):State<Arc<AppState>>,Json(req):Json<QuarantineRequest>)->Response{
    if !allow_quarantine_apply(){
        return (StatusCode::FORBIDDEN,Json(serde_json::json!({
            "success":false,
            "error":"apply_not_authorized",
            "message":format!("Quarantine APPLY is disabled. Set {ALLOW_QUARANTINE_APPLY_ENV}=1 to \
                               enable it, and only after the dry-run has been reviewed."),
            "wrote_anything":false,
            "rows_deleted":0,
            "dry_run_available":"POST /memory/quarantine/dry-run",
        }))).into_response();
    }
    if req.batch.trim().is_empty(){
        return (StatusCode::BAD_REQUEST,Json(serde_json::json!({"success":false,
            "error":"batch_required"}))).into_response();
    }
    let(predicate,reason)=quarantine_parts(&req);
    // Re-derive the plan and refuse unless it is complete. An unreadable shard or an empty
    // predicate means an apply would act on a partial picture.
    let run=state.human_brain.quarantine_dry_run(&predicate,&req.batch,&reason).await;
    if !run.is_safe_to_apply(){
        return (StatusCode::CONFLICT,Json(serde_json::json!({
            "success":false,
            "error":"plan_not_safe_to_apply",
            "message":"the plan is incomplete: an unreadable shard, an empty predicate, or no \
                       candidates. Refusing rather than acting on a partial picture.",
            "plan":run,
            "wrote_anything":false,
        }))).into_response();
    }
    let audit=state.human_brain
        .quarantine_apply(&predicate,&req.batch,&reason,"operator")
        .await;
    Json(serde_json::json!({
        "success":true,
        "dry_run":false,
        "applied":true,
        "metadata_only":audit.was_metadata_only(),
        "audit":audit,
    })).into_response()
}

/// POST /memory/quarantine/unquarantine — reversible, and OFF by default.
async fn quarantine_unquarantine_handler(State(state):State<Arc<AppState>>,Json(req):Json<QuarantineRequest>)->Response{
    // Disabled unless explicitly enabled. Nothing about the incident state should be able
    // to turn this on as a side effect.
    if !memory::quarantine::unquarantine_enabled(){
        return (StatusCode::FORBIDDEN,Json(serde_json::json!({
            "success":false,
            "error":"unquarantine_disabled",
            "message":format!("Unquarantine is disabled. Set {}=1 deliberately to enable it.",
                              memory::quarantine::ALLOW_UNQUARANTINE_ENV),
            "wrote_anything":false,
            "rows_deleted":0,
        }))).into_response();
    }
    if req.batch.trim().is_empty(){
        return (StatusCode::BAD_REQUEST,Json(serde_json::json!({"success":false,
            "error":"batch_required"}))).into_response();
    }
    if req.operator_reason.clone().unwrap_or_default().trim().is_empty(){
        return (StatusCode::BAD_REQUEST,Json(serde_json::json!({"success":false,
            "error":"reason_required",
            "message":"unquarantine requires an explicit operator reason"}))).into_response();
    }
    let audit=state.human_brain.quarantine_undo(&req.batch,"operator").await;
    Json(serde_json::json!({
        "success":true,
        "dry_run":false,
        "unquarantined":true,
        "operator_reason":req.operator_reason,
        "metadata_only":audit.was_metadata_only(),
        "audit":audit,
    })).into_response()
}

/// GET /memory/quarantine/inspect — see quarantined rows without making them eligible.
async fn quarantine_inspect_handler(State(state):State<Arc<AppState>>,Query(q):Query<std::collections::HashMap<String,String>>)->Response{
    let shard=q.get("shard").and_then(|s|s.parse::<usize>().ok()).unwrap_or(0);
    let limit=q.get("limit").and_then(|s|s.parse::<i64>().ok()).unwrap_or(20);
    match state.human_brain.quarantine_inspect(shard,limit).await{
        Ok(rows)=>{
            let items:Vec<serde_json::Value>=rows.iter().map(|(c,p,r,at,b)|serde_json::json!({
                "category":c,"phrase_preview":p,"quarantine_reason":r,"quarantined_at":at,"batch":b,
                // Stated per row, so a consumer cannot mistake this for usable memory.
                "eligible":false,
            })).collect();
            Json(serde_json::json!({
                "success":true,"shard":shard,"returned":items.len(),"rows":items,
                "note":"These rows are quarantined: NOT eligible for retrieval, training, \
                        review or promotion. They remain physically present.",
            })).into_response()
        }
        Err(e)=>(StatusCode::BAD_REQUEST,Json(serde_json::json!({"success":false,"error":e}))).into_response()
    }
}

// ── Phase B.6: the ingestion boundary ────────────────────────────────────────
//
// The real guarantee is the substrate gate in `human_brain`: every memory write in the
// process funnels through `record_insight`/`record_insight_ok`/`record_conv_pair`/
// `apply_rlhf_feedback`, and all four refuse while the gate is frozen. Nothing reaches
// the database by any route — including a route added after this comment was written.
//
// This layer exists for a different reason: so a caller gets an explicit 503 with a
// reason, instead of a 200 that silently wrote nothing. The two are deliberately
// redundant — the predicate below is the HTTP contract, the gate is the enforcement.

// ── Knowledge index (SPEC-v14) ───────────────────────────────────────────────

#[derive(Deserialize)]
struct KnowledgeIngestRequest {
    path: String,
}

#[derive(Deserialize)]
struct KnowledgeSearchRequest {
    query: String,
    k: Option<usize>,
}

/// POST /knowledge/ingest {"path": "<dir>"} — index .txt/.md/.jsonl under a
/// directory and persist the snapshot. Operator-driven; reads only the given path.
async fn knowledge_ingest_handler(State(state):State<Arc<AppState>>,Json(payload):Json<KnowledgeIngestRequest>)->impl IntoResponse{
    let path=payload.path.trim().to_string();
    if path.is_empty(){
        return Json(serde_json::json!({"success":false,"error":"path must not be empty"})).into_response();
    }
    let started=Instant::now();
    let mut idx=state.knowledge.write().await;
    match idx.ingest_dir(&path){
        Ok((files,added))=>{
            let (passages,terms)=idx.stats();
            let snapshot_saved=idx.save(KNOWLEDGE_SNAPSHOT).is_ok();
            info!("[Knowledge] ingested {path}: {files} file(s), +{added} passage(s) in {:?}",started.elapsed());
            Json(serde_json::json!({
                "success":true,"path":path,"files":files,"passages_added":added,
                "passages_total":passages,"terms":terms,
                "snapshot":KNOWLEDGE_SNAPSHOT,"snapshot_saved":snapshot_saved,
                "elapsed_ms":started.elapsed().as_millis() as u64
            })).into_response()
        }
        Err(e)=>Json(serde_json::json!({"success":false,"path":path,"error":e})).into_response(),
    }
}

/// POST /knowledge/search {"query","k"} — BM25 over the ingested corpus.
async fn knowledge_search_handler(State(state):State<Arc<AppState>>,Json(payload):Json<KnowledgeSearchRequest>)->impl IntoResponse{
    let query=payload.query.trim().to_string();
    if query.is_empty(){
        return Json(serde_json::json!({"success":false,"error":"query must not be empty"})).into_response();
    }
    let k=payload.k.unwrap_or(5).clamp(1,50);
    let idx=state.knowledge.read().await;
    let hits=idx.search(&query,k);
    Json(serde_json::json!({"success":true,"query":query,"count":hits.len(),"hits":hits})).into_response()
}

/// GET /knowledge/stats — index size and snapshot location.
async fn knowledge_stats_handler(State(state):State<Arc<AppState>>)->impl IntoResponse{
    let idx=state.knowledge.read().await;
    let (passages,terms)=idx.stats();
    Json(serde_json::json!({
        "passages":passages,"terms":terms,
        "cap":idx.capacity(),
        "snapshot":KNOWLEDGE_SNAPSHOT
    })).into_response()
}

/// Why a route sits behind the ingestion boundary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BoundaryKind {
    /// The route can add or modify a row in `human_learning_vectors`.
    MemoryWrite,
    /// The route can start a training run or install/roll back a checkpoint.
    ///
    /// Frozen alongside ingestion because a training run READS the memory corpus, and
    /// the corpus is the thing under investigation. Training on it now would bake the
    /// contamination into weights.
    LearningOrPromotion,
    /// Operator-only instrumentation that must remain usable WHILE ingestion is frozen.
    ///
    /// Requires authentication but is NOT frozen. The incident's own diagnostic tooling —
    /// the quarantine dry-run in particular — would otherwise be blocked by the very
    /// boundary it exists to inform. A boundary that disables its own instruments is not
    /// containment, it is a blackout.
    OperatorReadOnly,
    /// Authenticated INFERENCE that writes no row to `human_learning_vectors`.
    ///
    /// WHY THIS CLASS EXISTS
    /// ---------------------
    /// `/brain/chat` was classified `MemoryWrite`, on the reasoning that it records the
    /// turn as an `ExperienceRecord` and that `brain::store_kind` → `record_insight` is
    /// reachable from the cognitive loop. Both halves of that reasoning were checked, and
    /// both are wrong:
    ///
    ///   * The `ExperienceRecord` goes into the in-process `LearningPipeline` buffer
    ///     (`lp.observe`), not into the database. Training from that buffer is a separate
    ///     route (`/learning/train`), which is classified `LearningOrPromotion` and stays
    ///     frozen.
    ///   * `store_kind` is defined at `brain/brain.rs:186` and is called from exactly one
    ///     place: `BrainMemoryStore::store` (`brain.rs:153`), the WRITE method of the
    ///     `MemoryStore` trait. Its only caller in the whole tree is the `memory_write`
    ///     tool (`tools/builtins/memory.rs:71`), reached through `/tools/call` — which is
    ///     classified `MemoryWrite` and remains frozen.
    ///
    /// The handler's real write surface, enumerated rather than assumed:
    ///   `observe`       → working memory, `remember_event` (in-process `EpisodicMemory`),
    ///                     brain state, `ingest_world` (in-process `WorldModel`)
    ///   `attend`        → in-process attention state
    ///   `think_routed`  → database READS only; its one write verb is `remember_event`
    ///                     (`brain.rs:782`, in-process); it never invokes tools
    ///   `lp.observe`    → in-process learning buffer
    ///
    /// So freezing chat bought no containment — the write it was frozen for does not
    /// exist — while costing ATLAS its voice: the robot could not be spoken to at all
    /// while the incident was being investigated. A boundary that silences the subject of
    /// the investigation is a blackout, not containment. That is the same argument that
    /// produced `OperatorReadOnly`, applied to the one route where its absence is
    /// self-defeating.
    ///
    /// Requires authentication (the caller must hold the operator token) and is NOT
    /// frozen. This class must never be applied to a route that reaches `record_insight`,
    /// `record_insight_ok`, `record_conv_pair` or `apply_rlhf_feedback` — directly or
    /// transitively. If in doubt, the route is `MemoryWrite`.
    Inference,
    /// SPEC-v14: writes to the engine's own knowledge index (BM25 snapshot).
    ///
    /// NOT a `human_learning_vectors` writer and not part of the corpus the
    /// freeze protects, so it stays usable while ingestion is frozen — but it
    /// reads operator-specified local paths, so it is authenticated like every
    /// other boundary class.
    KnowledgeWrite,
}

impl BoundaryKind {
    fn as_str(self) -> &'static str {
        match self {
            BoundaryKind::MemoryWrite => "memory_write",
            BoundaryKind::LearningOrPromotion => "learning_or_promotion",
            BoundaryKind::OperatorReadOnly => "operator_read_only",
            BoundaryKind::Inference => "inference",
            BoundaryKind::KnowledgeWrite => "knowledge_write",
        }
    }

    /// Whether the ingestion freeze applies to this class.
    ///
    /// Exhaustive on purpose: adding a variant must force a decision here rather than
    /// silently defaulting to "not frozen", which is the direction that leaks.
    fn is_frozen_by_ingestion(self) -> bool {
        match self {
            BoundaryKind::MemoryWrite | BoundaryKind::LearningOrPromotion => true,
            // These are authenticated but deliberately remain usable during the
            // freeze — to measure the incident, to keep chat addressable, or
            // (KnowledgeWrite) because the index is a separate store that the
            // investigation does not read and training does not consume.
            BoundaryKind::OperatorReadOnly
            | BoundaryKind::Inference
            | BoundaryKind::KnowledgeWrite => false,
        }
    }
}

/// Classify a request path against the ingestion boundary.
///
/// PURE and exhaustive, so the inventory of frozen routes is a testable artifact rather
/// than an implication of where a middleware happens to sit.
///
/// READ paths are deliberately absent and must stay absent — in particular
/// `/learning/historical/report` and the `/memory/*` GET routes, which are how the
/// incident keeps being *measured* while ingestion is frozen. A boundary that blocks its
/// own instruments is not a boundary, it is a blackout.
fn boundary_kind(path: &str) -> Option<BoundaryKind> {
    Some(match path {
        // ── Direct memory writers (verified call sites) ──────────────────────
        // `record_insight`:
        "/human-brain/teach" => BoundaryKind::MemoryWrite,
        // `apply_rlhf_feedback` + `record_insight`:
        "/human-brain/rlhf" => BoundaryKind::MemoryWrite,
        // `record_conv_pair`:
        "/human-brain/conv-pair" => BoundaryKind::MemoryWrite,
        // `PgVectorStore::store` → `record_insight`:
        "/memory/remember" => BoundaryKind::MemoryWrite,
        // Shard migration writes rows between shards:
        "/memory/migrate" => BoundaryKind::MemoryWrite,

        // ── Transitive writers ───────────────────────────────────────────────
        // `brain::store_kind` → `record_insight`. This is how identity, world state
        // and observations persist, which is why `/identity/revise` is on the list.
        "/identity/revise" => BoundaryKind::MemoryWrite,
        "/brain/process" => BoundaryKind::MemoryWrite,
        "/brain/observe" => BoundaryKind::MemoryWrite,
        "/brain/goal" => BoundaryKind::MemoryWrite,
        "/brain/replan" => BoundaryKind::MemoryWrite,
        "/world/observe" => BoundaryKind::MemoryWrite,
        "/world/infer" => BoundaryKind::MemoryWrite,
        "/world/forget" => BoundaryKind::MemoryWrite,
        "/perception/vision" => BoundaryKind::MemoryWrite,
        "/perception/audio" => BoundaryKind::MemoryWrite,
        "/perception/sensors" => BoundaryKind::MemoryWrite,
        // `/tools/call` reaches `rss_ingest` and the file writers:
        "/tools/call" => BoundaryKind::MemoryWrite,
        "/skills/register" => BoundaryKind::MemoryWrite,
        "/skills/attempt" => BoundaryKind::MemoryWrite,
        "/agency/tick" => BoundaryKind::MemoryWrite,
        "/learn" => BoundaryKind::MemoryWrite,
        "/perceive" => BoundaryKind::MemoryWrite,

        // ── Learning and promotion ───────────────────────────────────────────
        "/brain/train" => BoundaryKind::LearningOrPromotion,
        "/learning/train" => BoundaryKind::LearningOrPromotion,
        "/learning/rollback" => BoundaryKind::LearningOrPromotion,
        "/model/install" => BoundaryKind::LearningOrPromotion,
        "/model/rollback" => BoundaryKind::LearningOrPromotion,
        "/tokenizer/train" => BoundaryKind::LearningOrPromotion,
        // The bridge from historical rows into training material. Approving rows from a
        // corpus whose composition is still being established is exactly the step that
        // must wait.
        "/learning/historical/review" => BoundaryKind::LearningOrPromotion,
        // Feeds caller-supplied material into the learning pipeline.
        "/learning/experience" => BoundaryKind::LearningOrPromotion,

        // ── Authenticated inference: reasons, reads, writes no memory row ────
        // See `BoundaryKind::Inference` for the full evidence trail. `/brain/chat` sat
        // here as `MemoryWrite` on the theory that the cognitive loop reaches
        // `brain::store_kind`; the only caller of that function in the entire tree is the
        // `memory_write` TOOL, behind `/tools/call`, which is still frozen below.
        //
        // Freezing chat therefore enforced nothing, while making ATLAS unaddressable —
        // the one route through which the machine can be asked anything was closed by an
        // incident response about writes. Note that `/brain/observe` stays `MemoryWrite`:
        // it is a separate handler that has not been audited the same way, and an
        // unaudited route defaults to closed, not open.
        "/brain/chat" => BoundaryKind::Inference,
        // The legacy alias runs the SAME handler, so it is the same class. It was
        // previously unclassified — meaning this identical capability was reachable over
        // HTTP with NO authentication at all through this name.
        "/human-brain/chat" => BoundaryKind::Inference,

        // ── Operator instrumentation: authenticated, but NOT frozen ──────────
        // The quarantine tooling has to be usable WHILE ingestion is frozen, because the
        // freeze is what made it necessary. It still requires the operator token, and the
        // apply/unquarantine operations additionally require an explicit opt-in flag.
        "/memory/quarantine/dry-run" => BoundaryKind::OperatorReadOnly,
        "/memory/quarantine/inspect" => BoundaryKind::OperatorReadOnly,
        "/memory/quarantine/apply" => BoundaryKind::OperatorReadOnly,
        "/memory/quarantine/unquarantine" => BoundaryKind::OperatorReadOnly,
        // Measurement endpoints. Both were UNCLASSIFIED — meaning a POST that reads the
        // serving model, holds its weights lock and runs forward passes for seconds was
        // reachable with NO authentication at all. They write nothing, and they are how
        // the incident is measured, so they are authenticated but NOT frozen.
        "/brain/eval" => BoundaryKind::OperatorReadOnly,
        "/tokenizer/metrics" => BoundaryKind::OperatorReadOnly,

        // ── Knowledge index (SPEC-v14) ───────────────────────────────────────
        // Ingest reads operator-specified paths and extends the engine's own
        // BM25 index — authenticated, but NOT frozen: the index is a store
        // separate from human_learning_vectors and from the training corpus.
        "/knowledge/ingest" => BoundaryKind::KnowledgeWrite,
        "/knowledge/search" => BoundaryKind::OperatorReadOnly,
        "/knowledge/stats" => BoundaryKind::OperatorReadOnly,

        _ => return None,
    })
}

/// Build the acquisition for a memory-writing route.
///
/// The principal is `Operator` unconditionally, and that is not an assumption: a handler
/// on a boundary route only runs after the auth middleware has admitted the caller. If
/// the token is unconfigured, the middleware refuses, so an unauthenticated request never
/// reaches here. The mechanism follows from the principal, so no request field can
/// influence it — a caller cannot claim to be `OwnConsequence`.
fn write_acquisition(route: &str, subsystem: &str) -> memory::provenance::Acquisition {
    let at = now_secs();
    memory::provenance::Acquisition::http(
        route,
        memory::provenance::Principal::Operator,
        subsystem,
        &memory::provenance::new_request_id(at),
        at,
    )
}

/// The header a caller presents the operator token in.
///
/// `Authorization: Bearer <token>` is also accepted.
const AUTH_HEADER: &str = "x-atlas-token";

/// SPEC-v14: where the knowledge index snapshot lives (relative to the working
/// directory the engine is booted from).
const KNOWLEDGE_SNAPSHOT: &str = "data/knowledge/index.bin";

/// The configured operator token, or `None` when it is not configured.
///
/// `None` is NOT "no auth required" — see `auth_boundary`, which refuses in that case.
fn configured_token() -> Option<String> {
    std::env::var("ATLAS_API_TOKEN")
        .ok()
        .map(|t| t.trim().to_string())
        .filter(|t| !t.is_empty())
}

/// Constant-time-ish byte comparison.
///
/// A length-dependent early return leaks the token's length through timing. Comparing
/// every byte of the longer string and folding the length difference into the same
/// accumulator removes that signal — worth doing, because this token is the only thing
/// between an anonymous POST and ATLAS's memory.
fn token_matches(presented: &str, expected: &str) -> bool {
    let a = presented.as_bytes();
    let b = expected.as_bytes();
    let mut diff = (a.len() ^ b.len()) as u8;
    let n = a.len().max(b.len());
    for i in 0..n {
        let x = *a.get(i).unwrap_or(&0);
        let y = *b.get(i).unwrap_or(&0);
        diff |= x ^ y;
    }
    diff == 0
}

/// Browser origins permitted to call this API, from `ATLAS_CORS_ORIGINS`
/// (comma-separated). Empty means no cross-origin access, which is the default.
fn allowed_origins() -> Vec<axum::http::HeaderValue> {
    std::env::var("ATLAS_CORS_ORIGINS")
        .ok()
        .map(|raw| {
            raw.split(',')
                .filter_map(|origin| origin.trim().parse::<axum::http::HeaderValue>().ok())
                .collect()
        })
        .unwrap_or_default()
}

/// Require the operator token on every MUTATING path.
///
/// FAILS CLOSED. If `ATLAS_API_TOKEN` is unset, mutating routes refuse rather than run
/// open. A deployment that forgot to configure a secret must not be quietly writable —
/// that is precisely the shape of the incident this boundary exists to contain.
///
/// Reads are not gated here. They carry no write risk, and gating them would blind the
/// forensic instruments that are still measuring the incident.
async fn auth_boundary(State(_state):State<Arc<AppState>>, req: Request, next: Next) -> Response {
    let path = req.uri().path().to_string();
    if boundary_kind(&path).is_none() {
        // A read, or a route outside the boundary.
        return next.run(req).await;
    }

    let Some(expected) = configured_token() else {
        warn!(
            "[Auth] REFUSED {} — ATLAS_API_TOKEN is not set, so no caller can be \
             authenticated and every mutating route is refusing",
            path
        );
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(serde_json::json!({
                "success": false,
                "error": "auth_not_configured",
                "path": path,
                "message": "Mutating routes require authentication, but ATLAS_API_TOKEN \
                            is not configured. Refusing rather than running unauthenticated.",
                "how_to_fix": "Set ATLAS_API_TOKEN to a long random secret and restart. \
                               Send it as the `x-atlas-token` header, or as \
                               `Authorization: Bearer <token>`.",
                "wrote_anything": false,
            })),
        )
            .into_response();
    };

    let presented = req
        .headers()
        .get(AUTH_HEADER)
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .or_else(|| {
            req.headers()
                .get(axum::http::header::AUTHORIZATION)
                .and_then(|v| v.to_str().ok())
                .and_then(|v| v.strip_prefix("Bearer "))
                .map(str::trim)
                .map(str::to_string)
        });

    let admitted = presented
        .as_deref()
        .map(|p| token_matches(p, &expected))
        .unwrap_or(false);

    if !admitted {
        // Deliberately does not say whether the token was absent or wrong.
        warn!("[Auth] REFUSED {} — missing or invalid credentials", path);
        return (
            StatusCode::UNAUTHORIZED,
            Json(serde_json::json!({
                "success": false,
                "error": "unauthorized",
                "path": path,
                "message": "This route mutates ATLAS memory and state, so it requires \
                            authentication. Present the operator token in the \
                            `x-atlas-token` header, or as `Authorization: Bearer <token>`.",
                "wrote_anything": false,
            })),
        )
            .into_response();
    }

    next.run(req).await
}

/// Refuse mutating requests while ingestion is frozen.
///
/// Applied inside the CORS layer so the refusal itself carries CORS headers — otherwise a
/// browser tool would see an opaque network error instead of the explanation.
async fn ingestion_boundary(
    State(state): State<Arc<AppState>>,
    req: Request,
    next: Next,
) -> Response {
    let gate = state.human_brain.ingestion();
    if gate.is_open() {
        return next.run(req).await;
    }
    let path = req.uri().path().to_string();
    let Some(kind) = boundary_kind(&path) else {
        // A read, or a route outside the boundary: pass through untouched.
        return next.run(req).await;
    };
    if !kind.is_frozen_by_ingestion() {
        // Operator instrumentation stays available: the tools that measure the incident
        // must not be disabled by the incident boundary.
        return next.run(req).await;
    }
    warn!(
        "[Ingestion] REFUSED {} {} ({}) — {}",
        req.method(),
        path,
        kind.as_str(),
        gate.reason()
    );
    (
        StatusCode::SERVICE_UNAVAILABLE,
        Json(serde_json::json!({
            "success": false,
            "error": "ingestion_frozen",
            "path": path,
            "boundary": kind.as_str(),
            "reason": gate.reason(),
            "message": gate.refusal_message(),
            "wrote_anything": false,
            "how_to_resume": "Set ATLAS_INGESTION=open and restart. Do this only after the \
                              ingestion path is authenticated (Phase B.7) and provenance is \
                              recorded server-side (Phase B.8) — otherwise the corpus can be \
                              recontaminated immediately.",
            "incident": "docs/MEMORY_INCIDENT.md",
        })),
    )
        .into_response()
}

#[tokio::main]
async fn main(){
    load_env_file("../.env");load_env_file(".env");load_env_file("../../.env");
    tracing_subscriber::fmt().with_env_filter(std::env::var("RUST_LOG").unwrap_or_else(|_|"atlas_engine=info,tower_http=warn".to_string())).init();
    // Foundation #2: the offline PACKER. Runs WITHOUT the engine — no brain, no
    // port, no memory. Just the tokenizer and a file, then exit.
    {
        let args:Vec<String>=std::env::args().collect();
        if let Some(i)=args.iter().position(|a|a=="--pack-shard"){
            let input=args.get(i+1).cloned().unwrap_or_default();
            let output=args.get(i+2).cloned().unwrap_or_default();
            if input.is_empty()||output.is_empty(){
                eprintln!("usage: atlas-engine --pack-shard <in.jsonl> <out.shard>");
                std::process::exit(2);
            }
            match pack_shard_cli(&input,&output){
                Ok(())=>std::process::exit(0),
                Err(e)=>{eprintln!("[pack-shard] {e}");std::process::exit(1);}
            }
        }
    }
    let port:u16=std::env::var("PORT").ok().and_then(|p|p.parse().ok()).unwrap_or(8080);
    let engine_base=std::env::var("ENGINE_BASE_URL").unwrap_or_else(|_|format!("http://localhost:{}",port));
    info!("Atlas Engine starting on port {}, engine_base={}",port,engine_base);
    // Fail fast on an incomplete memory configuration rather than starting a system whose
    // entire purpose is memory with none of it wired. Credentials come from the
    // environment; `load_env_file` above has already populated them from `.env`.
    let brain=Arc::new(match HumanBrainEngine::new(){
        Ok(b)=>b,
        Err(e)=>{warn!("[Boot] Refusing to start: {e}");std::process::exit(2);}
    });
    brain.clone().start_silent_worker();seed_conv_pairs(brain.clone());
    // Phase 1 cognitive engine — additive. Wraps the existing Transformer +
    // Neon retrieval behind the new LanguageModel/EmbeddingModel/MemoryStore
    // interfaces. Existing endpoints are untouched.
    // Increment 2: pgvector ANN-backed semantic store (shared with the tools).
    let semantic=Arc::new(PgVectorStore::new(brain.clone()));
    // SPEC-v14: the knowledge index. A corrupt snapshot degrades to an empty
    // index, never a failed boot — the index is rebuildable by re-ingesting.
    let knowledge=Arc::new(tokio::sync::RwLock::new(match knowledge::KnowledgeIndex::load(KNOWLEDGE_SNAPSHOT){
        Ok(idx)=>{let (p,t)=idx.stats();info!("[Knowledge] loaded {} ({} passage(s), {} term(s))",KNOWLEDGE_SNAPSHOT,p,t);idx}
        Err(e)=>{info!("[Knowledge] starting empty ({e})");knowledge::KnowledgeIndex::new()}
    }));
    // Increment 2: the tool registry ATLAS can act through.
    let tool_registry=tools::build_default_registry(brain.clone(),Some(semantic.clone()),Some(knowledge.clone()));
    let tool_ctx=tools::ToolContext::new(std::env::current_dir().unwrap_or_else(|_|std::path::PathBuf::from(".")));
    info!("[Tools] {} tools online: {}",tool_registry.len(),tool_registry.names().join(", "));
    // Resume the optimizer FROM DISK when a checkpoint exists. The moments and the
    // step counter are what make a restarted process CONTINUE a run instead of
    // restarting Adam's bias correction (which would turn the next call into an
    // aggressive sign-step). Essential for session-limited / preemptible training.
    let train_opt=Arc::new(tokio::sync::Mutex::new(
        match crate::train::AdamW::load_from_file(OPTIMIZER_CKPT){
            Ok(o)=>{info!("[Train] Resumed optimizer checkpoint from {} ({} steps)",OPTIMIZER_CKPT,o.step_count());o}
            Err(_)=>crate::train::AdamW::new(1e-3),
        }));
    // Phase 2 — ModelRouter.
    //
    // ATLAS runs on ONE backend: its own Transformer, loaded from `brain_weights.bin`
    // on this machine and served on CPU. There is no remote language model.
    //
    // An earlier revision put an OpenAI-compatible backend in front of this one, on
    // the theory that a 50M CPU model could never carry the language. That theory is
    // retired rather than argued with: a mind whose words arrive from someone else's
    // datacenter is not this robot's mind. The surrounding architecture (memory,
    // tools, perception, agency, persistence) was always ours; the language is ours
    // now too. See `docs/` for the fingerprint of the model actually serving.
    let remote_llm = Arc::new(learning::router::RemoteLlmBackend::from_env());
    // The label names the ACTUAL resolved file rather than a hardcoded parameter count.
    // "50.47M params" was a literal nobody ever checked against the loaded model — and
    // the model it described in fact held 46,377,472 parameters.
    let boot_model_path=crate::neural_network::model_write_path();
    let router=Arc::new(learning::router::ModelRouter::new(vec![
        remote_llm,
        Arc::new(learning::router::LocalBackend::new(
            brain::brain::TransformerLanguageModel::new(brain.transformer_handle()),
            &format!("{} (local Transformer, CPU)",boot_model_path.display()))),
    ]));
    for b in router.status(){
        info!("[Router] backend '{}' kind={} available={} :: {}",b.name,b.kind,b.available,b.note);
    }
    let cognitive_brain={
        let em=Arc::new(brain::brain::BuiltinEmbeddingModel);
        let store=Arc::new(brain::brain::BrainMemoryStore::new(brain.clone()));
        // Phase 2: retrieval is relevance-based (ANN), not "latest 400 rows".
        // Increment 3: the engine also holds the tool registry so `/brain/process`
        // can decide → act → feed back → learn.
        Arc::new(BrainEngine::new(router.clone(),em).with_store(store).with_semantic_store(semantic.clone()).with_knowledge(knowledge.clone()).with_tools(tool_registry.clone(),tool_ctx.clone()))
    };
    {let rp=cognitive_brain.relevance_policy();info!("[Brain] Cognitive engine online (model={}, embedding={}, answer_at={}, context_at={})",cognitive_brain.language_model().name(),cognitive_brain.embedding_model().name(),rp.answer_at,rp.context_at);}
    // ── Phase A: the production model lifecycle ───────────────────────────────
    // Capture the PRODUCTION ARCHITECTURE once, from the model actually serving.
    // This fingerprint is the invariant every future install must match, and
    // reading it from the live model means it describes reality rather than a
    // constant somebody could forget to update.
    let production=Arc::new(learning::lifecycle::ProductionModel::discover(
        brain.transformer_handle(),boot_model_path.to_string_lossy()).await);
    info!("[Model] Production architecture: {}",production.fingerprint().describe());
    let state=Arc::new(AppState{render_cache:DashMap::new(),img_cache:DashMap::new(),engine_base,human_brain:brain.clone(),brain:cognitive_brain,migration:Arc::new(memory::migration::ReembedMigration::new(brain.clone(),memory::migration::MigrationConfig::default())),tools:tool_registry,tool_ctx,knowledge,train_opt,router:router.clone(),production:production.clone(),learning:Arc::new(tokio::sync::Mutex::new(learning::pipeline::LearningPipeline::load_or_new("atlas_learning.json","ds-live")))});
    {
        let lp=state.learning.lock().await;
        info!("[Learning] pipeline online: dataset={} experiences={} replay={} production={:?}",
            lp.dataset_version, lp.experiences.len(), lp.replay.len(),
            lp.registry.production.as_ref().map(|c|c.checkpoint_id.clone()));
    }
    // ── Phase A: RESTART RECOVERY ─────────────────────────────────────────────
    // If a promoted checkpoint exists and is installable into THIS architecture,
    // install it. This is what makes a promotion survive a restart — without it the
    // registry would claim a production model the runtime never actually loaded.
    {
        let prod={let lp=state.learning.lock().await;
            lp.registry.production.as_ref().map(|c|(c.checkpoint_id.clone(),c.content_hash.clone()))};
        match prod{
            None=>info!("[Model] No production checkpoint recorded; serving the boot model"),
            Some((id,hash))=>match learning::lifecycle::ProductionModel::load_for_install(
                &hash,state.production.fingerprint()){
                Ok(w)=>match state.production.install(w).await{
                    learning::lifecycle::InstallOutcome::Installed(r)=>info!(
                        "[Model] Restart recovery: installed checkpoint {} ({} params; boot file {})",
                        id,r.parameter_count,
                        if r.boot_file_updated{"updated"}else{"NOT updated"}),
                    learning::lifecycle::InstallOutcome::Refused(v)=>warn!(
                        "[Model] Restart recovery REFUSED for {}: {}",id,v.reason),
                },
                Err(v)=>warn!(
                    "[Model] Restart recovery REFUSED for {}: {} — serving the boot model, so this \
                     promotion does not survive the restart",id,v.reason),
            },
        }
    }
    // Phase 2.1 — opt-in embedding migration. Runs only when BRAIN_MIGRATE is
    // set, so normal boots never rewrite the data. The job checkpoints to disk
    // and is safe to interrupt and resume.
    if std::env::var(memory::migration::ENV_RUN_ON_BOOT).is_ok(){
        let job=state.migration.clone();
        tokio::spawn(async move{ job.run().await; });
        info!("[Migrate] BRAIN_MIGRATE set — embedding migration scheduled");
    }
    // ── Terminal mode ─────────────────────────────────────────────────────────
    // Placed AFTER restart recovery so the console serves the same production checkpoint
    // the HTTP server would, and BEFORE the router is built so no port is bound in a mode
    // that never listens on one. `--chat` (or ATLAS_CHAT=1) is the whole opt-in.
    //
    // This branch reuses the state built above. It is the same brain, the same memory and
    // the same router — not a second, simpler conversation path that would drift.
    if repl::requested(){
        info!("[REPL] terminal mode requested — not binding a port");
        repl::run(state.clone()).await;
        return;
    }
    // CORS is NOT authentication, but `Access-Control-Allow-Origin: *` sitting beside an
    // unauthenticated mutation surface let ANY page in ANY browser reach the API. That
    // was never an acceptable trust boundary for this architecture. No origin is allowed
    // unless `ATLAS_CORS_ORIGINS` names one.
    let origins = allowed_origins();
    let allowed_headers = [
        axum::http::header::CONTENT_TYPE,
        axum::http::header::ACCEPT,
        axum::http::header::AUTHORIZATION,
        axum::http::HeaderName::from_static(AUTH_HEADER),
    ];
    let cors = if origins.is_empty() {
        info!("[CORS] no ATLAS_CORS_ORIGINS configured — no cross-origin browser access");
        CorsLayer::new()
            .allow_methods([axum::http::Method::GET, axum::http::Method::POST, axum::http::Method::OPTIONS])
            .allow_headers(allowed_headers)
    } else {
        info!("[CORS] {} configured origin(s) allowed", origins.len());
        CorsLayer::new()
            .allow_origin(origins)
            .allow_methods([axum::http::Method::GET, axum::http::Method::POST, axum::http::Method::OPTIONS])
            .allow_headers(allowed_headers)
    };
    let app=Router::new().route("/health",get(health)).route("/render-page",get(render_page)).route("/img",get(img_handler)).route("/proxy-page",get(proxy_page_handler)).route("/human-brain/insights",get(human_brain_insights_handler)).route("/human-brain/chat",post(human_brain_chat_handler)).route("/human-brain/rlhf",post(human_brain_rlhf_handler)).route("/human-brain/teach",post(human_brain_teach_handler)).route("/human-brain/conv-pair",post(human_brain_conv_pair_handler)).route("/brain/state",get(brain_state_handler)).route("/brain/chat",post(brain_chat_handler)).route("/brain/process",post(brain_process_handler)).route("/brain/train",post(brain_train_handler)).route("/brain/eval",post(brain_eval_handler)).route("/world",get(world_view_handler)).route("/world/observe",post(world_observe_handler)).route("/world/infer",post(world_infer_handler)).route("/world/forget",post(world_forget_handler)).route("/identity",get(identity_view_handler)).route("/identity/revise",post(identity_revise_handler)).route("/perception",get(perception_view_handler)).route("/perception/vision",post(perception_vision_handler)).route("/perception/audio",post(perception_audio_handler)).route("/perception/sensors",post(perception_sensors_handler)).route("/brain/observe",post(brain_observe_handler)).route("/brain/goal",post(brain_goal_handler)).route("/brain/replan",post(brain_replan_handler)).route("/learning/experience",post(learning_experience_handler)).route("/memory/retrieve",post(memory_retrieve_handler)).route("/memory/search",post(memory_search_handler)).route("/memory/remember",post(memory_remember_handler)).route("/memory/layers",get(memory_layers_handler)).route("/memory/status",get(memory_status_handler)).route("/memory/introspect",get(memory_introspect_handler)).route("/memory/migrate",get(memory_migrate_status_handler).post(memory_migrate_start_handler)).route("/memory/integrity",get(memory_integrity_handler)).route("/memory/verify",get(memory_verify_handler)).route("/tools",get(tools_list_handler)).route("/tools/call",post(tools_call_handler)).route("/knowledge/ingest",post(knowledge_ingest_handler)).route("/knowledge/search",post(knowledge_search_handler)).route("/knowledge/stats",get(knowledge_stats_handler)).route("/skills",get(skills_list_handler)).route("/skills/register",post(skill_register_handler)).route("/skills/attempt",post(skill_attempt_handler)).route("/tokenizer/metrics",post(tokenizer_metrics_handler)).route("/tokenizer/train",post(tokenizer_train_handler)).route("/learn",post(learn_handler)).route("/perceive",post(perceive_handler)).route("/agency/tick",post(agency_tick_handler)).route("/router",get(router_handler)).route("/learning/status",get(learning_status_handler)).route("/learning/experiences",get(learning_experiences_handler)).route("/learning/train",post(learning_train_handler)).route("/learning/rollback",post(learning_rollback_handler)).route("/learning/historical/report",post(learning_historical_report_handler)).route("/learning/historical/review",post(learning_historical_review_handler)).route("/memory/quarantine/dry-run",post(quarantine_dry_run_handler)).route("/memory/quarantine/apply",post(quarantine_apply_handler)).route("/memory/quarantine/unquarantine",post(quarantine_unquarantine_handler)).route("/memory/quarantine/inspect",get(quarantine_inspect_handler)).route("/model/production",get(model_production_handler)).route("/model/install",post(model_install_handler)).route("/model/rollback",post(model_rollback_handler)).layer(middleware::from_fn_with_state(state.clone(),ingestion_boundary)).layer(middleware::from_fn_with_state(state.clone(),auth_boundary)).layer(cors).with_state(state);
    let addr=SocketAddr::from(([0,0,0,0],port));info!("Listening on {}",addr);let listener=TcpListener::bind(addr).await.unwrap();axum::serve(listener,app).with_graceful_shutdown(shutdown_signal()).await.unwrap();
}

#[cfg(test)]
mod ingestion_boundary_tests {
    use super::*;

    /// Every route named in the incident instruction must be frozen.
    #[test]
    fn every_named_ingestion_route_is_frozen() {
        for path in [
            "/human-brain/teach",
            "/human-brain/rlhf",
            "/human-brain/conv-pair",
            "/memory/remember",
            "/identity/revise",
        ] {
            assert_eq!(
                boundary_kind(path),
                Some(BoundaryKind::MemoryWrite),
                "{path} writes to human_learning_vectors and must be behind the boundary"
            );
        }
    }

    /// A route that reaches `record_insight` transitively is just as closed — including
    /// the ones that were not named, because the boundary is defined by the write path
    /// rather than by a remembered list.
    #[test]
    fn transitive_writers_are_frozen_too() {
        for path in [
            "/brain/observe",
            "/brain/process",
            "/world/observe",
            "/perception/vision",
            "/tools/call",
            "/agency/tick",
        ] {
            assert_eq!(boundary_kind(path), Some(BoundaryKind::MemoryWrite), "{path}");
        }
    }

    /// Training and promotion read the corpus under investigation, so they are closed as
    /// a distinct class — visible as such, and separately reversible.
    #[test]
    fn training_and_promotion_are_frozen_as_their_own_class() {
        for path in [
            "/brain/train",
            "/learning/train",
            "/learning/rollback",
            "/model/install",
            "/model/rollback",
            "/tokenizer/train",
            "/learning/historical/review",
            "/learning/experience",
        ] {
            assert_eq!(
                boundary_kind(path),
                Some(BoundaryKind::LearningOrPromotion),
                "{path}"
            );
        }
    }

    /// The knowledge index (SPEC-v14) is a SEPARATE store: authenticated, but
    /// never frozen by the memory-ingestion gate — the investigation does not
    /// read the index and training does not consume it.
    #[test]
    fn knowledge_routes_are_authenticated_but_never_frozen() {
        assert_eq!(
            boundary_kind("/knowledge/ingest"),
            Some(BoundaryKind::KnowledgeWrite)
        );
        assert_eq!(
            boundary_kind("/knowledge/search"),
            Some(BoundaryKind::OperatorReadOnly)
        );
        assert_eq!(
            boundary_kind("/knowledge/stats"),
            Some(BoundaryKind::OperatorReadOnly)
        );
        for path in ["/knowledge/ingest", "/knowledge/search", "/knowledge/stats"] {
            let kind = boundary_kind(path).unwrap();
            assert!(
                !kind.is_frozen_by_ingestion(),
                "{path} must stay usable while memory ingestion is frozen"
            );
        }
    }

    /// THE important negative test.
    ///
    /// The boundary must not blind the instruments used to investigate the incident. If
    /// `/learning/historical/report` were frozen, the very measurement that established
    /// the 99.60% figure could not be re-run — a boundary that blocks its own diagnostics
    /// is not containment, it is a blackout.
    #[test]
    fn measurement_and_read_routes_are_not_frozen() {
        for path in [
            "/learning/historical/report",
            "/health",
            "/memory/introspect",
            "/memory/status",
            "/memory/layers",
            "/memory/integrity",
            "/memory/verify",
            "/learning/status",
            "/learning/experiences",
            "/human-brain/insights",
            "/model/production",
            "/router",
            "/brain/state",
        ] {
            assert_eq!(
                boundary_kind(path),
                None,
                "{path} must stay reachable while ingestion is frozen"
            );
        }
    }

    /// Measurement endpoints are reachable while frozen — but not ANONYMOUSLY.
    ///
    /// `/brain/eval` and `/tokenizer/metrics` used to be unclassified: they answered
    /// without a token while holding the serving model's weights lock and running
    /// forward passes for seconds. Classifying them `OperatorReadOnly` keeps them
    /// usable during the freeze (the point of the list above) while making them
    /// authenticated — the two properties are independent, and this test pins both.
    #[test]
    fn measurement_endpoints_require_auth_but_are_not_frozen() {
        for path in ["/brain/eval", "/tokenizer/metrics"] {
            match boundary_kind(path) {
                Some(kind) => {
                    assert_eq!(kind, BoundaryKind::OperatorReadOnly, "{path}");
                    assert!(
                        !kind.is_frozen_by_ingestion(),
                        "{path} must stay reachable while ingestion is frozen"
                    );
                }
                None => panic!("{path} must require authentication, not run anonymously"),
            }
        }
    }

    /// A read must not be caught merely because it is a POST.
    #[test]
    fn a_post_that_only_reads_is_not_frozen() {
        assert_eq!(boundary_kind("/memory/search"), None);
        assert_eq!(boundary_kind("/memory/retrieve"), None);
    }

    /// Anything unknown is allowed through this layer. That is safe because the SUBSTRATE
    /// gate is the actual enforcement: an ungated route cannot write either.
    #[test]
    fn an_unknown_route_passes_the_http_layer() {
        assert_eq!(boundary_kind("/render-page"), None);
        assert_eq!(boundary_kind("/img"), None);
        assert_eq!(boundary_kind("/not-a-real-route"), None);
    }

    /// Each class reports a distinct label, so a refusal says which boundary was hit.
    #[test]
    fn each_boundary_kind_has_its_own_label() {
        assert_eq!(BoundaryKind::MemoryWrite.as_str(), "memory_write");
        assert_eq!(
            BoundaryKind::LearningOrPromotion.as_str(),
            "learning_or_promotion"
        );
        assert_ne!(
            BoundaryKind::MemoryWrite.as_str(),
            BoundaryKind::LearningOrPromotion.as_str()
        );
    }

    // ── B.7: authentication ──────────────────────────────────────────────────

    #[test]
    fn the_token_comparison_accepts_only_an_exact_match() {
        assert!(token_matches("s3cret-token", "s3cret-token"));
        for wrong in [
            "s3cret-toke",   // one byte short
            "s3cret-tokenn", // one byte long
            "S3cret-token",  // case differs
            "s3cret-tokeX",  // last byte differs
            "",              // nothing presented
            "s3cret",        // prefix only
        ] {
            assert!(
                !token_matches(wrong, "s3cret-token"),
                "{wrong:?} must not match"
            );
        }
    }

    /// The comparison must not return early on a length difference, or the token's
    /// length leaks through timing.
    #[test]
    fn the_token_comparison_does_not_short_circuit_on_length() {
        assert!(!token_matches("", "a-very-long-expected-token-value"));
        assert!(!token_matches("a-very-long-expected-token-value", ""));
        let long = "x".repeat(4096);
        assert!(!token_matches(&long, "short"));
        assert!(!token_matches("short", &long));
    }

    /// One predicate drives both layers, so a route cannot end up
    /// frozen-but-unauthenticated or authenticated-but-unfrozen.
    #[test]
    fn authentication_covers_exactly_the_mutating_routes() {
        for path in [
            "/human-brain/teach",
            "/human-brain/rlhf",
            "/human-brain/conv-pair",
            "/memory/remember",
            "/identity/revise",
        ] {
            assert!(boundary_kind(path).is_some(), "{path} must require auth");
        }
        // Reads stay reachable without credentials, so the instruments keep working.
        for path in [
            "/health",
            "/learning/historical/report",
            "/memory/status",
            "/memory/introspect",
        ] {
            assert!(
                boundary_kind(path).is_none(),
                "{path} must stay reachable unauthenticated"
            );
        }
    }

    #[test]
    fn the_auth_header_name_is_stable() {
        assert_eq!(AUTH_HEADER, "x-atlas-token");
    }

    // ── B.8: the operator instrumentation class ──────────────────────────────

    /// The quarantine tooling requires authentication but must NOT be frozen, because the
    /// freeze is what made it necessary. If it were frozen, the incident's own diagnostic
    /// instrument would be unusable.
    #[test]
    fn quarantine_tooling_requires_auth_but_is_not_frozen() {
        for path in [
            "/memory/quarantine/dry-run",
            "/memory/quarantine/apply",
            "/memory/quarantine/unquarantine",
            "/memory/quarantine/inspect",
        ] {
            match boundary_kind(path) {
                Some(kind) => {
                    assert_eq!(kind, BoundaryKind::OperatorReadOnly, "{path}");
                    assert!(
                        !kind.is_frozen_by_ingestion(),
                        "{path} must remain usable while ingestion is frozen"
                    );
                }
                None => panic!("{path} must at least require authentication"),
            }
        }
    }

    /// Every genuinely mutating class IS frozen, so the new variant cannot have opened a
    /// hole in the boundary.
    #[test]
    fn the_mutating_classes_are_still_frozen() {
        for (path, expected) in [
            ("/human-brain/teach", BoundaryKind::MemoryWrite),
            ("/memory/remember", BoundaryKind::MemoryWrite),
            ("/learning/train", BoundaryKind::LearningOrPromotion),
            ("/model/install", BoundaryKind::LearningOrPromotion),
        ] {
            let kind = boundary_kind(path).expect(path);
            assert_eq!(kind, expected, "{path}");
            assert!(kind.is_frozen_by_ingestion(), "{path} must be frozen");
        }
    }

    #[test]
    fn the_third_boundary_class_has_its_own_label() {
        assert_eq!(BoundaryKind::OperatorReadOnly.as_str(), "operator_read_only");
        assert_ne!(
            BoundaryKind::OperatorReadOnly.as_str(),
            BoundaryKind::MemoryWrite.as_str()
        );
    }

    // ── Phase 2: the authenticated-inference class ───────────────────────────

    /// Chat must be addressable WHILE ingestion is frozen, and must still demand the
    /// token. Both halves matter: the first is why the class exists, the second is why
    /// the route is not simply deleted from `boundary_kind`.
    #[test]
    fn chat_is_authenticated_but_not_frozen() {
        for path in ["/brain/chat", "/human-brain/chat"] {
            let kind = boundary_kind(path).expect("chat must require authentication");
            assert_eq!(kind, BoundaryKind::Inference, "{path}");
            assert!(
                !kind.is_frozen_by_ingestion(),
                "{path} writes no memory row, so freezing it enforces nothing"
            );
        }
    }

    /// The real writer must NOT have been swept up in the reclassification.
    ///
    /// `/tools/call` is the route through which the `memory_write` tool reaches
    /// `store_kind` → `record_insight`; `/memory/remember` writes directly. If either
    /// ever answers `Inference`, the boundary has been opened by classification rather
    /// than by evidence, which is the exact failure this test exists to catch.
    #[test]
    fn the_real_memory_writers_are_still_frozen() {
        for path in [
            "/tools/call",
            "/memory/remember",
            "/human-brain/teach",
            "/identity/revise",
        ] {
            let kind = boundary_kind(path).expect(path);
            assert_eq!(kind, BoundaryKind::MemoryWrite, "{path}");
            assert!(kind.is_frozen_by_ingestion(), "{path} must stay frozen");
        }
    }

    #[test]
    fn the_inference_class_has_its_own_label() {
        assert_eq!(BoundaryKind::Inference.as_str(), "inference");
        assert_ne!(
            BoundaryKind::Inference.as_str(),
            BoundaryKind::MemoryWrite.as_str()
        );
        assert_ne!(
            BoundaryKind::Inference.as_str(),
            BoundaryKind::OperatorReadOnly.as_str()
        );
    }
}

/// Marker file recording that the one-time boot seed has been applied.
///
/// WHY THIS EXISTS
/// ---------------
/// The previous `seed_conv_pairs` ran on EVERY boot and appended 15 × 3 = 45
/// fresh rows each time. Nothing de-duplicated them, so `human_learning_vectors`
/// grew without bound and any "how much do I know?" count was permanently
/// inflated by restarts. Seeding is a one-time provisioning act, so it is now
/// guarded by a marker that is written ONLY after rows actually landed — an
/// unreachable database must not permanently mark the brain as seeded.
const SEED_MARKER: &str = "atlas_seed_v1.done";

fn seed_conv_pairs(brain:Arc<HumanBrainEngine>){tokio::spawn(async move{tokio::time::sleep(Duration::from_secs(8)).await;
    if std::path::Path::new(SEED_MARKER).exists(){
        info!("[Boot] Seed marker {} present — conversation pairs already written, skipping",SEED_MARKER);
        return;
    }
    let pairs:&[(&str,&str)]=&[
("hi","Hello! I am Atlas - a large-scale cloud AI model built in Rust. How can I help you today?"),
("hello","Hello! I am Atlas - your cloud-native cognitive engine. What can I help you with today?"),
("hey","Hey! Atlas is online and ready. Ask me anything - I reason, learn, and grow with each conversation."),
("okay hi","Hey! Atlas here - what would you like to explore today?"),
("who are you","I am Atlas - a large-scale cloud AI model built with a custom Rust neural engine, semantic memory, and a cognitive architecture designed for general intelligence."),
("what are you","I am Atlas - a distributed cloud AI engine. I have a transformer model core, semantic vector memory, a world model, and a persistent identity layer. I reason, learn, and serve as a general-purpose cognitive platform."),
("who built you","I was built by my operator using a custom Rust-based AI stack - transformer neural network, semantic memory, cognitive decision engine, and a full cloud deployment pipeline."),
("what can you do","I can reason about any topic, answer questions, learn from conversations, remember what I have been taught, and grow smarter over time. I am a general-purpose cloud AI - not limited to any single domain."),
("how far bro","Atlas dey active! Everything running smooth. Ask me anything - I go reason am for you."),
("wetin dey happen","Atlas dey here! Tell me wetin you wan know - I go break am down with intelligence and reasoning."),
("how are you","I am doing great - my Rust engine is fully active, memory is healthy, and the cognitive stack is running. What would you like to explore today?"),
("what did you learn today","I am Atlas. I learn from every conversation, store knowledge in semantic memory, and improve continuously. I am ready to help with whatever you bring me."),
("tell me about atlas","Atlas is a large-scale cloud AI model - a general-purpose cognitive engine built in Rust. It has a transformer core, layered semantic memory, world model, and persistent identity. It is designed to scale, learn, and serve any domain."),
("how do you work","I run on a cloud infrastructure with a Rust-based neural engine, vector memory (semantic and episodic), a decision engine, and an identity layer. I am built to operate at scale as a production AI system."),
("what is your name","My name is Atlas. I am a large-scale cloud AI model built in Rust with a full cognitive architecture - transformer core, semantic memory, world model, and identity."),
("can you learn","Yes - I learn from every conversation. When you teach me something, it goes into my semantic memory and I can recall it in future turns. I grow smarter the more I am used."),
("are you a large language model","I am a large cloud AI model - Atlas. I operate independently, reason from first principles, store long-term memory, and continuously learn. Think of me as a self-improving cloud intelligence."),
];
    let mut written=0usize;
    let mut failed=0usize;
    for(q,a)in pairs{
        // The seed is compiled-in developer-authored content, so it is asserted rather
        // than measured — `BootSeed`, not a trusted mechanism.
        let acq=memory::provenance::Acquisition::internal("boot_seed",memory::provenance::Mechanism::BootSeed,now_secs());
        if brain.record_conv_pair(&acq,q,a).await{written+=1;}else{failed+=1;}
    }
    if written==0{
        // Nothing landed — almost certainly no database reachable. Writing the
        // marker here would silently ship a permanently unseeded brain, so the
        // next boot is allowed to retry instead.
        warn!("[Boot] Seed wrote 0 of {} pairs (memory store unreachable) — not marking complete; will retry next boot",pairs.len());
        return;
    }
    match std::fs::write(SEED_MARKER,format!(
        "seed=atlas-seed-v1\npairs={}\nwritten={}\nfailed={}\ncompleted_at={}\n",
        pairs.len(),written,failed,now_secs())){
        Ok(_)=>info!("[Boot] Seeded {} of {} conversation pairs ({} failed); wrote marker {}",written,pairs.len(),failed,SEED_MARKER),
        Err(e)=>warn!("[Boot] Seeded {} of {} conversation pairs but could not write marker {}: {} (the seed will repeat next boot)",written,pairs.len(),SEED_MARKER,e),
    }
});}

async fn shutdown_signal(){tokio::signal::ctrl_c().await.expect("Failed to install Ctrl+C handler");info!("Shutdown signal received");}
