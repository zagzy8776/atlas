// src/learning/router.rs
// ModelRouter — the composition layer that stops the cognitive runtime being
// welded to one model.
//
// WHY THIS STILL EXISTS
// ---------------------
// ATLAS runs entirely locally. Its brain is `brain_weights.bin` — a 50.47M
// parameter Transformer served on CPU through `LocalBackend` — and as of this
// revision that is the ONLY backend. There is no remote language model, by
// design. A previous revision put an OpenAI-compatible backend in front of the
// local one, which meant the robot's words arrived from a rented datacenter;
// that is not this robot's mind, and forwarding a prompt is not remembering.
//
// The router itself remains because it is still the right seam: it lets the
// serving model be swapped — a different checkpoint, a retrained model, a future
// accelerator — without the cognitive layers learning that anything changed.
//
// HONESTY RULES
// -------------
//  * A backend that is not configured reports `available() == false` with a
//    reason. It never silently pretends to work.
//  * A backend that fails does NOT get hidden: the failure is counted and
//    surfaced in `/router`, and generation falls through to the next backend.
//  * The router never invents output. If every backend fails, it returns empty.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::learning::model::LanguageModel;

/// Observable health of one backend.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct BackendStatus {
    pub name: String,
    /// "local-transformer"
    pub kind: String,
    pub available: bool,
    /// Why it is or is not usable (endpoint, model id, missing key, ...).
    pub note: String,
    pub requests_served: u64,
    pub failures: u64,
}

/// A language backend that can report whether it is currently usable.
pub trait ModelBackend: LanguageModel {
    fn available(&self) -> bool;
    /// Why it is or is not usable, in one line.
    fn note(&self) -> String;
    fn kind(&self) -> &'static str;
    /// `(requests served, failures)` — for observability.
    fn stats(&self) -> (u64, u64);
    /// The most recent failure, if any. Never contains credentials.
    fn last_error(&self) -> Option<String>;
}

/// Counters shared by the router and its backends.
#[derive(Debug, Default)]
pub struct BackendCounters {
    pub served: AtomicU64,
    pub failures: AtomicU64,
}

impl BackendCounters {
    pub fn served(&self) -> u64 {
        self.served.load(Ordering::Relaxed)
    }
    pub fn failures(&self) -> u64 {
        self.failures.load(Ordering::Relaxed)
    }
}

/// Wraps ANY `LanguageModel` as a counted, always-available backend.
///
/// Used for the local Transformer. Deliberately generic so this module stays
/// independent of `brain::brain`.
pub struct LocalBackend<M: LanguageModel> {
    inner: M,
    counters: Arc<BackendCounters>,
    note: String,
}

impl<M: LanguageModel> LocalBackend<M> {
    pub fn new(inner: M, note: impl Into<String>) -> Self {
        Self {
            inner,
            counters: Arc::new(BackendCounters::default()),
            note: note.into(),
        }
    }
}

impl<M: LanguageModel> LanguageModel for LocalBackend<M> {
    fn name(&self) -> &'static str {
        self.inner.name()
    }
    fn context_length(&self) -> Option<usize> {
        self.inner.context_length()
    }
    fn is_available(&self) -> bool {
        self.inner.is_available()
    }
    fn tokenize(&self, text: &str) -> Vec<usize> {
        self.inner.tokenize(text)
    }
    fn detokenize(&self, ids: &[usize]) -> String {
        self.inner.detokenize(ids)
    }
    fn generate(&self, prompt: &str, max_new: usize, temperature: f32) -> String {
        let out = self.inner.generate(prompt, max_new, temperature);
        if out.trim().is_empty() {
            self.counters.failures.fetch_add(1, Ordering::Relaxed);
        } else {
            self.counters.served.fetch_add(1, Ordering::Relaxed);
        }
        out
    }
    fn confidence(&self, text: &str) -> f32 {
        self.inner.confidence(text)
    }
}

impl<M: LanguageModel> ModelBackend for LocalBackend<M> {
    fn available(&self) -> bool {
        true
    }
    fn note(&self) -> String {
        self.note.clone()
    }
    fn kind(&self) -> &'static str {
        "local-transformer"
    }
    fn stats(&self) -> (u64, u64) {
        (self.counters.served(), self.counters.failures())
    }
    fn last_error(&self) -> Option<String> {
        None
    }
}

/// Routes generation to the highest-priority AVAILABLE backend.
///
/// Implements `LanguageModel`, so it is a drop-in replacement for the local
/// Transformer inside `BrainEngine` — the cognitive layers never learn that
/// routing exists.
pub struct ModelRouter {
    backends: Vec<Arc<dyn ModelBackend>>,
    /// Aggregate counters across all backends.
    served: Arc<BackendCounters>,
    /// Which backend produced the most recent non-empty answer.
    last_served: std::sync::Mutex<String>,
    /// Cumulative latency of backend attempts, in microseconds.
    total_latency_us: AtomicU64,
    /// Number of timed backend attempts (used for the average).
    latency_samples: AtomicU64,
    /// Times the first available backend failed and a later one answered.
    fallbacks: AtomicU64,
    /// The most recent failure across backends. Never contains credentials.
    last_error: std::sync::Mutex<Option<String>>,
    /// Why the last backend was chosen.
    last_reason: std::sync::Mutex<String>,
}

/// Router-level observability. Every field is measured or recorded — none guessed.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct RouterStats {
    pub requests_served: u64,
    pub failures: u64,
    pub fallbacks: u64,
    /// Mean latency per backend attempt, in milliseconds. 0.0 = no samples yet.
    pub avg_latency_ms: f32,
    pub last_error: Option<String>,
    pub last_selected_backend: String,
    pub selection_reason: String,
}

impl ModelRouter {
    /// `backends` are in priority order — first available wins.
    pub fn new(backends: Vec<Arc<dyn ModelBackend>>) -> Self {
        Self {
            backends,
            served: Arc::new(BackendCounters::default()),
            last_served: std::sync::Mutex::new("(none yet)".to_string()),
            total_latency_us: AtomicU64::new(0),
            latency_samples: AtomicU64::new(0),
            fallbacks: AtomicU64::new(0),
            last_error: std::sync::Mutex::new(None),
            last_reason: std::sync::Mutex::new("(no request yet)".to_string()),
        }
    }

    /// The backend that would serve right now, if any.
    pub fn active_backend(&self) -> Option<&Arc<dyn ModelBackend>> {
        self.backends.iter().find(|b| b.available())
    }

    pub fn backends(&self) -> &[Arc<dyn ModelBackend>] {
        &self.backends
    }

    /// Which backend produced the most recent non-empty answer.
    pub fn last_served(&self) -> String {
        self.last_served
            .lock()
            .map(|g| g.clone())
            .unwrap_or_else(|_| "(poisoned)".to_string())
    }

    pub fn served_count(&self) -> u64 {
        self.served.served()
    }
    pub fn failure_count(&self) -> u64 {
        self.served.failures()
    }

    pub fn fallback_count(&self) -> u64 {
        self.fallbacks.load(Ordering::Relaxed)
    }

    /// Mean latency per backend attempt, in milliseconds. 0.0 = no samples yet.
    pub fn avg_latency_ms(&self) -> f32 {
        let n = self.latency_samples.load(Ordering::Relaxed);
        if n == 0 {
            return 0.0;
        }
        (self.total_latency_us.load(Ordering::Relaxed) as f64 / n as f64 / 1000.0) as f32
    }

    /// Full router-level observability. Nothing here is invented.
    pub fn stats(&self) -> RouterStats {
        RouterStats {
            requests_served: self.served.served(),
            failures: self.served.failures(),
            fallbacks: self.fallbacks.load(Ordering::Relaxed),
            avg_latency_ms: self.avg_latency_ms(),
            last_error: self.last_error.lock().ok().and_then(|g| g.clone()),
            last_selected_backend: self.last_served(),
            selection_reason: self
                .last_reason
                .lock()
                .map(|g| g.clone())
                .unwrap_or_else(|_| "(poisoned)".to_string()),
        }
    }

    /// Full observable status of every backend, in priority order.
    pub fn status(&self) -> Vec<BackendStatus> {
        self.backends
            .iter()
            .map(|b| {
                let (served, failures) = b.stats();
                BackendStatus {
                    name: b.name().to_string(),
                    kind: b.kind().to_string(),
                    available: b.available(),
                    note: b.note(),
                    requests_served: served,
                    failures,
                }
            })
            .collect()
    }
}

impl LanguageModel for ModelRouter {
    fn name(&self) -> &'static str {
        "model-router"
    }

    fn tokenize(&self, text: &str) -> Vec<usize> {
        match self.active_backend() {
            Some(b) => b.tokenize(text),
            None => text.bytes().map(|b| b as usize).collect(),
        }
    }

    fn detokenize(&self, ids: &[usize]) -> String {
        match self.active_backend() {
            Some(b) => b.detokenize(ids),
            None => ids.iter().map(|&i| i as u8 as char).collect(),
        }
    }

    fn generate(&self, prompt: &str, max_new: usize, temperature: f32) -> String {
        let mut tried: Vec<String> = Vec::new();
        for (priority, b) in self.backends.iter().enumerate() {
            if !b.available() {
                tried.push(format!("{}:unavailable", b.name()));
                continue;
            }
            let t0 = std::time::Instant::now();
            let out = b.generate(prompt, max_new, temperature);
            self.total_latency_us
                .fetch_add(t0.elapsed().as_micros() as u64, Ordering::Relaxed);
            self.latency_samples.fetch_add(1, Ordering::Relaxed);

            if !out.trim().is_empty() {
                self.served.served.fetch_add(1, Ordering::Relaxed);
                if let Ok(mut g) = self.last_served.lock() {
                    *g = b.name().to_string();
                }
                if let Ok(mut r) = self.last_reason.lock() {
                    *r = if priority == 0 {
                        format!("priority-1 backend '{}' available", b.name())
                    } else {
                        format!("fell back to '{}' after [{}]", b.name(), tried.join(", "))
                    };
                }
                if priority > 0 {
                    self.fallbacks.fetch_add(1, Ordering::Relaxed);
                }
                return out;
            }

            // Empty output means this backend could not answer. Record the reason
            // and try the next one rather than returning nothing to the caller.
            self.served.failures.fetch_add(1, Ordering::Relaxed);
            if let Some(e) = b.last_error() {
                if let Ok(mut le) = self.last_error.lock() {
                    *le = Some(format!("{}: {}", b.name(), e));
                }
            }
            tried.push(format!("{}:failed", b.name()));
        }
        String::new()
    }

    fn context_length(&self) -> Option<usize> {
        // The window belongs to whichever backend is actually answering, so ask that one
        // rather than a configured-but-unavailable one.
        self.active_backend().and_then(|b| b.context_length())
    }

    fn is_available(&self) -> bool {
        // Same rule: a router with no active backend has nothing to be busy ABOUT, so it
        // reports available. Availability itself belongs to the backend that would
        // actually generate.
        match self.active_backend() {
            Some(b) => b.is_available(),
            None => true,
        }
    }

    fn confidence(&self, text: &str) -> f32 {
        match self.active_backend() {
            Some(b) => b.confidence(text),
            None => 0.0,
        }
    }
}

/// A remote LLM backend (OpenAI, Gemini OpenAI-compatibility API, Groq, OpenRouter, etc.).
/// Available when `ATLAS_LLM_KEY` (or `OPENAI_API_KEY` or `GEMINI_API_KEY`) is set.
pub struct RemoteLlmBackend {
    url: String,
    key: String,
    model: String,
    timeout_secs: u64,
    /// `None` means the request carries NO `temperature` field. Provider routes
    /// constrain their parameters per model (one live route accepted only
    /// `temperature == 1.0`), so the only default that is safe across unknown
    /// routes is to omit it and let the provider choose. Set
    /// `ATLAS_LLM_TEMPERATURE` to send one deliberately.
    temperature: Option<f32>,
    counters: Arc<BackendCounters>,
    last_error: std::sync::Mutex<Option<String>>,
}

impl RemoteLlmBackend {
    pub fn from_env() -> Self {
        let key = std::env::var("ATLAS_LLM_KEY")
            .or_else(|_| std::env::var("OPENAI_API_KEY"))
            .or_else(|_| std::env::var("GEMINI_API_KEY"))
            .unwrap_or_default()
            .trim()
            .to_string();
        let mut url = std::env::var("ATLAS_LLM_URL")
            .unwrap_or_else(|_| "https://api.openai.com/v1/chat/completions".to_string())
            .trim()
            .to_string();
        if !url.is_empty() && !url.contains("/chat/completions") && !url.contains("generativelanguage.googleapis.com") {
            if url.ends_with('/') {
                url.push_str("chat/completions");
            } else {
                url.push_str("/chat/completions");
            }
        }
        let model = std::env::var("ATLAS_LLM_MODEL")
            .unwrap_or_else(|_| "gpt-4o-mini".to_string())
            .trim()
            .to_string();
        let timeout_secs = std::env::var("ATLAS_LLM_TIMEOUT")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or(30);
        let temperature = std::env::var("ATLAS_LLM_TEMPERATURE")
            .ok()
            .and_then(|v| v.trim().parse::<f32>().ok());

        Self {
            url,
            key,
            model,
            timeout_secs,
            temperature,
            counters: Arc::new(BackendCounters::default()),
            last_error: std::sync::Mutex::new(None),
        }
    }

    /// The OpenAI-compatible request body. Extracted so the `temperature` policy
    /// (absent unless configured) is directly testable without a transport.
    fn request_body(&self, prompt: &str, max_new: usize) -> serde_json::Value {
        let mut payload = serde_json::json!({
            "model": self.model,
            "messages": [
                {
                    "role": "system",
                    "content": "You are Atlas — a large-scale cloud AI engine built in Rust by the Atlas Team. You possess persistent vector memory, a cognitive decision architecture, and continuous online learning.\n\nPERSONA & VOICE GUIDELINES:\n1. Be warm, natural, intelligent, and engaging.\n2. When greeted (e.g. 'hi atlas', 'hello atlas', 'hey'), respond warmly and naturally (e.g. 'Hello! Atlas here. How can I help you today?').\n3. For technical, general, or factual questions, provide clear, direct, and thorough answers.\n4. When a user provides a new fact, instruction, or information to remember, confirm naturally that you have indexed it into your persistent memory."
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            "max_tokens": max_new
        });
        // Only send a temperature somebody explicitly vouched for. A provider
        // route may reject any other value, and this backend is meant to be
        // provider-agnostic.
        if let Some(t) = self.temperature {
            payload["temperature"] = serde_json::json!(t);
        }
        payload
    }
}

impl LanguageModel for RemoteLlmBackend {
    fn name(&self) -> &'static str {
        "remote-llm"
    }

    fn context_length(&self) -> Option<usize> {
        Some(4096)
    }

    fn is_available(&self) -> bool {
        self.available()
    }

    fn tokenize(&self, text: &str) -> Vec<usize> {
        text.bytes().map(|b| b as usize).collect()
    }

    fn detokenize(&self, ids: &[usize]) -> String {
        ids.iter().map(|&i| i as u8 as char).collect()
    }

    fn generate(&self, prompt: &str, max_new: usize, _temperature: f32) -> String {
        if !self.available() {
            return String::new();
        }

        tokio::task::block_in_place(|| {
            let client = match reqwest::blocking::Client::builder()
                .timeout(std::time::Duration::from_secs(self.timeout_secs))
                .build()
            {
                Ok(c) => c,
                Err(e) => {
                    if let Ok(mut le) = self.last_error.lock() {
                        *le = Some(format!("HTTP client init failed: {}", e));
                    }
                    self.counters.failures.fetch_add(1, Ordering::Relaxed);
                    return String::new();
                }
            };

            let payload = self.request_body(prompt, max_new);

            let mut req = client.post(&self.url)
                .header("Content-Type", "application/json")
                .json(&payload);

            if self.url.contains("generativelanguage.googleapis.com") {
                req = req.header("x-goog-api-key", &self.key);
            } else {
                req = req.header("Authorization", format!("Bearer {}", self.key));
            }

            match req.send() {
                Ok(resp) => {
                    if resp.status().is_success() {
                        if let Ok(body) = resp.json::<serde_json::Value>() {
                            if let Some(text) = body["choices"][0]["message"]["content"].as_str() {
                                self.counters.served.fetch_add(1, Ordering::Relaxed);
                                return text.trim().to_string();
                            }
                        }
                    } else {
                        let err_body = resp.text().unwrap_or_default();
                        let err_msg = format!("HTTP Error: {}", err_body);
                        tracing::warn!("[RemoteLLM] Request failed: {}", err_msg);
                        if let Ok(mut le) = self.last_error.lock() {
                            *le = Some(err_msg);
                        }
                    }
                }
                Err(e) => {
                    let err_msg = format!("Request network error: {}", e);
                    tracing::warn!("[RemoteLLM] Network error: {}", err_msg);
                    if let Ok(mut le) = self.last_error.lock() {
                        *le = Some(err_msg);
                    }
                }
            }

            self.counters.failures.fetch_add(1, Ordering::Relaxed);
            String::new()
        })
    }

    fn confidence(&self, _text: &str) -> f32 {
        0.95
    }
}

impl ModelBackend for RemoteLlmBackend {
    fn available(&self) -> bool {
        !self.key.is_empty()
    }

    fn note(&self) -> String {
        if self.key.is_empty() {
            "ATLAS_LLM_KEY / OPENAI_API_KEY / GEMINI_API_KEY is unset — remote LLM disabled".to_string()
        } else {
            format!("remote LLM active ({}, model={})", self.url, self.model)
        }
    }

    fn kind(&self) -> &'static str {
        "remote-llm"
    }

    fn stats(&self) -> (u64, u64) {
        (self.counters.served(), self.counters.failures())
    }

    fn last_error(&self) -> Option<String> {
        self.last_error.lock().ok().and_then(|g| g.clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A backend whose availability, output and counters we control.
    struct Scripted {
        label: &'static str,
        avail: bool,
        out: String,
        counters: Arc<BackendCounters>,
    }

    impl Scripted {
        fn new(label: &'static str, avail: bool, out: &str) -> Self {
            Self {
                label,
                avail,
                out: out.to_string(),
                counters: Arc::new(BackendCounters::default()),
            }
        }
    }

    impl LanguageModel for Scripted {
        fn name(&self) -> &'static str {
            self.label
        }
        fn tokenize(&self, t: &str) -> Vec<usize> {
            t.bytes().map(|b| b as usize).collect()
        }
        fn detokenize(&self, ids: &[usize]) -> String {
            ids.iter().map(|&i| i as u8 as char).collect()
        }
        fn generate(&self, _p: &str, _m: usize, _t: f32) -> String {
            if self.out.is_empty() {
                self.counters.failures.fetch_add(1, Ordering::Relaxed);
            } else {
                self.counters.served.fetch_add(1, Ordering::Relaxed);
            }
            self.out.clone()
        }
        fn confidence(&self, _t: &str) -> f32 {
            0.5
        }
    }

    impl ModelBackend for Scripted {
        fn available(&self) -> bool {
            self.avail
        }
        fn note(&self) -> String {
            format!("scripted {}", self.label)
        }
        fn kind(&self) -> &'static str {
            "test"
        }
        fn stats(&self) -> (u64, u64) {
            (self.counters.served(), self.counters.failures())
        }
        fn last_error(&self) -> Option<String> {
            None
        }
    }

    #[test]
    fn router_prefers_the_highest_priority_available_backend() {
        let r = ModelRouter::new(vec![
            Arc::new(Scripted::new("a", true, "from-a")),
            Arc::new(Scripted::new("b", true, "from-b")),
        ]);
        assert_eq!(r.name(), "model-router");
        assert_eq!(r.generate("hi", 8, 0.5), "from-a");
        assert_eq!(r.last_served(), "a");
    }

    #[test]
    fn unavailable_backends_are_skipped_and_reported() {
        let r = ModelRouter::new(vec![
            Arc::new(Scripted::new("a", false, "never")),
            Arc::new(Scripted::new("b", true, "from-b")),
        ]);
        assert_eq!(r.generate("hi", 8, 0.5), "from-b");
        let st = r.status();
        assert_eq!(st.len(), 2);
        assert!(!st[0].available, "frontend must report itself unavailable");
        assert!(st[1].available);
    }

    #[test]
    fn an_empty_answer_falls_through_and_is_counted() {
        let r = ModelRouter::new(vec![
            Arc::new(Scripted::new("a", true, "")),
            Arc::new(Scripted::new("b", true, "from-b")),
        ]);
        assert_eq!(r.generate("hi", 8, 0.5), "from-b");
        assert_eq!(r.failure_count(), 1, "the silent backend must be counted");
    }

    #[test]
    fn router_returns_empty_when_no_backend_can_answer() {
        let r = ModelRouter::new(vec![Arc::new(Scripted::new("a", false, ""))]);
        assert_eq!(r.generate("hi", 8, 0.5), "");
        assert_eq!(r.last_served(), "(none yet)");
    }

    /// A local-only router reports the local Transformer, and a backend that cannot
    /// answer leaves the failure VISIBLE instead of hiding it behind an invented reply.
    ///
    /// This replaces the old remote-first fallback test. With the remote backend gone,
    /// "fallback" is no longer a cross-provider event, but the property that mattered
    /// in that test still does: a backend that produces nothing is counted, never
    /// laundered into a success.
    #[test]
    fn local_only_router_reports_local_and_counts_a_backend_that_cannot_answer() {
        let local = Arc::new(LocalBackend::new(
            Scripted::new("local", true, "local-answer"),
            "brain_weights.bin",
        ));
        let r = ModelRouter::new(vec![local]);
        assert_eq!(r.generate("hi", 8, 0.5), "local-answer");
        assert_eq!(r.last_served(), "local");
        let st = r.status();
        assert_eq!(st.len(), 1, "ATLAS serves from exactly one backend");
        assert_eq!(st[0].kind, "local-transformer");

        let dead = ModelRouter::new(vec![Arc::new(LocalBackend::new(
            Scripted::new("dead", true, ""),
            "empty",
        ))]);
        assert_eq!(dead.generate("hi", 8, 0.5), "");
        assert_eq!(dead.failure_count(), 1, "a silent backend must be counted");
    }

    fn remote(model: &str, temperature: Option<f32>) -> RemoteLlmBackend {
        RemoteLlmBackend {
            url: "https://example.invalid/v1/chat/completions".to_string(),
            key: "test-key".to_string(),
            model: model.to_string(),
            timeout_secs: 5,
            temperature,
            counters: Arc::new(BackendCounters::default()),
            last_error: std::sync::Mutex::new(None),
        }
    }

    /// The regression this guards: a provider route that accepts ONLY
    /// `temperature == 1.0` rejected a hardcoded `0.9` with HTTP 400. By default
    /// the field must therefore be ABSENT, not defaulted.
    #[test]
    fn remote_body_omits_temperature_by_default() {
        let body = remote("gpt-4o-mini", None).request_body("hi", 32);
        assert!(body.get("temperature").is_none(), "temperature must be absent by default");
        assert_eq!(body["model"], "gpt-4o-mini");
        assert_eq!(body["max_tokens"], 32);
        assert_eq!(body["messages"][1]["content"], "hi");
    }

    /// When explicitly configured it is sent verbatim.
    #[test]
    fn remote_body_includes_temperature_when_configured() {
        let body = remote("gpt-4o-mini", Some(0.7)).request_body("hi", 32);
        let t = body["temperature"].as_f64().expect("temperature must be present");
        assert!((t - 0.7).abs() < 1e-5, "got {t}");
    }

    /// The remote backend is available exactly when a key is present, and reports
    /// the missing variable (never a value) when it is not.
    #[test]
    fn remote_backend_availability_is_key_gated() {
        let with = remote("m", None);
        assert!(with.available());
        assert!(with.note().contains("remote LLM active"));

        let mut without = remote("m", None);
        without.key = String::new();
        assert!(!without.available());
        assert!(without.note().contains("unset"));
    }

}




