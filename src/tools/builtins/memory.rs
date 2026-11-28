// src/tools/builtins/memory.rs
// Memory tools: let ATLAS read from and write to its own long-term memory as an
// explicit action ("I need to remember this" → memory_write).

use std::sync::Arc;

use futures::future::BoxFuture;

use crate::memory::semantic::PgVectorStore;
use crate::memory::{MemoryKind, MemoryRecord};
use crate::tools::tool::{Tool, ToolContext, ToolError, ToolInput, ToolOutput, ToolResult};

fn now_unix() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

// ── memory_write ─────────────────────────────────────────────────────────────

pub struct MemoryWriteTool {
    store: Arc<PgVectorStore>,
}

impl MemoryWriteTool {
    pub fn new(store: Arc<PgVectorStore>) -> Self {
        Self { store }
    }
}

impl Tool for MemoryWriteTool {
    fn name(&self) -> &'static str {
        "memory_write"
    }

    fn description(&self) -> &'static str {
        "Persist a fact/experience into ATLAS long-term memory (semantic/episodic/procedural)."
    }

    fn schema(&self) -> serde_json::Value {
        serde_json::json!({
            "type": "object",
            "properties": {
                "key": {"type": "string", "description": "short identifier / title"},
                "value": {"type": "string", "description": "the content to remember"},
                "kind": {"type": "string", "enum": ["episodic", "semantic", "procedural"], "default": "semantic"}
            },
            "required": ["key", "value"]
        })
    }

    fn execute<'a>(&'a self, input: ToolInput, _ctx: &'a ToolContext) -> BoxFuture<'a, ToolResult> {
        Box::pin(async move {
            let key = input.require_str("key")?.to_string();
            let value = input.require_str("value")?.to_string();
            let kind = input
                .opt_str("kind")
                .and_then(MemoryKind::parse)
                .unwrap_or(MemoryKind::Semantic);
            if !kind.is_long_term() {
                return Err(ToolError::new("working memory is never persisted"));
            }
            let record = MemoryRecord {
                kind,
                key,
                value,
                score: 1.0,
                timestamp: now_unix(),
            };
            let stored = self.store.store_kind(kind, &record).await;
            Ok(ToolOutput::Json(serde_json::json!({
                "stored": stored,
                "kind": kind.as_str(),
            })))
        })
    }
}

// ── memory_search ────────────────────────────────────────────────────────────

pub struct MemorySearchTool {
    store: Arc<PgVectorStore>,
}

impl MemorySearchTool {
    pub fn new(store: Arc<PgVectorStore>) -> Self {
        Self { store }
    }
}

impl Tool for MemorySearchTool {
    fn name(&self) -> &'static str {
        "memory_search"
    }

    fn description(&self) -> &'static str {
        "Search ATLAS long-term memory (pgvector ANN) across a chosen layer."
    }

    fn schema(&self) -> serde_json::Value {
        serde_json::json!({
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "kind": {"type": "string", "enum": ["episodic", "semantic", "procedural"], "default": "semantic"},
                "limit": {"type": "integer", "default": 6, "minimum": 1, "maximum": 1000}
            },
            "required": ["query"]
        })
    }

    fn execute<'a>(&'a self, input: ToolInput, _ctx: &'a ToolContext) -> BoxFuture<'a, ToolResult> {
        Box::pin(async move {
            let query = input.require_str("query")?.to_string();
            let kind = input
                .opt_str("kind")
                .and_then(MemoryKind::parse)
                .unwrap_or(MemoryKind::Semantic);
            let limit = input.usize_or("limit", 6).clamp(1, 1000);
            let (hits, ann_used) = self.store.search_diagnostics(&query, kind, limit).await;
            Ok(ToolOutput::Json(serde_json::json!({
                "query": query,
                "kind": kind.as_str(),
                "ann_used": ann_used,
                "count": hits.len(),
                "hits": hits,
            })))
        })
    }
}
