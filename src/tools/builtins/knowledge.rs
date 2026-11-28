// src/tools/builtins/knowledge.rs
// knowledge_search — query ATLAS's ingested corpus (BM25) as an explicit
// action. The cognitive loop can choose to look something up in what it has
// read, the same way it searches its own memory.

use std::sync::Arc;

use futures::future::BoxFuture;
use tokio::sync::RwLock;

use crate::knowledge::KnowledgeIndex;
use crate::tools::tool::{Tool, ToolContext, ToolInput, ToolOutput, ToolResult};

pub struct KnowledgeSearchTool {
    index: Arc<RwLock<KnowledgeIndex>>,
}

impl KnowledgeSearchTool {
    pub fn new(index: Arc<RwLock<KnowledgeIndex>>) -> Self {
        Self { index }
    }
}

impl Tool for KnowledgeSearchTool {
    fn name(&self) -> &'static str {
        "knowledge_search"
    }

    fn description(&self) -> &'static str {
        "Search ATLAS's ingested knowledge corpus (documents, notes, JSONL) with BM25."
    }

    fn schema(&self) -> serde_json::Value {
        serde_json::json!({
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "k": {"type": "integer", "default": 5, "minimum": 1, "maximum": 50}
            },
            "required": ["query"]
        })
    }

    fn execute<'a>(&'a self, input: ToolInput, _ctx: &'a ToolContext) -> BoxFuture<'a, ToolResult> {
        Box::pin(async move {
            let query = input.require_str("query")?.to_string();
            let k = input.usize_or("k", 5).clamp(1, 50);
            let idx = self.index.read().await;
            let hits = idx.search(&query, k);
            Ok(ToolOutput::Json(serde_json::json!({
                "query": query,
                "count": hits.len(),
                "hits": hits,
            })))
        })
    }
}
