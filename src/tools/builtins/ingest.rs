// src/tools/builtins/ingest.rs
// Ingestion as a TOOL: turn a live source into memory as an explicit action.
//
// WHY THIS IS A TOOL AND NOT A PRIVATE METHOD
// ------------------------------------------
// RSS ingestion used to be a private method reachable only from a hardcoded
// 30-minute background loop inside the storage layer. That had two costs:
//
//   1. The cognitive loop could not CHOOSE to read a feed — the agent had no
//      `Decision::CallTool` for something the system was already doing.
//   2. The cadence and the feed list were policy baked into an infrastructure
//      type, where the agency layer could not see or change them.
//
// As a Tool it is selectable by the model, listed by `/tools`, and testable on its
// own. Deciding WHEN to ingest is the scheduler's job (agency); performing the
// ingest is this tool's job.

use std::sync::Arc;

use futures::future::BoxFuture;

use crate::human_brain::HumanBrainEngine;
use crate::tools::tool::{Tool, ToolContext, ToolError, ToolInput, ToolOutput, ToolResult};

pub struct RssIngestTool {
    engine: Arc<HumanBrainEngine>,
}

impl RssIngestTool {
    pub fn new(engine: Arc<HumanBrainEngine>) -> Self {
        Self { engine }
    }
}

impl Tool for RssIngestTool {
    fn name(&self) -> &'static str {
        "rss_ingest"
    }

    fn description(&self) -> &'static str {
        "Fetch an RSS/Atom feed and store its items into ATLAS long-term memory."
    }

    fn schema(&self) -> serde_json::Value {
        serde_json::json!({
            "type": "object",
            "properties": {
                "url": {"type": "string", "description": "RSS/Atom feed URL (http or https)"}
            },
            "required": ["url"]
        })
    }

    fn execute<'a>(&'a self, input: ToolInput, ctx: &'a ToolContext) -> BoxFuture<'a, ToolResult> {
        Box::pin(async move {
            let url = input.require_str("url")?.to_string();
            if !url.starts_with("http") {
                // Not retryable: a malformed URL will stay malformed.
                return Err(ToolError::fatal("url must start with http:// or https://"));
            }
            if !ctx.allow_net {
                return Err(ToolError::new("network access is disabled in this context"));
            }
            // `learn_from_rss` reports rows actually written, so this count is a
            // measurement rather than an assumption.
            let ingested = self
                .engine
                .learn_from_rss(&url)
                .await
                .map_err(ToolError::new)?;
            Ok(ToolOutput::Json(serde_json::json!({
                "url": url,
                "items_ingested": ingested,
            })))
        })
    }
}
