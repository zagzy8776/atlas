// src/tools/mod.rs
// The Tool layer.
//
// ATLAS BRAIN → DECISION → { web_search, open_url, read_file, write_file,
// run_code, calculator, database_query, memory_read, memory_write, ... }
//
// The learned model decides *when* and *why* a tool is useful; the tool performs
// the operation and hands the result back to the cognitive loop. This is the
// same model/runtime split used by production assistants.

use std::sync::Arc;

pub mod builtins;
pub mod decision;
pub mod registry;
pub mod tool;

#[allow(unused_imports)]
pub use decision::{infer_from_text, Decision};
#[allow(unused_imports)]
pub use registry::ToolRegistry;
#[allow(unused_imports)]
pub use tool::{Tool, ToolContext, ToolError, ToolInput, ToolOutput, ToolResult};

use crate::human_brain::HumanBrainEngine;
use crate::knowledge::KnowledgeIndex;
use crate::memory::semantic::PgVectorStore;

/// Build the default registry with every built-in capability wired to the live
/// engine + semantic store. Called once at startup.
pub fn build_default_registry(
    engine: Arc<HumanBrainEngine>,
    semantic: Option<Arc<PgVectorStore>>,
    knowledge: Option<Arc<tokio::sync::RwLock<KnowledgeIndex>>>,
) -> ToolRegistry {
    let mut reg = ToolRegistry::new();
    reg.register(builtins::WebSearchTool::new())
        .register(builtins::OpenUrlTool::new())
        .register(builtins::ReadFileTool)
        .register(builtins::WriteFileTool)
        .register(builtins::ListDirTool)
        .register(builtins::CalculatorTool)
        .register(builtins::RunCodeTool)
        // Ingestion as a first-class action: the cognitive loop can now CHOOSE to
        // read a feed, instead of the capability being unreachable from a model
        // decision. (Policy — which feeds, how often — lives in the agency layer.)
        .register(builtins::RssIngestTool::new(engine.clone()))
        .register(builtins::DatabaseQueryTool::new(engine));
    if let Some(store) = semantic {
        reg.register(builtins::MemoryWriteTool::new(store.clone()))
            .register(builtins::MemorySearchTool::new(store));
    }
    if let Some(index) = knowledge {
        reg.register(builtins::KnowledgeSearchTool::new(index));
    }
    reg
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tools::tool::{ToolContext, ToolInput, ToolOutput};

    fn ctx() -> ToolContext {
        ToolContext::new(std::env::temp_dir())
    }

    fn registry() -> ToolRegistry {
        let mut reg = ToolRegistry::new();
        reg.register(builtins::CalculatorTool)
            .register(builtins::WriteFileTool)
            .register(builtins::ReadFileTool)
            .register(builtins::ListDirTool);
        reg
    }

    #[test]
    fn registry_reports_names_and_descriptions() {
        let reg = registry();
        assert_eq!(reg.len(), 4);
        assert!(reg.contains("calculator"));
        assert!(!reg.contains("nope"));
        let d = reg.describe();
        assert_eq!(d.len(), 4);
        assert!(d.iter().all(|t| t.get("schema").is_some()));
    }

    #[tokio::test]
    async fn calculator_evaluates_precedence_and_parens() {
        let reg = registry();
        let c = ctx();
        let out = reg
            .execute("calculator", serde_json::json!({"expression": "(2 + 3) * 4 ^ 2"}), &c)
            .await
            .unwrap();
        match out {
            ToolOutput::Json(v) => assert_eq!(v["value"].as_f64().unwrap(), 80.0),
            other => panic!("unexpected {other:?}"),
        }
    }

    #[tokio::test]
    async fn calculator_rejects_division_by_zero() {
        let reg = registry();
        let c = ctx();
        let err = reg
            .execute("calculator", serde_json::json!({"expression": "1/0"}), &c)
            .await
            .unwrap_err();
        assert!(err.message.contains("zero"));
    }

    #[tokio::test]
    async fn unknown_tool_is_recoverable_error() {
        let reg = registry();
        let err = reg.execute("does_not_exist", serde_json::json!({}), &ctx()).await.unwrap_err();
        assert!(err.recoverable);
    }

    #[tokio::test]
    async fn fs_write_then_read_roundtrips() {
        let reg = registry();
        let c = ctx();
        let name = format!("atlas_tool_rw_{}.txt", std::process::id());
        reg.execute("write_file", serde_json::json!({"path": name, "content": "hello atlas"}), &c)
            .await
            .unwrap();
        let out = reg.execute("read_file", serde_json::json!({"path": name}), &c).await.unwrap();
        match out {
            ToolOutput::Json(v) => assert_eq!(v["content"].as_str().unwrap(), "hello atlas"),
            other => panic!("unexpected {other:?}"),
        }
        let _ = std::fs::remove_file(c.resolve(&name));
    }

    #[test]
    fn tool_input_requires_strings() {
        let input = ToolInput::new(serde_json::json!({"q": "hello"}));
        assert_eq!(input.require_str("q").unwrap(), "hello");
        assert!(input.require_str("missing").is_err());
        assert_eq!(input.usize_or("n", 7), 7);
    }

    #[test]
    fn context_resolves_relative_against_root_and_keeps_absolute() {
        let c = ToolContext::new("C:\\root");
        assert_eq!(c.resolve("a.txt"), std::path::PathBuf::from("C:\\root").join("a.txt"));
        let abs = if cfg!(windows) { "D:\\x\\y.txt" } else { "/x/y.txt" };
        assert_eq!(c.resolve(abs), std::path::PathBuf::from(abs));
    }

    #[test]
    fn decision_round_trips_json() {
        let raw = r#"{"type":"call_tool","tool":"web_search","args":{"query":"rust"},"reason":"need info"}"#;
        let d = Decision::from_json_str(raw).unwrap();
        assert_eq!(d.kind(), "call_tool");
        match d {
            Decision::CallTool { tool, reason, .. } => {
                assert_eq!(tool, "web_search");
                assert_eq!(reason, "need info");
            }
            other => panic!("unexpected {other:?}"),
        }
        let respond: Decision = serde_json::from_str(r#"{"type":"respond","content":"hi"}"#).unwrap();
        assert_eq!(respond.kind(), "respond");
    }
}
