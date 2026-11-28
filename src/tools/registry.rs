// src/tools/registry.rs
// ToolRegistry — a name → Tool map plus a uniform, observable execute path.
//
// The registry is Clone (Arc-backed entries) so it can live in AppState and be
// handed to the cognitive loop without lifetime gymnastics.

use std::collections::BTreeMap;
use std::sync::Arc;

use crate::tools::tool::{Tool, ToolContext, ToolError, ToolInput, ToolResult};

#[derive(Clone, Default)]
pub struct ToolRegistry {
    tools: BTreeMap<String, Arc<dyn Tool>>,
}

impl ToolRegistry {
    pub fn new() -> Self {
        Self { tools: BTreeMap::new() }
    }

    /// Register a concrete tool, boxing it behind `Arc<dyn Tool>`.
    pub fn register<T: Tool + 'static>(&mut self, tool: T) -> &mut Self {
        self.tools.insert(tool.name().to_string(), Arc::new(tool));
        self
    }

    /// Register an already-shared tool.
    pub fn register_arc(&mut self, tool: Arc<dyn Tool>) -> &mut Self {
        self.tools.insert(tool.name().to_string(), tool);
        self
    }

    pub fn get(&self, name: &str) -> Option<Arc<dyn Tool>> {
        self.tools.get(name).cloned()
    }

    pub fn contains(&self, name: &str) -> bool {
        self.tools.contains_key(name)
    }

    /// All registered tool names, sorted (BTreeMap ordering).
    pub fn names(&self) -> Vec<String> {
        self.tools.keys().cloned().collect()
    }

    pub fn len(&self) -> usize {
        self.tools.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tools.is_empty()
    }

    /// Full descriptions (name/description/schema) — used by `/tools` and for
    /// prompt-injection so the model knows what it can call.
    pub fn describe(&self) -> Vec<serde_json::Value> {
        self.tools
            .values()
            .map(|t| {
                serde_json::json!({
                    "name": t.name(),
                    "description": t.description(),
                    "schema": t.schema(),
                })
            })
            .collect()
    }

    /// Execute a named tool with JSON args. Unknown names are a (recoverable)
    /// error so the loop can self-correct.
    pub async fn execute(
        &self,
        name: &str,
        args: serde_json::Value,
        ctx: &ToolContext,
    ) -> ToolResult {
        let tool = self
            .get(name)
            .ok_or_else(|| ToolError::new(format!("unknown tool `{name}`")))?;
        tool.execute(ToolInput::new(args), ctx).await
    }
}
