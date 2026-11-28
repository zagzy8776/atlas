// src/tools/tool.rs
// The Tool abstraction — the seam that lets ATLAS *do* things (browse, read,
// write, compute, query) without baking those abilities into the neural net.
//
// The model decides WHEN/WHY a tool is useful; the tool performs the operation.
// This mirrors how production assistants separate "learned model" from
// "surrounding runtime".
//
// ZERO-RESTRICTION: no tool here refuses, filters, or value-judges. Paths may be
// absolute (no sandbox) and the network guard lives only in `is_safe_url`
// (disabled by default, see main.rs).

use std::path::PathBuf;

use futures::future::BoxFuture;

/// Arguments passed to a tool. Untyped JSON so the model can propose any shape;
/// each tool validates against its own `schema()`.
#[derive(Debug, Clone)]
pub struct ToolInput {
    pub args: serde_json::Value,
}

impl ToolInput {
    pub fn new(args: serde_json::Value) -> Self {
        Self { args }
    }

    /// Parse a tool call from a raw JSON string.
    pub fn from_json_str(s: &str) -> Result<Self, ToolError> {
        let v: serde_json::Value = serde_json::from_str(s)
            .map_err(|e| ToolError::new(format!("invalid JSON args: {e}")))?;
        Ok(Self { args: v })
    }

    pub fn get(&self, key: &str) -> Option<&serde_json::Value> {
        self.args.get(key)
    }

    /// A required string argument.
    pub fn require_str(&self, key: &str) -> Result<&str, ToolError> {
        self.args
            .get(key)
            .and_then(|v| v.as_str())
            .ok_or_else(|| ToolError::new(format!("missing required string arg `{key}`")))
    }

    pub fn opt_str(&self, key: &str) -> Option<&str> {
        self.args.get(key).and_then(|v| v.as_str())
    }

    pub fn usize_or(&self, key: &str, default: usize) -> usize {
        self.args
            .get(key)
            .and_then(|v| v.as_u64())
            .map(|n| n as usize)
            .unwrap_or(default)
    }

    pub fn bool_or(&self, key: &str, default: bool) -> bool {
        self.args.get(key).and_then(|v| v.as_bool()).unwrap_or(default)
    }
}

/// Result of a successful tool run.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ToolOutput {
    Text(String),
    Json(serde_json::Value),
    Bytes { len: usize, note: String },
}

impl ToolOutput {
    pub fn text(s: impl Into<String>) -> Self {
        ToolOutput::Text(s.into())
    }

    /// Flatten to a string for feeding back into the model's context.
    pub fn as_text(&self) -> String {
        match self {
            ToolOutput::Text(t) => t.clone(),
            ToolOutput::Json(v) => serde_json::to_string_pretty(v).unwrap_or_default(),
            ToolOutput::Bytes { len, note } => format!("[{len} bytes] {note}"),
        }
    }
}

/// A tool failure. `recoverable` tells the cognitive loop whether retrying or
/// replanning is worthwhile (transient HTTP = yes; bad args = no).
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct ToolError {
    pub message: String,
    pub recoverable: bool,
}

impl ToolError {
    pub fn new(message: impl Into<String>) -> Self {
        Self { message: message.into(), recoverable: true }
    }

    pub fn fatal(message: impl Into<String>) -> Self {
        Self { message: message.into(), recoverable: false }
    }
}

impl std::fmt::Display for ToolError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.message)
    }
}

impl std::error::Error for ToolError {}

pub type ToolResult = Result<ToolOutput, ToolError>;

/// Execution context injected into every tool call — the runtime's handles.
#[derive(Clone)]
pub struct ToolContext {
    /// Base directory for relative paths in read_file/write_file/list_dir.
    /// Absolute paths are used verbatim (no sandbox).
    pub root: PathBuf,
    /// Whether network tools may run. Defaults to true (unrestricted).
    pub allow_net: bool,
    /// Default Postgres URL for `database_query` (falls back to NEON_DB_1).
    pub db_url: Option<String>,
}

impl ToolContext {
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self { root: root.into(), allow_net: true, db_url: None }
    }

    /// Resolve a user path against `root`. Relative paths join the root;
    /// absolute paths are honored as-is (zero-restriction).
    pub fn resolve(&self, path: &str) -> PathBuf {
        let p = PathBuf::from(path);
        if p.is_absolute() {
            p
        } else {
            self.root.join(p)
        }
    }
}

/// A capability ATLAS can invoke. Implementations are `Send + Sync` and return a
/// boxed future so the trait stays object-safe without an extra async-trait dep.
pub trait Tool: Send + Sync {
    /// Stable identifier used in `Decision::CallTool { tool }`.
    fn name(&self) -> &'static str;

    /// One-line description shown to the model / `/tools`.
    fn description(&self) -> &'static str;

    /// JSON-Schema describing accepted arguments.
    fn schema(&self) -> serde_json::Value;

    /// Run the tool. The returned future borrows `self` and `ctx` for `'a`.
    fn execute<'a>(
        &'a self,
        input: ToolInput,
        ctx: &'a ToolContext,
    ) -> BoxFuture<'a, ToolResult>;
}
