// src/tools/builtins/fs.rs
// Filesystem tools: read_file, write_file, list_dir.
//
// ZERO-RESTRICTION: absolute paths are honored anywhere on disk (no sandbox).
// Relative paths resolve against `ToolContext::root`.

use futures::future::BoxFuture;

use crate::tools::tool::{Tool, ToolContext, ToolError, ToolInput, ToolOutput, ToolResult};

// ── read_file ────────────────────────────────────────────────────────────────

pub struct ReadFileTool;

impl Tool for ReadFileTool {
    fn name(&self) -> &'static str {
        "read_file"
    }

    fn description(&self) -> &'static str {
        "Read a text file from disk. Returns its contents (optionally truncated)."
    }

    fn schema(&self) -> serde_json::Value {
        serde_json::json!({
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "max_bytes": {"type": "integer", "default": 65536, "minimum": 1}
            },
            "required": ["path"]
        })
    }

    fn execute<'a>(&'a self, input: ToolInput, ctx: &'a ToolContext) -> BoxFuture<'a, ToolResult> {
        Box::pin(async move {
            let path = ctx.resolve(input.require_str("path")?);
            let max = input.usize_or("max_bytes", 65536).max(1);
            let bytes = tokio::fs::read(&path)
                .await
                .map_err(|e| ToolError::new(format!("read {} failed: {e}", path.display())))?;
            let total = bytes.len();
            let slice = &bytes[..total.min(max)];
            let content = String::from_utf8_lossy(slice).to_string();
            Ok(ToolOutput::Json(serde_json::json!({
                "path": path.display().to_string(),
                "bytes": total,
                "truncated": total > max,
                "content": content,
            })))
        })
    }
}

// ── write_file ───────────────────────────────────────────────────────────────

pub struct WriteFileTool;

impl Tool for WriteFileTool {
    fn name(&self) -> &'static str {
        "write_file"
    }

    fn description(&self) -> &'static str {
        "Write text to a file (creates parent dirs). Set append=true to add."
    }

    fn schema(&self) -> serde_json::Value {
        serde_json::json!({
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "content": {"type": "string"},
                "append": {"type": "boolean", "default": false}
            },
            "required": ["path", "content"]
        })
    }

    fn execute<'a>(&'a self, input: ToolInput, ctx: &'a ToolContext) -> BoxFuture<'a, ToolResult> {
        Box::pin(async move {
            let path = ctx.resolve(input.require_str("path")?);
            let content = input.require_str("content")?.to_string();
            let append = input.bool_or("append", false);
            if let Some(parent) = path.parent() {
                if !parent.as_os_str().is_empty() {
                    tokio::fs::create_dir_all(parent)
                        .await
                        .map_err(|e| ToolError::new(format!("mkdir {} failed: {e}", parent.display())))?;
                }
            }
            if append {
                use tokio::io::AsyncWriteExt;
                let mut f = tokio::fs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(&path)
                    .await
                    .map_err(|e| ToolError::new(format!("open {} failed: {e}", path.display())))?;
                f.write_all(content.as_bytes())
                    .await
                    .map_err(|e| ToolError::new(format!("append failed: {e}")))?;
            } else {
                tokio::fs::write(&path, content.as_bytes())
                    .await
                    .map_err(|e| ToolError::new(format!("write {} failed: {e}", path.display())))?;
            }
            Ok(ToolOutput::Json(serde_json::json!({
                "path": path.display().to_string(),
                "bytes_written": content.len(),
                "append": append,
            })))
        })
    }
}

// ── list_dir ─────────────────────────────────────────────────────────────────

pub struct ListDirTool;

impl Tool for ListDirTool {
    fn name(&self) -> &'static str {
        "list_dir"
    }

    fn description(&self) -> &'static str {
        "List entries in a directory (name, kind, size)."
    }

    fn schema(&self) -> serde_json::Value {
        serde_json::json!({
            "type": "object",
            "properties": {"path": {"type": "string", "default": "."}},
            "required": []
        })
    }

    fn execute<'a>(&'a self, input: ToolInput, ctx: &'a ToolContext) -> BoxFuture<'a, ToolResult> {
        Box::pin(async move {
            let path = ctx.resolve(input.opt_str("path").unwrap_or("."));
            let mut rd = tokio::fs::read_dir(&path)
                .await
                .map_err(|e| ToolError::new(format!("read_dir {} failed: {e}", path.display())))?;
            let mut entries = Vec::new();
            while let Ok(Some(entry)) = rd.next_entry().await {
                let md = entry.metadata().await.ok();
                entries.push(serde_json::json!({
                    "name": entry.file_name().to_string_lossy(),
                    "is_dir": md.as_ref().map(|m| m.is_dir()).unwrap_or(false),
                    "size": md.as_ref().map(|m| m.len()).unwrap_or(0),
                }));
            }
            entries.sort_by(|a, b| a["name"].as_str().cmp(&b["name"].as_str()));
            Ok(ToolOutput::Json(serde_json::json!({
                "path": path.display().to_string(),
                "count": entries.len(),
                "entries": entries,
            })))
        })
    }
}
