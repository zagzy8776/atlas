// src/tools/builtins/data.rs
// Database tool: run SQL against ATLAS's own Neon shards.
//
// Reuses the existing shard pool (`HumanBrainEngine::shards`) so no new
// connections are created. Unrestricted: whatever SQL the model writes is sent.

use std::sync::Arc;

use futures::future::BoxFuture;

use crate::human_brain::HumanBrainEngine;
use crate::tools::tool::{Tool, ToolContext, ToolError, ToolInput, ToolOutput, ToolResult};

/// Best-effort conversion of a Postgres cell to JSON by trying common types.
fn cell_to_json(row: &tokio_postgres::Row, i: usize) -> serde_json::Value {
    use serde_json::Value;
    macro_rules! try_ty {
        ($t:ty) => {
            if let Ok(v) = row.try_get::<_, Option<$t>>(i) {
                return match v {
                    Some(x) => serde_json::json!(x),
                    None => Value::Null,
                };
            }
        };
    }
    try_ty!(String);
    try_ty!(i64);
    try_ty!(i32);
    try_ty!(f64);
    try_ty!(f32);
    try_ty!(bool);
    try_ty!(serde_json::Value);
    Value::Null
}

pub struct DatabaseQueryTool {
    engine: Arc<HumanBrainEngine>,
}

impl DatabaseQueryTool {
    pub fn new(engine: Arc<HumanBrainEngine>) -> Self {
        Self { engine }
    }
}

impl Tool for DatabaseQueryTool {
    fn name(&self) -> &'static str {
        "database_query"
    }

    fn description(&self) -> &'static str {
        "Run SQL against ATLAS's Postgres shards. Args: sql, optional shard index (0-based)."
    }

    fn schema(&self) -> serde_json::Value {
        serde_json::json!({
            "type": "object",
            "properties": {
                "sql": {"type": "string"},
                "shard": {"type": "integer", "default": 0, "minimum": 0}
            },
            "required": ["sql"]
        })
    }

    fn execute<'a>(&'a self, input: ToolInput, _ctx: &'a ToolContext) -> BoxFuture<'a, ToolResult> {
        Box::pin(async move {
            let sql = input.require_str("sql")?.to_string();
            let shard = input.usize_or("shard", 0);
            let Some(db) = self.engine.shards().get(shard) else {
                return Err(ToolError::new(format!("shard {shard} out of range (0..{})", self.engine.shard_count())));
            };
            let client = db
                .get_client()
                .await
                .map_err(|e| ToolError::new(format!("shard {shard} unavailable: {e}")))?;

            let rows = match client.query(sql.as_str(), &[]).await {
                Ok(r) => r,
                Err(e) => {
                    // Not a row-returning statement — execute it instead.
                    match client.execute(sql.as_str(), &[]).await {
                        Ok(n) => {
                            return Ok(ToolOutput::Json(serde_json::json!({
                                "shard": shard,
                                "rows_affected": n,
                                "rows": [],
                            })));
                        }
                        Err(_) => return Err(ToolError::new(format!("query failed: {e}"))),
                    }
                }
            };

            let columns: Vec<String> = rows
                .first()
                .map(|r| r.columns().iter().map(|c| c.name().to_string()).collect())
                .unwrap_or_default();

            let out_rows: Vec<serde_json::Value> = rows
                .iter()
                .map(|row| {
                    let mut obj = serde_json::Map::new();
                    for (i, name) in columns.iter().enumerate() {
                        obj.insert(name.clone(), cell_to_json(row, i));
                    }
                    serde_json::Value::Object(obj)
                })
                .collect();

            Ok(ToolOutput::Json(serde_json::json!({
                "shard": shard,
                "columns": columns,
                "row_count": out_rows.len(),
                "rows": out_rows,
            })))
        })
    }
}
