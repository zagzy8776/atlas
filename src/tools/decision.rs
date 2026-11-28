// src/tools/decision.rs
// The structured decision protocol: the model PROPOSES, the runtime DISPOSES.
//
// This is the heart of the agent architecture. Instead of forcing every
// capability into the weights, the model emits a `Decision` and the surrounding
// orchestration executes it, feeds the result back, and continues.

use serde::{Deserialize, Serialize};

/// One reasoning step's output.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Decision {
    /// Answer directly, no tool needed.
    Respond { content: String },

    /// Invoke a tool. `reason`/`expected_result` make the loop auditable and
    /// give the model a place to state intent before acting.
    CallTool {
        tool: String,
        #[serde(default)]
        args: serde_json::Value,
        #[serde(default)]
        reason: String,
        #[serde(default)]
        expected_result: Option<String>,
    },

    /// The model needs more information from the user before proceeding.
    AskClarification { question: String },

    /// Decompose a goal into steps (executed by the planner).
    CreatePlan {
        goal: String,
        #[serde(default)]
        steps: Vec<String>,
    },
}

impl Decision {
    /// Parse a decision from strict JSON (the preferred path when the model is
    /// JSON-capable).
    pub fn from_json_str(s: &str) -> Result<Self, String> {
        serde_json::from_str::<Decision>(s.trim()).map_err(|e| e.to_string())
    }

    /// A short human-readable label for logs / episodes.
    pub fn kind(&self) -> &'static str {
        match self {
            Decision::Respond { .. } => "respond",
            Decision::CallTool { .. } => "call_tool",
            Decision::AskClarification { .. } => "ask_clarification",
            Decision::CreatePlan { .. } => "create_plan",
        }
    }
}

// ── Heuristic intent → tool mapping ──────────────────────────────────────────
//
// A small pure-Rust Transformer cannot reliably emit strict JSON tool calls, so
// the runtime also accepts a natural-language intent. This is deliberately
// conservative: a tool fires only when the message *clearly* requests a
// capability AND that tool is registered. Everything else falls through to
// normal memory/generation, so behaviour is unchanged when no tools are set.

/// Slice the text after `needle` (case-insensitive), preserving original casing.
/// Returns None when the haystack contains non-ASCII (byte offsets could shift),
/// which safely means "no tool call detected".
fn slice_after<'a>(message: &'a str, needle: &str) -> Option<&'a str> {
    let lower = message.to_lowercase();
    let pos = lower.find(needle)?;
    if lower.len() != message.len() {
        return None;
    }
    Some(&message[pos + needle.len()..])
}

/// First URL-looking token in the text (http/https/www).
fn first_url(text: &str) -> Option<String> {
    for tok in text.split_whitespace() {
        let t = tok.trim_matches(|c: char| matches!(c, '(' | ')' | '[' | ']' | '"' | '\'' | ',' | ';' | '`'));
        let looks = t.starts_with("http://") || t.starts_with("https://") || t.starts_with("www.");
        if looks && t.contains('.') && !t.ends_with('.') {
            return Some(if t.starts_with("www.") { format!("https://{t}") } else { t.to_string() });
        }
    }
    None
}

/// Detect a bare arithmetic expression and return the cleaned expression.
fn arithmetic_expr(lower: &str) -> Option<String> {
    let mut s = lower.trim();
    for pre in [
        "calculate ", "compute ", "evaluate ", "solve ", "what is ", "what's ",
        "how much is ",
    ] {
        if let Some(rest) = s.strip_prefix(pre) {
            s = rest;
            break;
        }
    }
    let s = s.trim().trim_end_matches(['=', '?', '.', '!', ' ']);
    let allowed = !s.is_empty()
        && s.chars().all(|c| c.is_ascii_digit() || c.is_whitespace() || "+-*/%^().".contains(c));
    let has_digit = s.chars().any(|c| c.is_ascii_digit());
    let has_op = s.chars().any(|c| "+-*/%^".contains(c));
    if allowed && has_digit && has_op {
        Some(s.to_string())
    } else {
        None
    }
}

/// Return the text after the first matching keyword (case-insensitive), or None.
fn after_keyword(message: &str, keywords: &[&str]) -> Option<String> {
    for kw in keywords {
        if let Some(rest) = slice_after(message, kw) {
            let arg = rest
                .split(['\n', '\r'])
                .next()
                .unwrap_or(rest)
                .trim()
                .trim_matches(|c: char| matches!(c, '"' | '\'' | '`'));
            if !arg.is_empty() {
                return Some(arg.to_string());
            }
        }
    }
    None
}

fn extract_sql(message: &str) -> Option<String> {
    let lower = message.to_lowercase();
    let pos = lower.find("select ")?;
    if lower.len() != message.len() {
        return None;
    }
    let sql = message[pos..].trim().trim_end_matches([';', ' ', '?']).to_string();
    if sql.is_empty() {
        None
    } else {
        Some(sql)
    }
}

/// Map a natural-language message to a tool call when it clearly requests one.
///
/// `available` is the set of registered tool names; a tool is never inferred
/// unless it is registered.
pub fn infer_from_text(message: &str, available: &[String]) -> Option<Decision> {
    let m = message.trim();
    if m.is_empty() {
        return None;
    }
    let lower = m.to_lowercase();
    let has = |n: &str| available.iter().any(|a| a == n);
    let call = |tool: &str, args: serde_json::Value, reason: &str| Decision::CallTool {
        tool: tool.to_string(),
        args,
        reason: reason.to_string(),
        expected_result: None,
    };

    // 1. Explicit URL → open_url.
    if has("open_url") {
        if let Some(u) = first_url(m) {
            return Some(call("open_url", serde_json::json!({"url": u}), "message contains a URL"));
        }
    }

    // 2. Pure arithmetic → calculator.
    if has("calculator") {
        if let Some(expr) = arithmetic_expr(&lower) {
            return Some(call("calculator", serde_json::json!({"expression": expr}), "arithmetic expression"));
        }
    }

    // 3. File reads/writes.
    if has("read_file") {
        if let Some(p) = after_keyword(m, &["read file ", "read the file ", "open file ", "read "]) {
            return Some(call("read_file", serde_json::json!({"path": p}), "file read request"));
        }
    }
    if has("write_file") {
        if let Some(p) = after_keyword(m, &["write file ", "write to file ", "save to ", "write "]) {
            return Some(call("write_file", serde_json::json!({"path": p, "content": ""}), "file write request"));
        }
    }

    // 4. SQL.
    if has("database_query") {
        if lower.starts_with("sql ") || lower.contains("select ") || lower.contains("query the database") {
            if let Some(sql) = extract_sql(m) {
                return Some(call("database_query", serde_json::json!({"sql": sql}), "SQL query"));
            }
        }
    }

    // 5. Web search.
    if has("web_search") {
        for kw in [
            "search the web for ", "search for ", "search ", "google ", "look up ",
            "latest news about ", "latest news on ", "find out about ",
        ] {
            if let Some(q) = after_keyword(m, &[kw]) {
                return Some(call("web_search", serde_json::json!({"query": q}), "web search request"));
            }
        }
    }

    // 6. Remember something.
    if has("memory_write") {
        for kw in ["remember this: ", "remember that ", "remember: ", "remember "] {
            if let Some(v) = after_keyword(m, &[kw]) {
                let key: String = v.chars().take(48).collect();
                return Some(call("memory_write", serde_json::json!({"key": key, "value": v}), "explicit memory request"));
            }
        }
    }

    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tools() -> Vec<String> {
        [
            "web_search", "open_url", "read_file", "write_file", "calculator",
            "database_query", "memory_write", "run_code",
        ]
        .into_iter()
        .map(String::from)
        .collect()
    }

    fn tool_of(d: &Decision) -> Option<&str> {
        match d {
            Decision::CallTool { tool, .. } => Some(tool.as_str()),
            _ => None,
        }
    }

    #[test]
    fn url_routes_to_open_url() {
        let d = infer_from_text("please open https://example.com/docs now", &tools()).unwrap();
        assert_eq!(tool_of(&d), Some("open_url"));
    }

    #[test]
    fn arithmetic_routes_to_calculator() {
        let d = infer_from_text("calculate (2 + 3) * 4", &tools()).unwrap();
        assert_eq!(tool_of(&d), Some("calculator"));
        match d {
            Decision::CallTool { args, .. } => assert_eq!(args["expression"], "(2 + 3) * 4"),
            _ => unreachable!(),
        }
    }

    #[test]
    fn search_routes_to_web_search_with_query() {
        let d = infer_from_text("search for rust axum tutorials", &tools()).unwrap();
        assert_eq!(tool_of(&d), Some("web_search"));
        match d {
            Decision::CallTool { args, .. } => assert_eq!(args["query"], "rust axum tutorials"),
            _ => unreachable!(),
        }
    }

    #[test]
    fn read_file_preserves_path_case() {
        let d = infer_from_text("read file C:\\Data\\Notes.txt", &tools()).unwrap();
        match d {
            Decision::CallTool { tool, args, .. } => {
                assert_eq!(tool, "read_file");
                assert_eq!(args["path"], "C:\\Data\\Notes.txt");
            }
            _ => unreachable!(),
        }
    }

    #[test]
    fn sql_routes_to_database_query() {
        let d = infer_from_text("SELECT count(*) FROM human_learning_vectors", &tools()).unwrap();
        assert_eq!(tool_of(&d), Some("database_query"));
    }

    #[test]
    fn plain_chatter_is_not_a_tool_call() {
        assert!(infer_from_text("hello, how are you today?", &tools()).is_none());
    }

    #[test]
    fn unregistered_tools_are_never_inferred() {
        assert!(infer_from_text("search for cats", &["calculator".to_string()]).is_none());
    }
}
