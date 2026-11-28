// src/tools/builtins/web.rs
// Web tools: web_search (DuckDuckGo HTML) and open_url (fetch + readable text).
//
// Dependency-free: reuses `reqwest`, `scraper`, and `urlencoding` which are
// already in the crate. No API keys required.

use futures::future::BoxFuture;
use once_cell::sync::Lazy;
use regex::Regex;
use scraper::{Html, Selector};

use crate::tools::tool::{Tool, ToolContext, ToolError, ToolInput, ToolOutput, ToolResult};

/// Collapse runs of whitespace into single spaces.
fn collapse_ws(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Remove script/style/noscript/svg/head blocks before text extraction.
///
/// NOTE: the `regex` crate does NOT support backreferences. The previous
/// implementation used `<(script|style|noscript|svg|head)[^>]*>.*?</\1>`, which
/// failed to compile; because this static is `Lazy`, the `.unwrap()` panicked on
/// FIRST USE — so `readable_text` (and therefore the `open_url` tool) panicked
/// every single time it was called. This must be an explicit alternation.
static TAG_RE: Lazy<Regex> = Lazy::new(|| {
    Regex::new(concat!(
        r"(?is)<script[^>]*>.*?</script>",
        r"|<style[^>]*>.*?</style>",
        r"|<noscript[^>]*>.*?</noscript>",
        r"|<svg[^>]*>.*?</svg>",
        r"|<head[^>]*>.*?</head>",
    ))
    .expect("tag-strip regex must compile")
});
static WS_RE: Lazy<Regex> = Lazy::new(|| Regex::new(r"[ \t\r\f\v]+").unwrap());

fn strip_blocks(html: &str) -> String {
    TAG_RE.replace_all(html, " ").to_string()
}

/// Extract the `<title>` text from an HTML document.
fn extract_title(html: &str) -> Option<String> {
    let doc = Html::parse_document(html);
    let sel = Selector::parse("title").ok()?;
    let raw = doc.select(&sel).next()?.text().collect::<String>();
    let t = collapse_ws(&raw);
    if t.is_empty() {
        None
    } else {
        Some(t)
    }
}

/// Extract (title, readable_text) from an HTML document.
///
/// NOTE: the title is read from the ORIGINAL document, before `strip_blocks`.
/// `strip_blocks` removes `<head>`, and `<title>` lives inside `<head>`, so
/// reading the title *after* stripping always produced `None` — title extraction
/// had never worked.
pub fn readable_text(html: &str) -> (Option<String>, String) {
    let title = extract_title(html);
    let cleaned = strip_blocks(html);
    let doc = Html::parse_document(&cleaned);
    let body = Selector::parse("body")
        .ok()
        .and_then(|sel| doc.select(&sel).next())
        .map(|b| b.text().collect::<Vec<_>>().join(" "))
        .unwrap_or_else(|| doc.root_element().text().collect::<Vec<_>>().join(" "));
    (title, collapse_ws(&WS_RE.replace_all(&body, " ")))
}

fn build_client() -> reqwest::Client {
    reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(20))
        .user_agent("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36")
        .redirect(reqwest::redirect::Policy::limited(10))
        .build()
        .unwrap_or_else(|_| reqwest::Client::new())
}

/// Unwrap DuckDuckGo's `/l/?uddg=<url>` redirect wrapper into the real URL.
fn unwrap_ddg(href: &str) -> String {
    if let Some(pos) = href.find("uddg=") {
        let rest = &href[pos + 5..];
        let raw = rest.split('&').next().unwrap_or(rest);
        return urlencoding::decode(raw).map(|c| c.into_owned()).unwrap_or_else(|_| raw.to_string());
    }
    if href.starts_with("//") {
        return format!("https:{href}");
    }
    href.to_string()
}

// ── web_search ───────────────────────────────────────────────────────────────

pub struct WebSearchTool {
    client: reqwest::Client,
}

impl WebSearchTool {
    pub fn new() -> Self {
        Self { client: build_client() }
    }
}

impl Default for WebSearchTool {
    fn default() -> Self {
        Self::new()
    }
}

impl Tool for WebSearchTool {
    fn name(&self) -> &'static str {
        "web_search"
    }

    fn description(&self) -> &'static str {
        "Search the public web. Returns ranked results with title, URL and snippet."
    }

    fn schema(&self) -> serde_json::Value {
        serde_json::json!({
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "search query"},
                "max_results": {"type": "integer", "default": 8, "minimum": 1, "maximum": 25}
            },
            "required": ["query"]
        })
    }

    fn execute<'a>(&'a self, input: ToolInput, ctx: &'a ToolContext) -> BoxFuture<'a, ToolResult> {
        Box::pin(async move {
            if !ctx.allow_net {
                return Err(ToolError::fatal("network disabled in this context"));
            }
            let query = input.require_str("query")?.to_string();
            let max = input.usize_or("max_results", 8).clamp(1, 25);
            let url = format!("https://html.duckduckgo.com/html/?q={}", urlencoding::encode(&query));
            let resp = self.client.get(&url).send().await.map_err(|e| ToolError::new(format!("search request failed: {e}")))?;
            let html = resp.text().await.map_err(|e| ToolError::new(format!("search body failed: {e}")))?;
            let doc = Html::parse_document(&html);
            let link_sel = Selector::parse("a.result__a").unwrap();
            let snip_sel = Selector::parse("a.result__snippet").unwrap();
            let snippets: Vec<String> = doc.select(&snip_sel).map(|e| collapse_ws(&e.text().collect::<String>())).collect();
            let mut results = Vec::new();
            for (i, link) in doc.select(&link_sel).enumerate() {
                if results.len() >= max {
                    break;
                }
                let title = collapse_ws(&link.text().collect::<String>());
                let href = link.value().attr("href").unwrap_or("");
                if title.is_empty() || href.is_empty() {
                    continue;
                }
                results.push(serde_json::json!({
                    "title": title,
                    "url": unwrap_ddg(href),
                    "snippet": snippets.get(i).cloned().unwrap_or_default(),
                }));
            }
            Ok(ToolOutput::Json(serde_json::json!({
                "query": query, "count": results.len(), "results": results,
            })))
        })
    }
}

// ── open_url ─────────────────────────────────────────────────────────────────

pub struct OpenUrlTool {
    client: reqwest::Client,
}

impl OpenUrlTool {
    pub fn new() -> Self {
        Self { client: build_client() }
    }
}

impl Default for OpenUrlTool {
    fn default() -> Self {
        Self::new()
    }
}

impl Tool for OpenUrlTool {
    fn name(&self) -> &'static str {
        "open_url"
    }

    fn description(&self) -> &'static str {
        "Fetch a URL and return its readable text (HTML is stripped to plain text)."
    }

    fn schema(&self) -> serde_json::Value {
        serde_json::json!({
            "type": "object",
            "properties": {
                "url": {"type": "string"},
                "max_chars": {"type": "integer", "default": 8000, "minimum": 1}
            },
            "required": ["url"]
        })
    }

    fn execute<'a>(&'a self, input: ToolInput, ctx: &'a ToolContext) -> BoxFuture<'a, ToolResult> {
        Box::pin(async move {
            if !ctx.allow_net {
                return Err(ToolError::fatal("network disabled in this context"));
            }

#[cfg(test)]
mod tests {
    use super::*;

    /// REGRESSION GUARD.
    ///
    /// `readable_text` previously panicked on FIRST USE: `TAG_RE` contained a
    /// backreference (`</\1>`), which the `regex` crate rejects, and the static
    /// was `.unwrap()`ed. That made the whole `open_url` tool unusable. This test
    /// exists so the failure can never come back silently.
    #[test]
    fn readable_text_strips_scripts_styles_and_head() {
        let html = "<html><head><title>T</title><script>evil()</script>\
                    <style>.a{color:red}</style></head>\
                    <body><p>Real content here.</p></body></html>";
        let (title, text) = readable_text(html);
        assert_eq!(title.as_deref(), Some("T"), "title extraction broke");
        assert!(text.contains("Real content here."), "body text lost: {text}");
        assert!(!text.contains("evil()"), "script survived: {text}");
        assert!(!text.contains("color:red"), "style survived: {text}");
    }

    #[test]
    fn readable_text_handles_html_without_head_or_body() {
        let (_, text) = readable_text("<p>bare paragraph</p>");
        assert!(text.contains("bare paragraph"), "got {text}");
    }
}

            let raw = input.require_str("url")?.trim().to_string();
            let url = if raw.starts_with("http") { raw } else { format!("https://{raw}") };
            let max = input.usize_or("max_chars", 8000).max(1);
            let resp = self.client.get(&url).send().await.map_err(|e| ToolError::new(format!("fetch failed: {e}")))?;
            let status = resp.status().as_u16();
            let ctype = resp.headers().get("content-type").and_then(|v| v.to_str().ok()).unwrap_or("").to_string();
            let body = resp.text().await.map_err(|e| ToolError::new(format!("body read failed: {e}")))?;
            let (title, text) = if ctype.contains("html") || body.trim_start().starts_with('<') {
                readable_text(&body)
            } else {
                (None, body.clone())
            };
            let truncated = text.chars().take(max).collect::<String>();
            Ok(ToolOutput::Json(serde_json::json!({
                "url": url,
                "status": status,
                "content_type": ctype,
                "title": title,
                "text": truncated,
                "truncated": text.chars().count() > max,
            })))
        })
    }
}
