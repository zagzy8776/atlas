// src/perception/web.rs
// REAL text perception — document → structured Observation(s).
//
// This is not a stub. It reuses the crate's existing HTML→readable-text
// extractor (`tools::builtins::web::readable_text`) and emits Observations for
// the Text modality, which flow into the world model and the training corpus.
//
// Measurable by construction: every perceived document reports its character,
// word and sentence counts, and how many observations it produced.

use serde::{Deserialize, Serialize};

use crate::perception::{now_unix, Modality, ObsValue, Observation};

/// A document as perceived from the outside world.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct PerceivedDocument {
    /// Where it came from (URL, file, "inline").
    pub source: String,
    pub title: Option<String>,
    pub text: String,
    pub chars: usize,
    pub words: usize,
    pub sentences: usize,
    pub timestamp: u64,
    /// True when the input was HTML and had to be reduced to text.
    pub was_html: bool,
}

/// Cheap, deterministic HTML sniff.
pub fn looks_like_html(body: &str) -> bool {
    let head = &body[..body.len().min(2048)];
    let lower = head.to_ascii_lowercase();
    lower.contains("<!doctype html")
        || lower.contains("<html")
        || lower.contains("<body")
        || lower.contains("<div")
        || lower.contains("<p>")
}

/// Split text into sentences on `.!?` boundaries, keeping the terminator.
///
/// Deterministic and dependency-free. Fragments shorter than 2 characters are
/// dropped, and the result is capped so a pathological document cannot explode.
pub fn sentences(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    for ch in text.chars() {
        cur.push(ch);
        if ch == '.' || ch == '!' || ch == '?' {
            let s = cur.trim().to_string();
            if s.chars().count() >= 2 {
                out.push(s);
            }
            cur.clear();
        }
        if out.len() >= 512 {
            break;
        }
    }
    let tail = cur.trim();
    if tail.chars().count() >= 2 && out.len() < 512 {
        out.push(tail.to_string());
    }
    out
}

fn collapse(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// PERCEIVE: turn raw input bytes/text into a structured document.
///
/// HTML is reduced to readable text; plain text is normalised only.
pub fn perceive(source: &str, body: &str) -> PerceivedDocument {
    let was_html = looks_like_html(body);
    let (title, text) = if was_html {
        let (t, txt) = crate::tools::builtins::web::readable_text(body);
        (t, txt)
    } else {
        (None, collapse(body))
    };
    let sents = sentences(&text);
    PerceivedDocument {
        source: source.to_string(),
        title: title.filter(|t| !t.is_empty()),
        chars: text.chars().count(),
        words: text.split_whitespace().count(),
        sentences: sents.len(),
        text,
        timestamp: now_unix(),
        was_html,
    }
}

impl PerceivedDocument {
    /// Emit structured observations.
    ///
    /// One observation per sentence (capped by `limit`), so perception preserves
    /// granularity instead of collapsing everything into a single blob.
    pub fn observations(&self, limit: usize) -> Vec<Observation> {
        let sents = sentences(&self.text);
        let mut out: Vec<Observation> = sents
            .iter()
            .take(limit.max(1))
            .map(|s| {
                Observation::new(
                    Modality::Text,
                    self.source.clone(),
                    ObsValue::Note { text: s.clone() },
                    // Confidence is length-derived, not invented: a very short
                    // fragment carries less usable signal than a full sentence.
                    (s.chars().count() as f32 / 80.0).clamp(0.1, 0.95),
                    self.timestamp,
                )
            })
            .collect();
        if out.is_empty() && !self.text.is_empty() {
            out.push(Observation::new(
                Modality::Text,
                self.source.clone(),
                ObsValue::Note { text: self.text.clone() },
                0.5,
                self.timestamp,
            ));
        }
        out
    }
}

/// A minimal text perceiver with a network path, built on `reqwest`.
///
/// `fetch` performs a real HTTP GET and runs it through `perceive`. Keeping the
/// network in one function means the parsing/observation logic stays
/// unit-testable offline.
pub struct TextPerceiver {
    client: reqwest::Client,
}

impl Default for TextPerceiver {
    fn default() -> Self {
        Self::new()
    }
}

impl TextPerceiver {
    pub fn new() -> Self {
        let client = reqwest::Client::builder()
            .timeout(std::time::Duration::from_secs(20))
            .user_agent("Mozilla/5.0 (compatible; ATLAS/0.1)")
            .redirect(reqwest::redirect::Policy::limited(10))
            .build()
            .unwrap_or_else(|_| reqwest::Client::new());
        Self { client }
    }

    /// PERCEIVE from a URL. Returns the perceived document, or an error string.
    pub async fn fetch(&self, url: &str) -> Result<PerceivedDocument, String> {
        let resp = self
            .client
            .get(url)
            .send()
            .await
            .map_err(|e| format!("fetch failed: {e}"))?;
        if !resp.status().is_success() {
            return Err(format!("http status {}", resp.status()));
        }
        let body = resp.text().await.map_err(|e| format!("body read failed: {e}"))?;
        Ok(perceive(url, &body))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn html_is_detected_and_reduced_to_text() {
        let html = "<html><head><title>Hello</title><script>var x=1;</script></head>\
                    <body><p>The quick brown fox.</p><p>Second sentence here.</p></body></html>";
        let d = perceive("https://example.com", html);
        assert!(d.was_html);
        assert_eq!(d.title.as_deref(), Some("Hello"));
        // Script contents must not survive extraction.
        assert!(!d.text.contains("var x"), "script leaked into text: {}", d.text);
        assert!(d.text.contains("quick brown fox"));
        assert!(d.words >= 6, "words = {}", d.words);
    }

    #[test]
    fn plain_text_is_not_mangled() {
        let d = perceive("inline", "Just plain text. Two sentences.");
        assert!(!d.was_html);
        assert_eq!(d.sentences, 2);
        assert!(d.text.starts_with("Just plain text."));
    }

    #[test]
    fn sentences_splits_on_terminators() {
        let s = sentences("One. Two! Three? Four");
        assert_eq!(s.len(), 4);
        assert_eq!(s[0], "One.");
        assert_eq!(s[3], "Four");
        assert!(sentences("").is_empty());
    }

    #[test]
    fn observations_are_granular_and_confidence_is_length_derived() {
        let d = perceive(
            "inline",
            "Short one. This is a considerably longer sentence used for testing.",
        );
        let obs = d.observations(10);
        assert_eq!(obs.len(), 2, "one observation per sentence");
        assert!(obs.iter().all(|o| o.modality == Modality::Text));

        // A short sentence must not out-score a long one.
        let short_conf = obs[0].confidence;
        let long_conf = obs[1].confidence;
        assert!(long_conf > short_conf, "{long_conf} should exceed {short_conf}");
    }

    #[test]
    fn empty_input_yields_no_observations() {
        let d = perceive("inline", "");
        assert_eq!(d.chars, 0);
        assert!(d.observations(5).is_empty());
    }
}

