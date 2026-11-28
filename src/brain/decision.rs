// src/brain/decision.rs
// Answer-source decision: when may memory answer, and when must a model?
//
// WHY THIS EXISTS
// ---------------
// The previous logic was `if let Some(best) = retrieval.best()` — i.e. "memory
// exists, therefore memory answers". Because nearest-neighbour search ALWAYS
// returns its top-k, that made the language model unreachable: unrelated input
// ("zzqx flurble wibblewobble grznk") came back at similarity 0.435 and was used
// as the answer anyway.
//
// This module replaces that with an explicit, documented, testable decision.
//
// THE QUANTITIES ARE NOT INTERCHANGEABLE
// --------------------------------------
//   * similarity         — a real cosine score. ONLY the ANN/semantic layer has one.
//   * retrieval strength — the best similarity in a pass; a retrieval artefact.
//   * answer sufficiency — similarity x source reliability. Derived, never raw.
//   * model confidence   — a property of the language backend. May be honestly absent.
//   * source reliability — a POLICY WEIGHT, not a measurement.
//
// A crucial consequence: layers that cannot produce a similarity score
// (procedural, episodic, working, and the legacy scan) can never be *sufficient*
// to answer. They are context at best. "Memory exists" is NOT "memory answers".

use serde::{Deserialize, Serialize};

/// Where memory evidence came from — and therefore how far it can be trusted.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MemorySource {
    /// Persisted, ANN-scored. The ONLY layer that yields a real similarity.
    Semantic,
    /// Learned skills — trigger-matched. **No similarity exists.**
    Procedural,
    /// This-session events — salience-ranked. **No similarity exists.**
    Episodic,
    /// Short-lived scratch — salience-ranked. **No similarity exists.**
    Working,
    /// The legacy store scan. **No similarity exists.**
    LegacyScan,
}

impl MemorySource {
    /// Reliability weight in [0, 1]. **This is policy, not a measurement.**
    ///
    /// It scales similarity into sufficiency: verified, persisted, ANN-ranked
    /// memory is trusted most; short-lived scratch least.
    pub fn reliability(self) -> f32 {
        match self {
            MemorySource::Semantic => 0.95,
            MemorySource::Procedural => 0.85,
            MemorySource::Episodic => 0.80,
            MemorySource::LegacyScan => 0.60,
            MemorySource::Working => 0.55,
        }
    }

    /// Whether this layer can produce a genuine similarity score.
    pub fn scores_similarity(self) -> bool {
        matches!(self, MemorySource::Semantic)
    }

    pub fn as_str(self) -> &'static str {
        match self {
            MemorySource::Semantic => "semantic",
            MemorySource::Procedural => "procedural",
            MemorySource::Episodic => "episodic",
            MemorySource::Working => "working",
            MemorySource::LegacyScan => "legacy-scan",
        }
    }
}

/// What the runtime decided to do about a turn.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MemoryDecision {
    /// Retrieved memory is sufficient on its own — answer directly from it.
    AnswerFromMemory,
    /// Memory is useful but not sufficient — send it to the model as context.
    UseMemoryAsContext,
    /// Memory was retrieved but is irrelevant — the model answers alone.
    IgnoreMemory,
    /// No usable memory — the model answers.
    AskModel,
    /// The input itself is unusable — do not burn a model call on it.
    AskClarification,
    /// Model confidence too low given available evidence — abstain instead of hallucinating.
    Abstain,
}

impl MemoryDecision {
    pub fn as_str(self) -> &'static str {
        match self {
            MemoryDecision::AnswerFromMemory => "answer_from_memory",
            MemoryDecision::UseMemoryAsContext => "use_memory_as_context",
            MemoryDecision::IgnoreMemory => "ignore_memory",
            MemoryDecision::AskModel => "ask_model",
            MemoryDecision::AskClarification => "ask_clarification",
            MemoryDecision::Abstain => "abstain",
        }
    }

    /// Does this decision require calling the language model?
    pub fn needs_model(self) -> bool {
        matches!(
            self,
            MemoryDecision::UseMemoryAsContext
                | MemoryDecision::IgnoreMemory
                | MemoryDecision::AskModel
        )
    }

    /// Should retrieved memory be attached to the model prompt?
    pub fn supplies_memory(self) -> bool {
        matches!(self, MemoryDecision::UseMemoryAsContext)
    }
}

/// Configurable relevance policy. Every field is an explicit, documented choice.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct RelevancePolicy {
    /// Sufficiency at or above which memory may ANSWER.
    pub answer_at: f32,
    /// Sufficiency at or above which memory is worth sending as context.
    pub context_at: f32,
    /// Minimum query quality; below this we ask for clarification.
    pub min_query_quality: f32,
    /// Minimum length of a candidate answer text. Rejects empty/trivial answers.
    pub min_answer_len: usize,
    /// Model confidence threshold for answering without retrieval/evidence.
    pub model_confidence_threshold: f32,
    /// Minimum model confidence to answer even with retrieval.
    pub model_confidence_with_context: f32,
}

impl Default for RelevancePolicy {
    fn default() -> Self {
        Self {
            answer_at: 0.62,
            context_at: 0.35,
            min_query_quality: 0.15,
            min_answer_len: 4,
            model_confidence_threshold: 0.6,
            model_confidence_with_context: 0.5,
        }
    }
}

impl RelevancePolicy {
    /// Read overrides from the environment. Each numeric value is clamped to [0,1].
    pub fn from_env() -> Self {
        let d = Self::default();
        let num = |k: &str, fallback: f32| {
            std::env::var(k)
                .ok()
                .and_then(|v| v.parse::<f32>().ok())
                .unwrap_or(fallback)
                .clamp(0.0, 1.0)
        };
        let int = |k: &str, fallback: usize| {
            std::env::var(k)
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(fallback)
        };
        Self {
            answer_at: num("ATLAS_MEMORY_ANSWER_AT", d.answer_at),
            context_at: num("ATLAS_MEMORY_CONTEXT_AT", d.context_at),
            min_query_quality: num("ATLAS_QUERY_MIN_QUALITY", d.min_query_quality),
            min_answer_len: int("ATLAS_MEMORY_MIN_ANSWER_LEN", d.min_answer_len),
            model_confidence_threshold: num("ATLAS_MODEL_CONF_THRESHOLD", d.model_confidence_threshold),
            model_confidence_with_context: num("ATLAS_MODEL_CONF_WITH_CONTEXT", d.model_confidence_with_context),
        }
    }

    /// Sufficiency of a similarity score from a given layer.
    ///
    /// **`sufficiency = similarity x reliability`** — the one formula used here.
    /// Layers that cannot score similarity return `None`, so they can never be
    /// sufficient to answer.
    pub fn sufficiency(&self, source: MemorySource, similarity: Option<f32>) -> Option<f32> {
        if !source.scores_similarity() {
            return None;
        }
        similarity.map(|s| (s * source.reliability()).clamp(0.0, 1.0))
    }

    /// Decide the answer source. Pure — no retrieval, no I/O, fully testable.
    ///
    /// Order matters and is exactly this:
    ///   1. unusable input            -> AskClarification
    ///   2. no similarity evidence    -> UseMemoryAsContext if anything was
    ///      retrieved, else AskModel
    ///   3. sufficient                -> AnswerFromMemory
    ///   4. useful but insufficient   -> UseMemoryAsContext
    ///   5. insufficient and not useful-> IgnoreMemory
    pub fn decide(&self, ev: &MemoryEvidence) -> MemoryDecision {
        if ev.query_quality < self.min_query_quality {
            return MemoryDecision::AskClarification;
        }
        match self.sufficiency(ev.source, ev.best_similarity) {
            // No layer that can prove relevance produced a score. Unscored hits
            // may still be useful as context, but they cannot answer.
            None => {
                if ev.hits > 0 {
                    MemoryDecision::UseMemoryAsContext
                } else {
                    MemoryDecision::AskModel
                }
            }
            Some(suff) => {
                if suff >= self.answer_at && ev.best_answer_len >= self.min_answer_len {
                    MemoryDecision::AnswerFromMemory
                } else if suff >= self.context_at {
                    MemoryDecision::UseMemoryAsContext
                } else {
                    MemoryDecision::IgnoreMemory
                }
            }
        }
    }
}

/// The evidence available for one turn. Pure data — no retrieval, no I/O.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MemoryEvidence {
    /// Best cosine similarity, when the layer can produce one. `None` means the
    /// source CANNOT SCORE — which is NOT the same as similarity 0.
    pub best_similarity: Option<f32>,
    /// Which layer the best candidate came from.
    pub source: MemorySource,
    /// Total candidates retrieved across layers.
    pub hits: usize,
    /// Length (chars) of the best candidate's answer text.
    pub best_answer_len: usize,
    /// Quality of the incoming query, in [0, 1].
    pub query_quality: f32,
}

/// How usable is this input as a question?
///
/// HONEST SCOPE: this is deliberately a *degenerate-input* check, not a gibberish
/// detector. Reliable gibberish detection needs a language model, and a heuristic
/// that guessed would wrongly reject valid non-English text. Real gibberish is
/// handled by the similarity floor: it simply fails to clear `answer_at`.
///
/// Returns 0.0 for empty input, input with no alphanumeric characters, and input
/// where no token carries a vowel.
pub fn query_quality(query: &str) -> f32 {
    let trimmed = query.trim();
    if trimmed.is_empty() {
        return 0.0;
    }
    let alnum = trimmed.chars().filter(|c| c.is_alphanumeric()).count();
    if alnum == 0 {
        return 0.0;
    }
    let tokens: Vec<&str> = trimmed.split_whitespace().collect();
    if tokens.is_empty() {
        return 0.0;
    }
    // A token carrying a vowel is *shape*-plausible as a word in almost every
    // language written in the Latin alphabet — including "flurble".
    let vowelish = |t: &str| {
        t.chars()
            .any(|c| matches!(c.to_ascii_lowercase(), 'a' | 'e' | 'i' | 'o' | 'u' | 'y'))
    };
    let shaped = tokens.iter().filter(|t| vowelish(t)).count();
    let shape_ratio = shaped as f32 / tokens.len() as f32;
    // Even one plausible token clears the clarification bar.
    (shape_ratio * 2.0).clamp(0.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ev(sim: Option<f32>, src: MemorySource, hits: usize, len: usize, q: &str) -> MemoryEvidence {
        MemoryEvidence {
            best_similarity: sim,
            source: src,
            hits,
            best_answer_len: len,
            query_quality: query_quality(q),
        }
    }

    /// ADVERSARIAL CLASS A — an exact known memory. Must answer from memory.
    #[test]
    fn a_exact_known_memory_answers_from_memory() {
        let p = RelevancePolicy::default();
        let e = ev(Some(0.92), MemorySource::Semantic, 3, 60, "where is the bottle");
        assert_eq!(p.decide(&e), MemoryDecision::AnswerFromMemory);
    }

    /// CLASS B — a paraphrase. Still high similarity, must still answer.
    #[test]
    fn b_paraphrase_still_answers_from_memory() {
        let p = RelevancePolicy::default();
        let e = ev(Some(0.70), MemorySource::Semantic, 2, 60, "where did I leave the bottle");
        assert_eq!(p.decide(&e), MemoryDecision::AnswerFromMemory);
    }

    /// CLASS C — unrelated question. Memory was retrieved but is irrelevant.
    #[test]
    fn c_unrelated_question_ignores_memory() {
        let p = RelevancePolicy::default();
        let e = ev(Some(0.30), MemorySource::Semantic, 8, 60, "explain quantum tunnelling");
        assert_eq!(p.decide(&e), MemoryDecision::IgnoreMemory);
        assert!(p.decide(&e).needs_model());
    }

    /// CLASS D — THE GIBBERISH CASE. This is the exact failure the directive names.
    ///
    /// "zzqx flurble wibblewobble grznk" retrieved memory at similarity ~0.435.
    /// It must NOT be answered from that memory.
    #[test]
    fn d_gibberish_is_never_answered_from_memory() {
        let p = RelevancePolicy::default();
        let e = ev(
            Some(0.435),
            MemorySource::Semantic,
            8,
            40,
            "zzqx flurble wibblewobble grznk",
        );
        let d = p.decide(&e);
        assert_ne!(
            d,
            MemoryDecision::AnswerFromMemory,
            "gibberish must not be answered by a nearest-neighbour hit"
        );
        assert_eq!(d, MemoryDecision::UseMemoryAsContext);
        assert!(d.needs_model(), "gibberish must reach the model");
    }

    /// CLASS E — partially related. Useful as context, not sufficient alone.
    #[test]
    fn e_partially_related_uses_memory_as_context() {
        let p = RelevancePolicy::default();
        let e = ev(
            Some(0.55),
            MemorySource::Semantic,
            4,
            60,
            "tell me more about the bottle incident",
        );
        assert_eq!(p.decide(&e), MemoryDecision::UseMemoryAsContext);
        assert!(p.decide(&e).supplies_memory());
    }

    /// CLASSES F, G, I — reasoning, external information, and code have no useful
    /// stored memory, so the model must answer.
    #[test]
    fn f_g_i_reasoning_external_and_code_reach_the_model() {
        let p = RelevancePolicy::default();
        for prompt in [
            "if all bloops are razzies and all razzies are lazzies, are all bloops lazzies?",
            "what is the current population of Lagos?",
            "write a Rust program that prints hello",
        ] {
            let none = ev(None, MemorySource::Semantic, 0, 0, prompt);
            assert_eq!(p.decide(&none), MemoryDecision::AskModel, "{prompt}");
            assert!(p.decide(&none).needs_model());
            assert!(!p.decide(&none).supplies_memory());
        }
    }

    /// CLASS H — tool-requiring input without memory. The model is asked; the TOOL
    /// decision is a separate concern (see `tools::decision`).
    #[test]
    fn h_tool_request_without_memory_reaches_the_model() {
        let p = RelevancePolicy::default();
        let e = ev(None, MemorySource::Semantic, 0, 0, "calculate 6 * 7");
        assert_eq!(p.decide(&e), MemoryDecision::AskModel);
    }

    /// Degenerate input must not burn a model call.
    #[test]
    fn degenerate_input_asks_for_clarification() {
        let p = RelevancePolicy::default();
        for bad in ["", "   ", "!!!", "???", "..."] {
            let e = ev(None, MemorySource::Semantic, 0, 0, bad);
            assert_eq!(
                p.decide(&e),
                MemoryDecision::AskClarification,
                "input {bad:?} should ask for clarification"
            );
            assert!(!p.decide(&e).needs_model());
        }
    }

    /// THE CENTRAL INVARIANT: a layer that cannot produce a similarity score can
    /// never be sufficient to answer, no matter how many hits it returns.
    #[test]
    fn unscored_layers_can_never_answer_from_memory() {
        let p = RelevancePolicy::default();
        for src in [
            MemorySource::Procedural,
            MemorySource::Episodic,
            MemorySource::Working,
            MemorySource::LegacyScan,
        ] {
            assert!(!src.scores_similarity(), "{src:?} must not claim to score");
            assert!(p.sufficiency(src, Some(0.99)).is_none(), "{src:?}");
            let e = ev(None, src, 5, 200, "pick up the cup");
            assert_eq!(
                p.decide(&e),
                MemoryDecision::UseMemoryAsContext,
                "{src:?} must be context at best"
            );
        }
    }

    #[test]
    fn sufficiency_is_similarity_times_reliability() {
        let p = RelevancePolicy::default();
        let s = p.sufficiency(MemorySource::Semantic, Some(0.80)).unwrap();
        assert!((s - 0.80 * 0.95).abs() < 1e-5, "got {s}");
        assert!(p.sufficiency(MemorySource::Semantic, Some(5.0)).unwrap() <= 1.0);
        // A non-scoring layer is None, not zero — that distinction is the point.
        assert!(p.sufficiency(MemorySource::Working, Some(1.0)).is_none());
    }

    /// The values observed live against the real service must reproduce the
    /// decisions that were actually observed.
    #[test]
    fn observed_live_values_reproduce_the_observed_decisions() {
        let p = RelevancePolicy::default();
        // Observed: a real question retrieved at 0.7349 and WAS answered from memory.
        let real = ev(
            Some(0.7349),
            MemorySource::Semantic,
            8,
            100,
            "who are you and what can you do",
        );
        assert_eq!(p.decide(&real), MemoryDecision::AnswerFromMemory);
        // Observed: gibberish retrieved at 0.435 and was answered from memory.
        // Under this policy it must route to the model instead.
        let junk = ev(
            Some(0.435),
            MemorySource::Semantic,
            8,
            40,
            "zzqx flurble wibblewobble grznk",
        );
        assert_eq!(p.decide(&junk), MemoryDecision::UseMemoryAsContext);
    }

    #[test]
    fn a_tiny_answer_is_not_treated_as_sufficient() {
        let p = RelevancePolicy::default();
        let e = ev(Some(0.95), MemorySource::Semantic, 1, 2, "where is the bottle");
        assert_eq!(p.decide(&e), MemoryDecision::UseMemoryAsContext);
    }

    #[test]
    fn query_quality_separates_degenerate_from_real_input() {
        assert_eq!(query_quality(""), 0.0);
        assert_eq!(query_quality("   "), 0.0);
        assert_eq!(query_quality("!!!"), 0.0);
        assert!(query_quality("where is the bottle") > 0.9);
        // Gibberish with a vowel-bearing token is NOT flagged as degenerate — it
        // is the similarity floor's job to reject it.
        assert!(query_quality("zzqx flurble wibblewobble grznk") > 0.0);
    }

    #[test]
    fn policy_thresholds_are_ordered_and_sane() {
        let p = RelevancePolicy::default();
        assert!(p.context_at < p.answer_at, "context must be easier than answering");
        assert!(p.answer_at <= 1.0 && p.context_at >= 0.0);
    }
}


