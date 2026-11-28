// src/learning/model.rs
// Model abstraction traits.
//
// The architecture must allow us to replace or augment the current Transformer
// later without touching the cognitive layers. These traits are the seam.

/// A language model: tokenization + generation.
///
/// Unrestricted: implementations must not inject refusal, filtering, or
/// value-judging behavior into generation.
pub trait LanguageModel: Send + Sync {
    /// Short identifier for logs / observability (e.g. "rust-transformer-v1").
    fn name(&self) -> &'static str;

    /// The model's usable context length, in tokens, when it has a fixed window.
    ///
    /// `None` means "unknown, or not windowed" — callers must NOT assume a limit.
    ///
    /// This exists because overflowing the window does not fail loudly. The local
    /// Transformer caches the prompt until the cache reaches `seq_len` and then returns
    /// without emitting a single token, so the caller receives an empty string and has no
    /// way to tell that apart from a model that simply produced nothing. To build a prompt
    /// that can actually be answered, the caller must know the window first.
    fn context_length(&self) -> Option<usize> {
        None
    }

    /// Whether the model can be CALLED right now.
    ///
    /// `true` by default: a backend with no contention has nothing to report. The
    /// local Transformer overrides it, because its weights sit behind a mutex that a
    /// training run holds for minutes — and while that lock is held, `generate`
    /// returns an empty string after a bounded wait. The caller uses this to tell
    /// CONTENTION apart from a model that genuinely produced nothing, which is the
    /// difference between "busy" and "refusing to talk".
    fn is_available(&self) -> bool {
        true
    }

    /// Tokenize text into model token ids.
    fn tokenize(&self, text: &str) -> Vec<usize>;

    /// Detokenize model token ids back into text.
    fn detokenize(&self, ids: &[usize]) -> String;

    /// Continue generation from a prompt. Returns the *newly generated* text
    /// only (not the prompt). `max_new` is an upper bound on new tokens.
    fn generate(&self, prompt: &str, max_new: usize, temperature: f32) -> String;

    /// A confidence proxy in [0, 1] for the given text.
    ///
    /// NAMING WARNING — "confidence" means three different things here
    /// ---------------------------------------------------------------
    /// There are three quantities in this codebase called "confidence", and they
    /// are NOT interchangeable:
    ///
    ///   1. **This one** (`LanguageModel::confidence`) — a *model* quantity. For the
    ///      local Transformer it is the maximum softmax probability at the final
    ///      position: a real probability, but only a NEXT-TOKEN probability, so it
    ///      must not be read as "the answer as a whole is correct".
    ///      `ModelRouter::confidence` forwards whichever backend is active; a
    ///      backend with no honest probability to report contributes `0.0` rather
    ///      than an invented number.
    ///
    ///   2. **`BrainState::confidence`** (`brain/state.rs`) — a *state-estimate*
    ///      quantity: how strongly the current world/state estimate has been
    ///      reinforced by observations, decaying with a 300 s half-life. It has
    ///      nothing to do with any model output.
    ///
    ///   3. **`BrainReply::retrieval_strength`** (`brain/brain.rs`) — a *memory*
    ///      quantity: the best cosine similarity found during retrieval. This was
    ///      the one previously conflated with (1); it now has its own field so the
    ///      two can never be compared by accident.
    ///
    /// Callers must treat (1) as a heuristic, never as a calibrated probability.
    fn confidence(&self, text: &str) -> f32;
}

/// An embedding model: maps text into a dense vector for memory retrieval.
pub trait EmbeddingModel: Send + Sync {
    fn name(&self) -> &'static str;

    /// Dimensionality of the vectors produced by `embed`.
    fn dim(&self) -> usize;

    /// Embed text into a (typically L2-normalized) dense vector.
    fn embed(&self, text: &str) -> Vec<f32>;

    /// Cosine similarity between two embeddings produced by this model.
    fn cosine(&self, a: &[f32], b: &[f32]) -> f32 {
        if a.len() != b.len() || a.is_empty() {
            return 0.0;
        }
        let mut dot = 0.0f32;
        let mut na = 0.0f32;
        let mut nb = 0.0f32;
        for i in 0..a.len() {
            dot += a[i] * b[i];
            na += a[i] * a[i];
            nb += b[i] * b[i];
        }
        let denom = na.sqrt() * nb.sqrt();
        if denom < 1e-8 {
            0.0
        } else {
            dot / denom
        }
    }
}
