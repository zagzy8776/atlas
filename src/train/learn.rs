// src/train/learn.rs
// Learning proof harness.
//
// WHAT THIS PROVES, AND WHAT IT DOES NOT
// --------------------------------------
// It proves that training measurably improves the model on data it NEVER trained
// on: held-out (validation) cross-entropy falls and perplexity falls below the
// uniform baseline.
//
// It does NOT prove the model understands language. A lower loss on held-out
// text is evidence of learning; it is not evidence of comprehension, and this
// module never claims otherwise.
//
// Everything reported here is measured, not estimated.

use std::time::Instant;

use serde::{Deserialize, Serialize};

use crate::neural_network::{TransformerConfig, TransformerWeights};

use super::corpus::{mean_loss, perplexity, Corpus, Split};
use super::{train_on_batch, AdamW};

/// Measured before/after outcome of a training run.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LearningReport {
    pub model_params: usize,
    pub vocab_size: usize,
    pub train_documents: usize,
    pub validation_documents: usize,
    pub train_examples: usize,
    pub validation_examples: usize,
    pub steps: usize,
    pub batch_size: usize,

    /// Mean cross-entropy on the TRAIN split before and after.
    pub initial_train_loss: f32,
    pub final_train_loss: f32,
    /// Mean cross-entropy on the HELD-OUT split before and after.
    pub initial_val_loss: f32,
    pub final_val_loss: f32,

    pub initial_val_perplexity: f32,
    pub final_val_perplexity: f32,
    /// Perplexity of a uniform distribution over the vocabulary (`== vocab`).
    pub uniform_perplexity: f32,

    /// Percentage reduction in held-out loss.
    pub val_loss_reduction_pct: f32,
    pub wall_seconds: f32,
}

impl LearningReport {
    /// Did the model improve on data it never trained on, by a real margin?
    ///
    /// Demands a strictly lower held-out loss AND that the final perplexity beats
    /// the uniform baseline. Both must hold; either alone is not proof.
    pub fn learned(&self) -> bool {
        self.final_val_loss.is_finite()
            && self.initial_val_loss.is_finite()
            && self.final_val_loss < self.initial_val_loss
            && self.final_val_perplexity < self.uniform_perplexity
    }

    /// One-line human summary for logs and API responses.
    pub fn summary(&self) -> String {
        format!(
            "held-out loss {:.4} -> {:.4} ({:+.1}%), perplexity {:.1} -> {:.1} (uniform {:.1}); \
             train loss {:.4} -> {:.4}; {} steps in {:.1}s",
            self.initial_val_loss,
            self.final_val_loss,
            -self.val_loss_reduction_pct,
            self.initial_val_perplexity,
            self.final_val_perplexity,
            self.uniform_perplexity,
            self.initial_train_loss,
            self.final_train_loss,
            self.steps,
            self.wall_seconds,
        )
    }
}

/// Parameter count for a config (mirrors the benchmark's accounting).
pub fn param_count(c: &TransformerConfig) -> usize {
    let d = c.embed_dim;
    let per_layer = 2 * d + 4 * d * d + 3 * d * c.hidden_dim;
    c.vocab_size * d + c.num_layers * per_layer + d + c.vocab_size * d
}

/// Train on `raw` documents and MEASURE the before/after effect on held-out data.
///
/// The corpus split is leak-proof (see `corpus`), so the validation examples
/// share no document with training.
pub fn train_and_prove(
    raw: Vec<(String, String)>,
    cfg: TransformerConfig,
    seq_len: usize,
    steps: usize,
    lr: f32,
    batch_size: usize,
    seed: u64,
    val_frac: f32,
) -> LearningReport {
    let corpus = Corpus::build(raw, val_frac, 0.0, 0.0, 0);
    let mut w = TransformerWeights::new(cfg.clone());
    // Encode with the model's own tokenizer so the ids always match the weights.
    let tok = w.tokenizer.clone();

    let train = corpus.pack(Split::Train, |t| tok.encode(t), seq_len, seq_len);
    let val = corpus.pack(Split::Validation, |t| tok.encode(t), seq_len, seq_len);

    let initial_train_loss = mean_loss(&w, &train);
    let initial_val_loss = mean_loss(&w, &val);

    let mut opt = AdamW::new(lr).with_weight_decay(0.01);
    let batches = Corpus::batches(&train, batch_size, seed);

    let t0 = Instant::now();
    if !batches.is_empty() {
        for step in 0..steps {
            let batch = &batches[step % batches.len()];
            train_on_batch(&mut w, &mut opt, batch, lr, 1.0);
        }
    }
    let wall_seconds = t0.elapsed().as_secs_f32();

    let final_train_loss = mean_loss(&w, &train);
    let final_val_loss = mean_loss(&w, &val);

    let stats = corpus.stats();
    let uniform_perplexity = cfg.vocab_size as f32;
    let reduction = if initial_val_loss > 0.0 && initial_val_loss.is_finite() {
        ((initial_val_loss - final_val_loss) / initial_val_loss) * 100.0
    } else {
        0.0
    };

    LearningReport {
        model_params: param_count(&cfg),
        vocab_size: cfg.vocab_size,
        train_documents: stats.train,
        validation_documents: stats.validation,
        train_examples: train.len(),
        validation_examples: val.len(),
        steps,
        batch_size,
        initial_train_loss,
        final_train_loss,
        initial_val_loss,
        final_val_loss,
        initial_val_perplexity: perplexity(initial_val_loss),
        final_val_perplexity: perplexity(final_val_loss),
        uniform_perplexity,
        val_loss_reduction_pct: reduction,
        wall_seconds,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Real English prose. Each sentence is one document, so the leak-proof split
    /// holds out whole sentences the model never trains on.
    pub(crate) fn prose() -> Vec<(String, String)> {
        const S: &[&str] = &[
            "The river runs through the valley toward the sea.",
            "Morning light fell across the empty market square.",
            "She counted the coins twice before putting them away.",
            "The old bridge carried traffic for over a hundred years.",
            "Rain settled on the rooftops and stayed there all night.",
            "He learned to read the weather from the shape of the clouds.",
            "The train arrived late because of flooding on the eastern line.",
            "Children played football in the dusty street until sunset.",
            "The market opened early and closed when the last trader left.",
            "A small fire burned steadily beneath the cooking pot.",
            "They walked the long road home without speaking to each other.",
            "The teacher wrote the lesson on the board in careful letters.",
            "Every harvest brought new work and the same old arguments.",
            "The generator hummed through the night and failed at dawn.",
            "She kept the letters in a wooden box under the bed.",
            "The committee met on Tuesday and decided nothing at all.",
            "Water is heavier than most people expect it to be.",
            "The road turned sharply and disappeared behind the hills.",
            "He repaired the radio with a screwdriver and a great deal of patience.",
            "The city grew outward until it reached the edge of the desert.",
            "Music drifted from an open window on the second floor.",
            "The doctor explained the results slowly and without alarm.",
            "A single lamp lit the whole of the narrow corridor.",
            "The boat rocked gently while the fishermen mended their nets.",
            "Trade improved that year and the harbour was crowded again.",
            "She wrote down the numbers and checked them one more time.",
            "The building was older than anyone could remember.",
            "Heat rose from the road in slow unsteady waves.",
            "The engine started on the third attempt and ran smoothly after that.",
            "He kept his tools in order and knew where each one belonged.",
            "The argument continued long after everyone had forgotten its cause.",
            "Trees lined both sides of the road for several kilometres.",
            "She learned the trade from her mother and improved on it.",
            "The clock in the hall had stopped years before and nobody fixed it.",
            "Prices rose again in the spring and stayed high through the summer.",
            "A dog slept in the shade beside the closed shop door.",
            "The students finished the examination and waited outside.",
            "He measured the timber twice before making the first cut.",
            "The river flooded the lower fields and then withdrew.",
            "They stored the grain in sealed containers against the insects.",
            "The meeting ended without agreement but without anger either.",
            "Light from the window fell on the pages of the open book.",
            "The road was repaired in sections, so the traffic moved slowly.",
            "She asked the same question three times and received three answers.",
            "The workshop smelled of oil, sawdust and hot metal.",
            "A steady wind came off the water and cooled the afternoon.",
            "He wrote the report carefully, then rewrote the first paragraph.",
            "The village kept its own time and its own opinions.",
        ];
        S.iter().map(|s| (s.to_string(), "prose".to_string())).collect()
    }

    /// A deliberately small model so the proof runs inside the normal suite.
    fn proof_config() -> TransformerConfig {
        TransformerConfig {
            vocab_size: 260, // byte alphabet (0..=255) plus slack
            embed_dim: 48,
            hidden_dim: 128,
            seq_len: 16,
            num_layers: 2,
            num_heads: 4,
            head_dim: 12,
        }
    }

    /// THE LEARNING PROOF.
    ///
    /// Training must measurably reduce cross-entropy on held-out sentences the
    /// model never trains on, and beat the uniform baseline. If this fails, the
    /// system does not learn and nothing else in the roadmap matters.
    #[test]
    fn training_measurably_improves_held_out_text() {
        let r = train_and_prove(prose(), proof_config(), 16, 150, 0.03, 4, 7, 0.25);

        assert!(r.train_examples > 0, "no training examples packed");
        assert!(r.validation_examples > 0, "no held-out examples packed");
        assert!(
            r.train_documents > 0 && r.validation_documents > 0,
            "split is empty: {:?}",
            (r.train_documents, r.validation_documents)
        );

        // The initial loss must be plausibly near the uniform baseline, or the
        // "improvement" is not measuring what we think it is.
        assert!(
            r.initial_val_loss.is_finite() && r.initial_val_loss > 1.0,
            "initial loss suspiciously low: {}",
            r.initial_val_loss
        );

        assert!(
            r.final_train_loss < r.initial_train_loss,
            "train loss did not fall: {} -> {}",
            r.initial_train_loss,
            r.final_train_loss
        );
        assert!(
            r.final_val_loss < r.initial_val_loss,
            "HELD-OUT loss did not fall: {} -> {} (memorisation only?)",
            r.initial_val_loss,
            r.final_val_loss
        );
        assert!(
            r.final_val_perplexity < r.uniform_perplexity,
            "perplexity {} did not beat uniform {}",
            r.final_val_perplexity,
            r.uniform_perplexity
        );
        assert!(r.learned(), "learned() disagrees: {}", r.summary());
        assert!(
            r.val_loss_reduction_pct > 10.0,
            "improvement too small to call learning: {:.2}%",
            r.val_loss_reduction_pct
        );
    }

    /// Prints the full measured report. Run explicitly for the record:
    ///     cargo test --release -- --ignored --nocapture learn_proof_report
    #[test]
    #[ignore = "prints a learning report; run explicitly"]
    fn learn_proof_report() {
        let r = train_and_prove(prose(), proof_config(), 16, 600, 0.03, 4, 7, 0.25);
        println!("\n=== ATLAS learning report ===");
        println!("{}", r.summary());
        println!("{:#?}", r);
        println!("learned = {}\n", r.learned());
    }

    #[test]
    fn report_rejects_a_model_that_did_not_learn() {
        // Zero steps ⇒ no learning. `learned()` must be false, not optimistic.
        let r = train_and_prove(prose(), proof_config(), 16, 0, 0.03, 4, 7, 0.25);
        assert!(
            !r.learned(),
            "zero-step run must not report learning: {}",
            r.summary()
        );
    }

    #[test]
    fn param_count_is_in_the_expected_range() {
        let n = param_count(&proof_config());
        // Two vocabulary matrices (260*48*2 = 24,960) dominate this tiny model.
        assert!(n > 20_000 && n < 200_000, "unexpected param count {n}");
    }
}


