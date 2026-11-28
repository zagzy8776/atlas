// src/train/optimizer.rs
// AdamW optimizer.
//
// The update is applied per-tensor over a flat list of parameter vectors that
// the caller supplies in the SAME ORDER as the matching gradient list. State
// (first/second moments) is keyed by tensor index so the layout never has to be
// flattened by hand.

/// AdamW with bias correction + decoupled weight decay.
///
/// `Serialize`/`Deserialize` exist so the OPTIMIZER STATE can be checkpointed, not
/// just the weights. The first/second moments and the step counter `t` carry the
/// run's momentum; losing them on a restart makes the next call an aggressive
/// sign-step (bias correction restarts at t=1), which damages training. Any
/// session-limited or preemptible environment (Kaggle, Colab, spot instances)
/// requires this to be persistable.
#[derive(serde::Serialize, serde::Deserialize)]
pub struct AdamW {
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    weight_decay: f32,
    t: u32,
    state: Vec<(Vec<f32>, Vec<f32>)>,
}

impl AdamW {
    /// AdamW with the conventional defaults: β₁=0.9, **β₂=0.999**, ε=1e-8, wd=0.01.
    ///
    /// β₂=0.999 second-moment averaging spans ~1000 steps. Large-batch transformer
    /// pretraining targets a SHORTER window (β₂=0.98 ≈ 50 steps) so the update
    /// tracks the current gradient scale instead of a long-stale running average.
    /// That is not a detail we are allowed to "remember": use [`AdamW::with_beta2`]
    /// (or [`AdamW::new_with_beta2`]) to command it, and the driver asserts the value
    /// actually reached the moments.
    pub fn new(lr: f32) -> Self {
        Self {
            lr,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 0.01,
            t: 0,
            state: Vec::new(),
        }
    }

    /// Construct with an explicit β₂ in one call — the form a config-driven driver
    /// wants, so the value cannot be silently dropped between construction and use.
    pub fn new_with_beta2(lr: f32, beta2: f32) -> Self {
        Self::new(lr).with_beta2(beta2)
    }

    /// Set β₂ (second-moment decay). Rejects values outside `(0, 1)`: a β₂ of 1.0
    /// freezes the denominator at its initial zero and a β₂ of 0.0 discards all
    /// history, so both are configuration errors, not tunables.
    ///
    /// # Panics
    /// Panics if `beta2` is not finite or not in `(0, 1)`.
    pub fn with_beta2(mut self, beta2: f32) -> Self {
        assert!(
            beta2.is_finite() && beta2 > 0.0 && beta2 < 1.0,
            "beta2 must be in (0, 1), got {beta2}"
        );
        self.beta2 = beta2;
        self
    }

    /// The β₂ actually in use. Exposed so a test can assert the configured value
    /// reached the optimizer instead of trusting that it did.
    pub fn beta2(&self) -> f32 {
        self.beta2
    }

    pub fn beta1(&self) -> f32 {
        self.beta1
    }

    pub fn eps(&self) -> f32 {
        self.eps
    }

    pub fn weight_decay(&self) -> f32 {
        self.weight_decay
    }

    /// The second-moment estimate for tensor `tensor`, element `i`.
    ///
    /// This is the observable proof that β₂ is being APPLIED: two optimizers that
    /// differ only in β₂ must produce different `v` after one identical step.
    pub fn second_moment(&self, tensor: usize, i: usize) -> Option<f32> {
        self.state.get(tensor).map(|(_, v)| v[i])
    }

    pub fn first_moment(&self, tensor: usize, i: usize) -> Option<f32> {
        self.state.get(tensor).map(|(m, _)| m[i])
    }

    pub fn with_weight_decay(mut self, wd: f32) -> Self {
        self.weight_decay = wd;
        self
    }

    pub fn lr(&self) -> f32 {
        self.lr
    }

    pub fn set_lr(&mut self, lr: f32) {
        self.lr = lr;
    }

    pub fn step_count(&self) -> u32 {
        self.t
    }

    /// Persist the optimizer state (moments, step counter, hyper-parameters) so a
    /// restarted process RESUMES the same run instead of starting a new one.
    pub fn save_to_file(&self, path: &str) -> std::io::Result<()> {
        let bytes = bincode::serialize(self)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e.to_string()))?;
        std::fs::write(path, bytes)
    }

    /// Load a checkpoint written by [`AdamW::save_to_file`].
    pub fn load_from_file(path: &str) -> std::io::Result<Self> {
        let bytes = std::fs::read(path)?;
        bincode::deserialize(&bytes)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e.to_string()))
    }

    /// Apply one update. `params` and `grads` must be the same length and each
    /// pair the same shape. Returns the L2 norm of the applied update.
    pub fn step(&mut self, params: Vec<&mut Vec<f32>>, grads: Vec<&Vec<f32>>, lr: f32) -> f32 {
        self.t += 1;
        if self.state.len() != params.len() {
            self.state = params
                .iter()
                .map(|p| (vec![0.0f32; p.len()], vec![0.0f32; p.len()]))
                .collect();
        }
        let bc1 = 1.0 - self.beta1.powi(self.t as i32);
        let bc2 = 1.0 - self.beta2.powi(self.t as i32);
        let mut sq = 0.0f32;

        for (i, (p, gr)) in params.into_iter().zip(grads.into_iter()).enumerate() {
            let (m, v) = &mut self.state[i];
            if m.len() != p.len() || gr.len() != p.len() {
                continue;
            }
            for j in 0..p.len() {
                let g = gr[j];
                if !g.is_finite() {
                    continue;
                }
                m[j] = self.beta1 * m[j] + (1.0 - self.beta1) * g;
                v[j] = self.beta2 * v[j] + (1.0 - self.beta2) * g * g;
                // Bias-corrected moments (bc1/bc2 → 1 as t grows).
                let mh = m[j] / bc1;
                let vh = v[j] / bc2;
                // Decoupled weight decay (AdamW).
                let upd = mh / (vh.sqrt() + self.eps) + self.weight_decay * p[j];
                p[j] -= lr * upd;
                sq += upd * upd;
            }
        }
        sq.sqrt()
    }
}

/// Linear warmup → cosine decay schedule.
pub fn lr_at(step: u32, base_lr: f32, warmup: u32, total: u32) -> f32 {
    if warmup > 0 && step < warmup {
        return base_lr * (step as f32 + 1.0) / warmup as f32;
    }
    if total <= warmup {
        return base_lr;
    }
    let progress = (step - warmup) as f32 / (total - warmup) as f32;
    let progress = progress.min(1.0);
    0.5 * base_lr * (1.0 + (std::f32::consts::PI * progress).cos())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adamw_moves_params_toward_zero_gradient() {
        let mut p = vec![1.0f32; 4];
        let g = vec![0.0f32; 4];
        let mut opt = AdamW::new(0.1).with_weight_decay(0.1);
        opt.step(vec![&mut p], vec![&g], 0.1);
        // With zero grad, only decoupled weight decay applies → p shrinks.
        assert!(p.iter().all(|&v| v < 1.0 && v > 0.0), "p={p:?}");
    }

    #[test]
    fn adamw_reduces_a_simple_quadratic() {
        // Minimise (p - 3)^2 → gradient 2(p-3); p should approach 3.
        let mut p = vec![0.0f32];
        let mut opt = AdamW::new(0.05).with_weight_decay(0.0);
        for _ in 0..600 {
            let g = vec![2.0 * (p[0] - 3.0)];
            opt.step(vec![&mut p], vec![&g], 0.05);
        }
        assert!((p[0] - 3.0).abs() < 0.2, "p={}", p[0]);
    }

    #[test]
    fn lr_schedule_warms_up_then_decays() {
        assert!(lr_at(0, 1.0, 10, 100) < 1.0);
        assert!((lr_at(9, 1.0, 10, 100) - 1.0).abs() < 1e-6);
        assert!(lr_at(100, 1.0, 10, 100) < 0.05);
        assert!(lr_at(55, 1.0, 10, 100) > lr_at(90, 1.0, 10, 100));
    }

    #[test]
    fn non_finite_gradients_are_ignored() {
        let mut p = vec![1.0f32];
        let g = vec![f32::NAN];
        let mut opt = AdamW::new(0.1).with_weight_decay(0.0);
        opt.step(vec![&mut p], vec![&g], 0.1);
        assert_eq!(p[0], 1.0);
    }

    /// THE POINT OF THE CHECKPOINT: resuming must be numerically IDENTICAL to never
    /// having stopped — same moments, same step counter, same parameters. Without
    /// this, every session boundary (Kaggle 12 h, Colab, spot instances) would
    /// restart Adam's bias correction and turn the next call into a sign-step.
    #[test]
    fn optimizer_checkpoint_resumes_the_same_run() {
        let start = || vec![vec![0.5f32; 4], vec![-0.25f32; 3]];
        let grad = || vec![vec![0.1f32, 0.2, 0.3, 0.4], vec![0.05f32, -0.1, 0.2]];

        // Uninterrupted: 4 steps straight through.
        let mut straight = start();
        let mut a = AdamW::new(0.01);
        for _ in 0..4 {
            let g = grad();
            let p: Vec<&mut Vec<f32>> = straight.iter_mut().collect();
            let gr: Vec<&Vec<f32>> = g.iter().collect();
            a.step(p, gr, 0.01);
        }

        // Interrupted at 2 steps: checkpoint, DROP the optimizer, reload, continue.
        let mut resumed = start();
        let mut b = AdamW::new(0.01);
        for _ in 0..2 {
            let g = grad();
            let p: Vec<&mut Vec<f32>> = resumed.iter_mut().collect();
            let gr: Vec<&Vec<f32>> = g.iter().collect();
            b.step(p, gr, 0.01);
        }
        let path = std::env::temp_dir().join("atlas_optimizer_roundtrip.bin");
        let path = path.to_str().unwrap().to_string();
        b.save_to_file(&path).expect("optimizer save");
        let mut b = AdamW::load_from_file(&path).expect("optimizer load");
        let _ = std::fs::remove_file(&path);
        assert_eq!(b.step_count(), 2, "step counter must survive the round-trip");

        for _ in 0..2 {
            let g = grad();
            let p: Vec<&mut Vec<f32>> = resumed.iter_mut().collect();
            let gr: Vec<&Vec<f32>> = g.iter().collect();
            b.step(p, gr, 0.01);
        }

        assert_eq!(
            straight, resumed,
            "a checkpointed/resumed run must match the uninterrupted run bit-for-bit"
        );
    }
}
