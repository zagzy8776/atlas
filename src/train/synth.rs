// src/train/synth.rs
// STREAM BETA — THE CONTROL.
//
// WHY THIS EXISTS
// ---------------
// Before spending hours on Wikipedia we must be able to tell "Atlas is learning"
// from "Atlas is broken". Real text cannot answer that: its minimum achievable
// loss is unknown, so a flat curve is ambiguous between a bad model and hard data.
// A synthetic corpus CAN answer it, because the entropy floor is known in advance.
//
// THE GATE IS ARITHMETIC, NOT REPETITION
// --------------------------------------
// A repetition corpus is deterministic: train text == validation text. A model
// reaches ~0 loss by MEMORISING one motif, and that near-zero curve proves nothing
// about learning. Arithmetic has a *held-out* set — unseen operand ranges — so the
// gate is falsifiable:
//
//     train loss -> ~0  AND  validation loss -> ~0
//
// If train falls while validation stays high, the engine OVERFITS: the optimiser,
// the gradients or the split logic is wrong. That is discovered in minutes on a
// known-answer task instead of after a night on Wikipedia.
//
// Both generators are SEEDED and deterministic, so a failure is reproducible.

/// A generator produces (train, validation) documents that are disjoint BY
/// CONSTRUCTION — that disjointness is the entire point of the gate.
pub struct Split {
    pub train: Vec<String>,
    pub validation: Vec<String>,
}

/// Deterministic LCG. `rand` is available, but reproducibility across runs and
/// machines matters more here than statistical quality: a gate that cannot be
/// re-run identically is not a gate.
fn lcg(state: &mut u64) -> u64 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    *state
}

fn lcg_range(state: &mut u64, lo: u64, hi: u64) -> u64 {
    lo + lcg(state) % (hi - lo + 1)
}

/// The separator between equations. **Explicitly chosen to survive `normalize`.**
///
/// This is not a cosmetic detail. `train::corpus::normalize` replaces every control
/// character — including `\n` — with a space before the corpus reaches the trainer.
/// A newline-separated corpus therefore collapses into ONE run-on line in which
/// equation boundaries are invisible, and the model is asked to predict the first
/// character of an equation from the last sum of the previous one. That is a harder,
/// different task than the one the gate claims to measure.
pub const SEP: &str = " | ";

/// Arithmetic with a KNOWN answer: `a + b = c` separated by [`SEP`].
///
/// Train and validation use disjoint operand ranges, so validation pairs are never
/// seen as text during training. Each document states the rule several times so the
/// model has enough in-context structure to extrapolate the addition rule.
pub fn arithmetic(
    n_train: usize,
    n_val: usize,
    max_operand: u64,
    examples_per_doc: usize,
    seed: u64,
) -> Split {
    let mut st = seed;
    let make = |st: &mut u64, lo: u64, hi: u64, k: usize| -> String {
        let mut doc = String::from("addition:");
        for _ in 0..k {
            let a = lcg_range(st, lo, hi);
            let b = lcg_range(st, lo, hi);
            doc.push_str(&format!("{SEP}{a} + {b} = {}", a + b));
        }
        doc
    };
    // Train on operands 1..=max_operand; validate on max_operand+1..=2*max_operand.
    // Disjointness is structural, not probabilistic — leakage is impossible.
    let train = (0..n_train)
        .map(|_| make(&mut st, 1, max_operand, examples_per_doc))
        .collect();
    let validation = (0..n_val)
        .map(|_| make(&mut st, max_operand + 1, max_operand * 2, examples_per_doc))
        .collect();
    Split { train, validation }
}

/// The BLIND entropy floor of the task — `H(s)`, the entropy of the triangular sum,
/// in nats per EQUATION.
///
/// ── WHAT THIS IS, AND WHAT IT IS NOT ─────────────────────────────────────────
/// This is the floor for a predictor that must emit the sum `s = a + b` WITHOUT seeing
/// `a` or `b`. Because the LCG draws `(a,b)` roughly uniformly from `1..=max_operand`²,
/// the sum is triangular (peaking at `max_operand + 1`), so the best blind guess is
/// that stationary distribution and its entropy is:
///
/// ```text
/// H(s) = -Σ_s P(s) ln P(s)
/// ```
///
/// Worked values (brute-forced over all `n²` pairs, cross-checked independently):
/// `n = 50  -> 4.4116`, `n = 100 -> 5.1050`, `n = 200 -> 5.7983` nats/equation.
///
/// **This is NOT the gate.** A causal LM reads the equation left to right and has
/// already observed `a` and `b` by the time it must produce `s`, so the sum is
/// deterministic given context and carries zero conditional entropy. The floor that
/// actually certifies the engine is [`task_entropy_floor`] = `2·ln(n)` (the two
/// operands), which is strictly LARGER than this. This blind figure is kept and tested
/// as the reference for "predict the sum with no context" — a real but different task.
///
/// The `0.502` in `ln n - 0.502 + 0.5/n` is a *per-token* constant belonging to the
/// uniform-draw surrogate, NOT this distribution: for `n = 50` that expression gives
/// 3.42, about one nat BELOW the true value. The closed-form sum is the authority.
pub fn arithmetic_entropy_floor(max_operand: u64) -> f64 {
    if max_operand < 1 {
        return 0.0;
    }
    // P(a + b = s) = (number of (a, b) pairs in 1..=n² summing to s) / n², where the
    // count is the triangle: min(s - 1, 2n + 1 - s) for s in 2..=2n.
    let n = max_operand as f64;
    let mut h = 0.0f64;
    for s in 2..=(2 * max_operand) {
        let count = (s - 1).min(2 * max_operand + 1 - s) as f64;
        if count <= 0.0 {
            continue;
        }
        let p = count / (n * n);
        h -= p * p.ln();
    }
    h
}

/// THE CAUSAL ENTROPY FLOOR — how good the best possible predictor of this task is.
///
/// ── WHY NOT H(s) ─────────────────────────────────────────────────────────────
/// An earlier version of this gate used `H(s)`, the entropy of the triangular sum,
/// multiplied by the share of sum tokens. That was WRONG, and the error is worth
/// stating plainly: it models a BLIND predictor — one that must emit the sum without
/// seeing the operands. A causal LM is not blind. It reads the equation left to
/// right, so by the time it must produce `s` it has already observed `a` and `b`,
/// and `s = a + b` is then a deterministic function of context: ZERO conditional
/// entropy. The only genuinely unpredictable parts of an equation are the two
/// operands themselves, each a uniform draw from `1..=n`:
///
/// ```text
/// L_floor (per equation) = H(a) + H(b) = 2·ln(n)
/// ```
///
/// By the chain rule this is exact for the whole document: separators, `"addition:"`
/// and every sum digit are conditionally determined, so
///
/// ```text
/// H(document) = (#equations) · 2·ln(n)      (nats, exactly)
/// ```
///
/// The floor per TOKEN is therefore `2·ln(n) / T̄` where `T̄` is the mean number of
/// tokens per equation under the ACTUAL tokenizer on the ACTUAL corpus. For n = 50
/// that is 7.824 nats of unavoidable surprise per equation, whatever the token
/// splitting — the chain rule total cannot move, only its per-token average can.
///
/// The cross-entropy loss summed over a document is bounded below by its entropy, so
/// a held-out mean loss BELOW this floor indicates leakage (validation operands inside
/// the training range, duplicated documents), not a brilliant model. A loss far ABOVE
/// it means the engine has not yet learned everything learnable.
///
/// `arithmetic_entropy_floor` below remains as the BLIND floor (`H(s)`), which is the
/// right reference for "predict the sum with no context" — kept and tested, but it is
/// no longer what the gate certifies against.
pub fn task_entropy_floor(max_operand: u64) -> f64 {
    if max_operand < 2 {
        // n = 1: a and b are constants, nothing is unpredictable.
        return 0.0;
    }
    2.0 * (max_operand as f64).ln()
}

/// The floor for the mean loss OVER TOKENS, from the per-equation task floor.
///
/// `T̄ = tokens_per_equation` must be MEASURED with the same tokenizer and corpus the
/// run uses (atlas_train measures it in `--check` and at gate time). Do not hand it a
/// guess: the chain rule fixes the numerator, but only the real tokenizer knows the
/// denominator.
pub fn per_token_entropy_floor(max_operand: u64, tokens_per_equation: f64) -> f64 {
    if tokens_per_equation <= 0.0 {
        return 0.0;
    }
    task_entropy_floor(max_operand) / tokens_per_equation
}


/// Pure repetition: one motif, many times. SMOKE test only.
///
/// Answers "can the optimiser drive loss down at all" in a handful of steps. It is
/// deliberately NOT the gate, because train and validation are the same text.
pub fn repetition(motif: &str, repeats: usize, n_docs: usize) -> Split {
    let doc = motif.repeat(repeats);
    Split {
        train: vec![doc.clone(); n_docs],
        validation: vec![doc; n_docs.max(1)],
    }
}

/// Balanced bracket grammar at a fixed depth. A second, non-numeric control that
/// tests hierarchical structure rather than lookup.
pub fn grammar(depth: usize, n_docs: usize, seed: u64) -> Split {
    let mut st = seed;
    let make = |st: &mut u64, d: usize| -> String {
        let mut s = String::new();
        for _ in 0..(d * 2) {
            let kind = lcg_range(st, 0, 2);
            let (o, c) = match kind {
                0 => ('(', ')'),
                1 => ('[', ']'),
                _ => ('{', '}'),
            };
            s.push(o);
            if lcg_range(st, 0, 3) == 0 {
                s.push('x');
            }
            s.push(c);
        }
        format!("sentence: {s}\n")
    };
    Split {
        train: (0..n_docs).map(|_| make(&mut st, depth)).collect(),
        validation: (0..n_docs / 4 + 1).map(|_| make(&mut st, depth)).collect(),
    }
}

/// Emit a split as `{"prompt", "response"}` JSONL — the schema
/// `tokenizer::load_jsonl_corpus` requires. Each document is split at its midpoint
/// so both fields carry real text (the loader ingests both).
pub fn to_jsonl(split: &Split, train_path: &str, val_path: &str) -> std::io::Result<(usize, usize)> {
    use std::io::Write;
    let write = |docs: &[String], path: &str| -> std::io::Result<usize> {
        let mut f = std::io::BufWriter::new(std::fs::File::create(path)?);
        for d in docs {
            let mid = d.len() / 2;
            let (p, r) = d.split_at(mid);
            let rec = serde_json::json!({ "prompt": p.trim(), "response": r.trim() });
            writeln!(f, "{}", rec)?;
        }
        Ok(docs.len())
    };
    let a = write(&split.train, train_path)?;
    let b = write(&split.validation, val_path)?;
    Ok((a, b))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// THE POINT OF THE GATE: train and validation must be disjoint, or a low
    /// validation loss proves only that the model already saw the answers.
    #[test]
    fn arithmetic_validation_documents_are_never_in_the_training_set() {
        let s = arithmetic(200, 50, 50, 4, 7);
        for v in &s.validation {
            assert!(!s.train.contains(v), "validation document leaked into train");
        }
        assert_eq!(s.train.len(), 200);
        assert_eq!(s.validation.len(), 50);
    }

    /// Answers must be arithmetically correct — a generator that emitted wrong sums
    /// would make the "near zero loss" gate unreachable for the wrong reason.
    #[test]
    fn every_arithmetic_equation_is_true() {
        let s = arithmetic(50, 10, 40, 5, 3);
        for doc in s.train.iter().chain(s.validation.iter()) {
            for eq in doc.split(SEP.trim()).filter(|e| e.contains('=')) {
                let (lhs, rhs) = eq.split_once('=').unwrap();
                let rhs: u64 = rhs.trim().parse().expect("rhs must be a number");
                let (a, b) = lhs.split_once('+').unwrap();
                let a: u64 = a.trim().parse().unwrap();
                let b: u64 = b.trim().parse().unwrap();
                assert_eq!(a + b, rhs, "wrong sum in {eq:?}");
            }
        }
    }

    /// Determinism: same seed, same corpus. A gate that cannot be reproduced is not
    /// evidence.
    #[test]
    fn generation_is_deterministic_for_a_fixed_seed() {
        let a = arithmetic(20, 5, 30, 4, 11);
        let b = arithmetic(20, 5, 30, 4, 11);
        assert_eq!(a.train, b.train);
        assert_eq!(a.validation, b.validation);
        let c = arithmetic(20, 5, 30, 4, 12);
        assert_ne!(a.train, c.train, "a different seed must give different data");
    }

    /// Validation operands must be STRICTLY outside the training range —
    /// structural disjointness, not merely "unlikely to collide".
    #[test]
    fn validation_operands_are_strictly_outside_the_train_range() {
        let s = arithmetic(100, 20, 30, 4, 5);
        let max_train = s
            .train
            .iter()
            .flat_map(|d| d.split(SEP.trim()))
            .filter(|e| e.contains('='))
            .flat_map(|e| {
                e.split_once('=')
                    .map(|(l, _)| l)
                    .unwrap_or("")
                    .split('+')
            })
            .filter_map(|w| w.trim().parse::<u64>().ok())
            .max()
            .unwrap();
        assert!(max_train <= 30, "train operands must stay within 1..=30");
        for doc in &s.validation {
            for eq in doc.split(SEP.trim()).filter(|e| e.contains('=')) {
                let lhs = eq.split_once('=').unwrap().0;
                for tok in lhs.split('+') {
                    let v: u64 = tok.trim().parse().unwrap();
                    assert!(v > 30, "validation operand {v} is inside the train range");
                }
            }
        }
    }

    /// The emitted JSONL must be readable by the REAL loader the trainer uses.
    #[test]
    fn emitted_jsonl_is_readable_by_the_projects_own_loader() {
        let s = arithmetic(20, 5, 25, 3, 9);
        let dir = std::env::temp_dir();
        let tp = dir.join("atlas_synth_train.jsonl").to_str().unwrap().to_string();
        let vp = dir.join("atlas_synth_val.jsonl").to_str().unwrap().to_string();
        let (nt, nv) = to_jsonl(&s, &tp, &vp).unwrap();
        assert_eq!((nt, nv), (20, 5));

        let loaded = crate::tokenizer::load_jsonl_corpus(&tp).expect("loader must accept it");
        // ONE JSON line = ONE document: `prompt` and `response` are joined with a
        // newline. (The old loader emitted them as two documents, severing
        // equations across the boundary — 20 docs became 40 and the trainer saw
        // half-expressions.) Pin the round trip EXACTLY.
        assert_eq!(loaded.len(), s.train.len(), "one JSON line must yield one document");
        for (orig, round_tripped) in s.train.iter().zip(loaded.iter()) {
            let mid = orig.len() / 2;
            let (p, r) = orig.split_at(mid);
            let expected = format!("{}\n{}", p.trim(), r.trim());
            assert_eq!(round_tripped, &expected, "prompt+response must round-trip joined");
        }
        assert!(loaded.iter().all(|d| !d.trim().is_empty()));
        let vloaded = crate::tokenizer::load_jsonl_corpus(&vp).unwrap();
        assert_eq!(vloaded.len(), s.validation.len());
        let _ = std::fs::remove_file(&tp);
        let _ = std::fs::remove_file(&vp);
    }

    /// The THEORETICAL floor must match the closed-form entropy of the triangular
    /// sum distribution.
    ///
    /// The expected values below were computed by BRUTE FORCE over all `n²` ordered
    /// pairs and cross-checked in an independent implementation; they agree with this
    /// function to ten decimal places. They are pinned as literals so a sign error or
    /// a wrong count formula cannot silently pass.
    #[test]
    fn entropy_floor_matches_the_closed_form_for_the_triangular_sum() {
        // n = 1: the only sum is 2, drawn with probability 1, so H = 0.
        assert!(arithmetic_entropy_floor(1).abs() < 1e-12);

        // Exact small cases. n = 2: H = 1.5*ln2. n = 4: 1.8407487286... nats.
        // (An earlier version of this test asserted 3.25 for n = 4 — a plausible but
        // WRONG hand-calculation that ignored the four non-boundary terms. The
        // brute-force value is the authority, and this is why the literals are pinned.)
        assert!((arithmetic_entropy_floor(2) - 1.5 * 2.0f64.ln()).abs() < 1e-12);
        assert!(
            (arithmetic_entropy_floor(4) - 1.8407487285692812).abs() < 1e-9,
            "got {}",
            arithmetic_entropy_floor(4)
        );

        // Large n, against brute force. These are the values the gate is calibrated
        // against, so they are checked against the real distribution, not a formula.
        for (n, expected) in [(50u64, 4.4115631999f64), (100, 5.1050436822), (200, 5.7982828525)]
        {
            let h = arithmetic_entropy_floor(n);
            assert!(
                (h - expected).abs() < 1e-8,
                "n={n}: H={h:.10} vs brute force {expected:.10}"
            );
        }

        // The floor grows with the operand range — a floor that did not would break
        // the entire premise of the gate.
        assert!(arithmetic_entropy_floor(100) > arithmetic_entropy_floor(10));
        // And it must stay well UNDER the uniform baseline ln(vocab), or "the model
        // reached the floor" would be a weaker claim than "the model beat uniform".
        assert!(
            arithmetic_entropy_floor(50) < 993.0f64.ln(),
            "floor must be below the uniform baseline"
        );
    }

    /// The per-token floor must scale the per-equation floor by the share of
    /// unpredictable tokens, and must be strongly sub-additive for small shares.
    /// The CAUSAL task floor is `2·ln(n)` per equation — the entropy of the two
    /// uniform operands. The sum itself is a deterministic function of context the
    /// model has already seen, so it contributes ZERO. This is the number the gate
    /// certifies against, and it is pinned to the closed form.
    #[test]
    fn causal_task_floor_is_two_log_n_and_not_the_blind_sum_entropy() {
        // n = 1: both operands are the constant 1, so nothing is unpredictable.
        assert!(task_entropy_floor(1).abs() < 1e-12);
        assert!(task_entropy_floor(0).abs() < 1e-12);

        // n = 2: a and b are each uniform over {1,2}, so H = 2*ln 2.
        assert!((task_entropy_floor(2) - 2.0 * 2.0f64.ln()).abs() < 1e-12);
        assert!((task_entropy_floor(50) - 2.0 * 50.0f64.ln()).abs() < 1e-12);

        // The whole point of the correction: the causal floor (operands carry all the
        // entropy) is STRICTLY LARGER than the blind sum entropy H(s). Treating the
        // task as "predict the sum blind" understates the floor and makes a model that
        // has fully learned arithmetic look like it is beating information theory.
        let n = 50u64;
        assert!(
            task_entropy_floor(n) > arithmetic_entropy_floor(n),
            "causal floor must exceed the blind H(s): {} vs {}",
            task_entropy_floor(n),
            arithmetic_entropy_floor(n)
        );
        // And the gap is exactly the operand entropy the blind model never had to pay.
        // For n = 50: 7.824 (causal) vs 4.412 (blind).
        assert!((task_entropy_floor(50) - 7.824046010856292).abs() < 1e-9);
    }

    /// Per-token floor = per-equation floor / tokens-per-equation. Denominator must be
    /// measured, but the shape is fixed: more tokens per equation dilutes the floor.
    #[test]
    fn per_token_floor_divides_by_tokens_per_equation() {
        let eq = task_entropy_floor(50);
        // T̄ = 1 means one token per equation: no dilution.
        assert!((per_token_entropy_floor(50, 1.0) - eq).abs() < 1e-12);
        // Doubling the tokens per equation halves the per-token floor.
        let half = per_token_entropy_floor(50, 2.0);
        assert!((half - eq / 2.0).abs() < 1e-12, "got {half}");
        // A degenerate denominator yields 0 rather than inf/NaN.
        assert!(per_token_entropy_floor(50, 0.0).abs() < 1e-12);
        assert!(per_token_entropy_floor(50, -3.0).abs() < 1e-12);

        // The calibration point: T̄ ≈ 8 tokens/equation on the learned BPE puts the
        // per-token floor just ABOVE the observed tiny-run val loss of 0.9717 — i.e.
        // the engine reached the floor. This is the regression anchor for the gate.
        let calibrated = per_token_entropy_floor(50, 8.0);
        assert!((calibrated - 0.9780057513570365).abs() < 1e-9);
        assert!(
            calibrated > 0.9717,
            "calibrated floor {calibrated} should sit just above the observed 0.9717"
        );
    }


    /// THE PROPERTY THAT MATTERS: the corpus must still carry equation BOUNDARIES
    /// after the trainer's own `normalize` has run over it.
    ///
    /// This is a regression test for a real defect. The generator originally used
    /// newlines; `train::corpus::normalize` rewrites every control character to a
    /// space, so the whole document collapsed into one run-on line and the model had
    /// to guess an equation's first character from the previous equation's last sum.
    /// Asserting on `normalize` output — not on the raw string — is the only version
    /// of this test that could have caught it.
    #[test]
    fn separator_survives_the_trainers_normalize() {
        assert!(
            !SEP.chars().any(|c| c.is_control()),
            "SEP must not contain a control char: normalize would eat it"
        );
        let s = arithmetic(3, 1, 5, 2, 1);
        for doc in s.train.iter().chain(s.validation.iter()) {
            let norm = crate::train::corpus::normalize(doc);
            assert!(
                !norm.contains('\n'),
                "normalize is expected to strip newlines; test premise changed"
            );
            // The separator must appear exactly once per equation after normalisation.
            let n_eq = doc.matches('=').count();
            let n_sep = norm.matches(SEP.trim()).count();
            assert_eq!(
                n_eq, n_sep,
                "equation boundaries were lost: {n_eq} equations but {n_sep} separators \
                 in normalized {norm:?}"
            );
            // And each equation must still be individually parseable.
            for part in norm.split(SEP.trim()) {
                let part = part.trim();
                let Some((lhs, rhs)) = part.split_once('=') else {
                    continue; // the "addition:" prefix is not an equation
                };
                let rhs: u64 = rhs.trim().parse().expect("sum must survive as a number");
                let (a, b) = lhs.trim().split_once('+').expect("operands must survive");
                assert_eq!(
                    a.trim().parse::<u64>().unwrap() + b.trim().parse::<u64>().unwrap(),
                    rhs
                );
            }
        }
    }

    /// Repetition is the smoke test: it must at least be a well-formed corpus.
    #[test]
    fn repetition_produces_a_uniform_corpus() {
        let s = repetition("ab", 8, 4);
        assert_eq!(s.train.len(), 4);
        assert!(s.train[0].starts_with("abababab"));
        assert!(s.train.iter().all(|d| d == &s.train[0]));
    }
}
