# Post-mortem: THE LOG CONVERSION SHADOW (draft — commit to MIGRATION_STATE.md on GREEN_LIGHT)

Class of error, not incident. Ready to paste once downstream is confirmed green.

## Signature (how it presents)
- Loss is a **deterministic, row-agnostic downscale** of the true value — every position is
  wrong by the *same* coefficient, so it looks like a modelling/architecture fault
  (8.987 -> 6.242, a 2.744-nat "entropy" gap) rather than a one-token arithmetic slip.
- Closed form: `loss_buggy = ln(2)*LSE + (1 - ln(2))*E[max] - E[logit_tgt]`
  => measured value **6.2423** vs 0.6931*8.9872 + 0.3069*E[max]; gap = (1-ln2)(LSE - E[max]).
- Gradients are silently poisoned too (dlogits = exp(lg - lse)/n inherits the wrong lse).

## The three legal forms (memorise this table)
| Intent | Correct | Silent mis-write |
|---|---|---|
| e^x                | `exp2f(x * 1.4426950f)` | `expf(x / 1.4426950f)` (= e^(x·ln2)) |
| ln(x)              | `logf(x)`  or  `log2f(x) / 1.4426950f` | **`logf(x) / 1.4426950f` (= ln2·ln x)** <-- this bug |
| log2(x)            | `log2f(x)` or  `logf(x) * 1.4426950f` | `log2f(x) * 1.4426950f` |

Rule: `1.4426950` may MULTIPLY an input to an exp2, or DIVIDE a log2 result. It must never
DIVIDE a logf result, and never divide an expf input.

## Why the existing gates all missed it
- **NVRTC compile gate**: numerically valid, standards-clean code — a type system cannot see a
  base shift. (It only catches syntax/arity; it passed 84,581 B of PTX happily.)
- **Per-layer differential (X-Ray)**: the CE head is *downstream* of every layer, so a
  12/12-layer PASS is fully consistent with a broken head.
- **Harness self-deception (this incident)**: the mirror fed `output_proj` (VOCAB×D) untransposed
  into `cpu_matmul` (needs D×VOCAB), and `cmp()` short-circuited on SIZE_MISMATCH so the head
  rows were never compared — the "evidence" was produced by a broken comparator.
- **Non-discriminating metric**: identity-vs-next-token differed by only 0.0009 nats, so the
  "GPU matches the BUGGY target" conclusion was noise dressed as a verdict.
- **Dead-buffer audit**: the target audit read `eng.ids`, which `forward` never wrote (it used a
  throwaway local). An audit must read the buffer the kernel *actually receives*.

## Gates that DO catch it (now in the repo, run before every push)
1. `t4_ascent/ce_arith_check.py` — float32 simulation of the kernel's own 256-thread strided
   tree reduction vs the scalar reference: FIXED 8.987266 vs 8.987265 (9.5e-7), BUGGY 6.236155
   (2.751 nats off). Every base conversion gets an arithmetic rehearsal, not a compile check.
2. `t4_ascent/nvrtc_check.py` — extracts `KERNELS`+`KERNELS2` exactly as `compile_kernels`
   concatenates them and compiles at compute_75 with the local CUDA 12.1 DLL.
3. Closed-form prediction before the push: state the number you expect (`~8.9866`) and the
   number a suspected bug would produce (`6.2423`); a run that lands on neither is a new class.
4. `cargo check --offline` (cudarc 0.19.10 vendored) for host-side refactors.

## Harness-integrity rules adopted
- A comparator must NEVER short-circuit on length mismatch — diff the common prefix.
- Any audit of "what the kernel received" must read the same buffer the kernel is handed.
- A hypothesis is only evidence if the alternatives are numerically separable at the tolerance
  used (choose targets/thresholds that actually discriminate).
- When a metric contradicts a proven-correct upstream (12/12 layers at 1e-7), suspect the
  metric before the architecture.

## Doctrinal one-liner
The T4 was never broken. A log2(e) divisor wearing a base-2 costume was sitting inside the
natural-log line, and three soft instruments agreed with it. Build instruments that can be
wrong out loud, and they stop lying.
