"""curve_report.py — read a captured ascent log and report what the model actually did.

WHY
---
The log is the only evidence a run produces, and "loss went down" is not a finding.
This turns raw lines into the four claims that matter:
  1. LEARNING or not (trained loss vs the ~ln(VOCAB)=8.987 uniform-guess floor),
  2. HOW FAR (epochs completed, LR schedule position),
  3. GENERALIZING or MEMORIZING (held-out curve vs trained curve, and WHERE the
     held-out minimum occurs — an overfitting run turns up after it),
  4. STABLE or not (grad-norm spikes, non-finite losses, VRAM, ms/step).

USAGE
    python curve_report.py <log.txt> [--yardstick data/corpus/wikitext_smoke_curve.json]
"""
import json
import os
import re
import sys

STEP_RE = re.compile(
    r"^step (\d+) epoch (\d+) loss ([\d.eE+-]+) lr ([\d.eE+-]+) grad_norm ([\d.eE+-]+) "
    r"ms (\d+) vram_mb (\d+) elapsed_min (\d+)"
)
VAL_RE = re.compile(r"^val step (\d+) loss ([\d.eE+-]+)")
DATA_RE = re.compile(
    r"^data segments_per_epoch (\d+) tokens_per_epoch (\d+) shard_tokens (\d+)"
    r"(?: val_segments (\d+) val_tokens (\d+))?"
)
RESUME_RE = re.compile(r"^RESUMED from (\S+) at step (\d+)")
PARITY_RE = re.compile(r"^resume_parity gpu ([\d.eE+-]+) cpu ([\d.eE+-]+) abs_diff ([\d.eE+-]+)")
SESSION_RE = re.compile(r"^SESSION_PARAMS (\{.*\})")


def scalar(text, key, cast=float):
    m = re.search(rf"^{key} (.+)$", text, re.M)
    if not m:
        return None
    try:
        return cast(m.group(1).strip())
    except ValueError:
        return m.group(1).strip()


def main():
    args = sys.argv[1:]
    if not args:
        raise SystemExit(__doc__)
    log = open(args[0], encoding="utf-8", errors="replace").read()
    yard = None
    if "--yardstick" in args:
        yp = args[args.index("--yardstick") + 1]
        if os.path.exists(yp):
            yard = json.load(open(yp, encoding="utf-8"))

    steps = []
    seen = set()
    for line in log.splitlines():
        m = STEP_RE.match(line.strip())
        if m:
            # The captured kernel log contains the streamed lines AND the harness's
            # final echo of the whole block, so every step line appears twice. Keep
            # the first occurrence of each step.
            if m.group(1) in seen:
                continue
            seen.add(m.group(1))
            steps.append({
                "step": int(m.group(1)), "epoch": int(m.group(2)), "loss": float(m.group(3)),
                "lr": float(m.group(4)), "gn": float(m.group(5)), "ms": int(m.group(6)),
                "vram": int(m.group(7)), "min": int(m.group(8)),
            })
    vals = []
    vseen = set()
    for line in log.splitlines():
        m = VAL_RE.match(line.strip())
        if m and m.group(1) not in vseen:
            vseen.add(m.group(1))
            vals.append((int(m.group(1)), float(m.group(2))))

    print("=" * 78)
    print(f"LOG {args[0]}  ({len(log):,} chars, {len(steps)} step lines, {len(vals)} val lines)")
    ms = SESSION_RE.search(log)
    if ms:
        print(f"SESSION {ms.group(1)}")
    dm = DATA_RE.search(log)
    nseg = int(dm.group(1)) if dm else None
    if dm:
        extra = f" | val_segments {dm.group(4)} val_tokens {dm.group(5)}" if dm.group(4) else ""
        print(f"SHARD {dm.group(3)} tokens | segments/epoch {nseg} | "
              f"tokens/epoch {dm.group(2)}{extra}")
    rm = RESUME_RE.search(log)
    if rm:
        print(f"RESUMED at step {rm.group(2)} from {rm.group(1)}")
    pm = PARITY_RE.search(log)
    if pm:
        print(f"RESUME_PARITY gpu {pm.group(1)} cpu {pm.group(2)} diff {pm.group(3)} "
              f"{'OK' if 'RESUME_PARITY_OK' in log else 'FAIL'}")
    if not steps:
        print("NO TRAINING STEP LINES IN LOG — nothing to report.")
        print("=" * 78)
        return

    first, last = steps[0], steps[-1]
    print("-" * 78)
    if nseg:
        print(f"steps_ran {scalar(log, 'steps_ran', int)}  final_step "
              f"{scalar(log, 'final_step', int)}  epochs {(last['step'] + 1) / nseg:.2f}")
    print(f"train  first {first['loss']:.4f} @step {first['step']}  ->  last {last['loss']:.4f} "
          f"@step {last['step']}   (uniform-guess floor ~8.9872)")
    print(f"       best {scalar(log, 'loss_best')}   delta {scalar(log, 'loss_delta')}")
    if vals:
        vmin = min(vals, key=lambda t: t[1])
        print(f"val    first {vals[0][1]:.4f} @step {vals[0][0]}  ->  last {vals[-1][1]:.4f} "
              f"@step {vals[-1][0]}   min {vmin[1]:.4f} @step {vmin[0]}")
    print(f"lr     first {first['lr']:.3e} -> last {last['lr']:.3e}   grad_norm max "
          f"{scalar(log, 'grad_norm_max')}   nonfinite {scalar(log, 'nonfinite_losses', int)}")
    print(f"speed  mean {scalar(log, 'time_per_step_mean_ms', int)} ms/step   last "
          f"{scalar(log, 'time_per_step_last_ms', int)} ms   VRAM {last['vram']} MB   "
          f"stopped_early {scalar(log, 'stopped_early')}")

    print("-" * 78)
    print("CURVE (sampled: ~20 rows, train with the nearest held-out point)")
    every = max(1, len(steps) // 20)
    tol = max(1, (nseg or 1) // 40)
    shown = steps[::every]
    if shown[-1] is not steps[-1]:
        shown = shown + [steps[-1]]
    for s in shown:
        near = [v for v in vals if abs(v[0] - s["step"]) <= tol]
        vs = f"  val {near[-1][1]:>8.4f}" if near else ""
        print(f"  step {s['step']:>6}  epoch {s['epoch']:>2}  loss {s['loss']:>8.4f}  "
              f"lr {s['lr']:.2e}  gn {s['gn']:>7.3f}{vs}")

    print("-" * 78)
    # Loss alone cannot separate "not learning" from "not yet given enough learning
    # rate". A 58.5M-parameter model cannot leave 8.987 on 35 warmup steps at
    # lr <= 5e-5, and calling that a failure would be a false negative of the
    # reporter rather than a finding about the engine. So measure the budget the
    # optimiser actually spent: mean logged lr x steps taken.
    exposure = (sum(s["lr"] for s in steps) / len(steps)) * (last["step"] + 1)
    print(f"LR EXPOSURE ~{exposure:.3e} (mean logged lr x steps). The CPU yardstick spent "
          f"~2.5e-01 over 500 steps;")
    print("  below ~1e-02 no 58.5M-parameter model can be expected to leave ~8.987, so a "
          "short warmup prefix is NOT a learning verdict.")
    if scalar(log, "nonfinite_losses", int):
        print("VERDICT NON-FINITE LOSSES PRESENT — investigate before scaling")
    if last["loss"] < 7.0:
        print(f"VERDICT LEARNING: trained loss {first['loss']:.3f} -> {last['loss']:.3f} "
              f"(uniform-guess floor 8.987)")
    elif exposure < 1e-2:
        print(f"VERDICT TOO EARLY TO JUDGE: {first['loss']:.3f} -> {last['loss']:.3f} at only "
              f"~{exposure:.1e} of LR exposure — this is a schedule prefix, not a result")
    else:
        print(f"VERDICT NOT LEARNING: {first['loss']:.3f} -> {last['loss']:.3f} at "
              f"~{exposure:.1e} of LR exposure — the floor is ~8.987 with real budget spent; "
              f"check the LR schedule and the data stream")
    if vals:
        best = min(vals, key=lambda t: t[1])
        tail = vals[len(vals) // 2:]
        if min(tail, key=lambda t: t[1])[1] > best[1] + 1e-4:
            print(f"VERDICT MEMORIZING: held-out loss turned UP after step {best[0]} "
                  f"(best {best[1]:.4f}, now {vals[-1][1]:.4f})")
        else:
            print(f"VERDICT GENERALIZING: held-out loss still falling at the end "
                  f"({vals[0][1]:.4f} -> {vals[-1][1]:.4f}, best {best[1]:.4f}) — "
                  f"budget-limited, not capacity-limited")
        print(f"VERDICT train-minus-val gap at the end: {last['loss'] - vals[-1][1]:+.4f}")

    if yard:
        cfg = yard.get("config", {}) or {}
        rep = yard.get("report", {}) or {}
        pts = yard.get("curve") or yard.get("points") or yard.get("steps") or []
        key = [p for p in pts if isinstance(p, dict) and "loss" in p]
        print("-" * 78)
        print("YARDSTICK — a CPU run on the SAME corpus and vocab. A scale reference for 'what")
        print("learning looks like here', NOT a like-for-like step match (that model was ~1.4M")
        print("parameters against this one's 58.5M, with a different batch geometry):")
        if cfg:
            print(f"  config  vocab {cfg.get('vocab_size')} d {cfg.get('embed_dim')} "
                  f"hidden {cfg.get('hidden_dim')} layers {cfg.get('num_layers')} "
                  f"seq {cfg.get('seq_len')} batch {cfg.get('batch_size')} "
                  f"steps {cfg.get('steps')}")
        if rep:
            print(f"  report  start {rep.get('theoretical_start_loss')} -> train "
                  f"{rep.get('final_train_loss')} / val {rep.get('final_val_loss')} "
                  f"(val ppl {rep.get('final_val_perplexity')}) in {rep.get('steps_run')} steps")
        for p in key[:8]:
            print(f"  step {p.get('step')!s:>5}  loss {p['loss']:.4f}")
    print("=" * 78)


if __name__ == "__main__":
    main()
