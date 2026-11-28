"""voice_noise.py — measure the SAMPLING NOISE FLOOR of the voice metrics.

WHY THIS EXISTS
---------------
A 96-token utterance is ONE draw. The C->D delta table showed in_lexicon_rate falling
4.75 points — but with ~52 words per sample, is that a property of the CHECKPOINT or just
of the DRAW? Without an answer, "Phase D got worse" is folklore.

This holds the checkpoint FIXED and varies ONLY `ATLAS_SEED`, so the sole thing that moves
is the sample. Same prompt, same temperature, same top-p, same length. It reports the
seed-to-seed spread of each metric and then states, explicitly, whether the observed
checkpoint-to-checkpoint delta EXCEEDS that spread.

It is deliberately generic: point it at any ATLASCKPT1 file.

USAGE
    python voice_noise.py --ckpt <atlas_ckpt.bin> --label noise_c [--seeds 1,2,3,4]
                          [--gen 96] [--prompt 128]
"""
import json
import os
import statistics
import subprocess
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

TOOLS = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(TOOLS)
EXE = os.path.join(TOOLS, "target", "release", "t4_ascent.exe")
SHARD = os.path.join(BASE, "data", "corpus", "wikitext103.shard.bin")
VOCAB = os.path.join(BASE, "data", "tok8000", "atlas_vocab.txt")

sys.path.insert(0, TOOLS)
import voice_capture  # noqa: E402
import voice_report  # noqa: E402

METRICS = ("in_lexicon_rate", "oov_rate", "distinct_3", "mean_word_len",
           "max_repeat_run", "at_hyphen_per_100w", "year_in_parens")


def all_keys(per):
    """Every metric that is numeric in EVERY draw — METRICS first for stable display order.

    Deliberately NOT a hand-maintained list: `bare_years` was flagged as a 'significant'
    delta by the split-half screen, but it was absent from METRICS, so the empirical floor
    could not rebut it. A floor that only covers the metrics you remembered is not a floor.
    """
    seen = {k for m in per.values() for k in m}
    extra = sorted(k for k in seen if k not in METRICS
                   and all(isinstance(m.get(k), (int, float)) for m in per.values()))
    return [k for k in METRICS if k in seen] + extra


def spread_of(per, keys):
    """mean / sd / min / max / range per metric across the draws."""
    out = {}
    for k in keys:
        vals = [m[k] for m in per.values() if isinstance(m.get(k), (int, float))]
        if len(vals) < 2:
            continue
        out[k] = {"mean": round(statistics.mean(vals), 4),
                  "sd": round(statistics.stdev(vals), 4),
                  "min": min(vals), "max": max(vals),
                  "range": round(max(vals) - min(vals), 4)}
    return out


def opt(name, default=None):
    a = sys.argv[1:]
    return a[a.index(name) + 1] if name in a else default


def run_once(ckpt, seed, gen, prompt):
    env = dict(os.environ)
    env.update({
        "ATLAS_GENERATE": "1", "ATLAS_CKPT": ckpt, "ATLAS_SHARD": SHARD,
        "ATLAS_VOCAB": VOCAB, "ATLAS_PROMPT_TOKENS": str(prompt),
        "ATLAS_GEN_TOKENS": str(gen), "ATLAS_TEMPERATURE": "0.9",
        "ATLAS_TOP_P": "0.95", "ATLAS_SEED": str(seed),
    })
    r = subprocess.run([EXE], capture_output=True, text=True, encoding="utf-8",
                       errors="replace", env=env, timeout=7200)
    return (r.stdout or "") + (r.stderr or "")


def main():
    ckpt = opt("--ckpt")
    label = opt("--label", "noise")
    seeds = [int(s) for s in opt("--seeds", "1,2,3,4").split(",")]
    gen = int(opt("--gen", "96"))
    prompt = int(opt("--prompt", "128"))
    from_path = opt("--from")
    if not from_path and (not ckpt or not os.path.exists(ckpt)):
        print("ERROR: --ckpt must point at an existing ATLASCKPT1 file "
              "(or pass --from to recompute from stored draws)")
        return 2

    lex = voice_report.load_or_build_lexicon()
    per = {}
    if from_path:
        # The raw draws are preserved in the ledger, so the summary is RECOMPUTABLE. That
        # matters: the first run's summary omitted bare_years, and re-deriving is seconds
        # instead of re-generating for an hour.
        with open(from_path, encoding="utf-8") as fh:
            prev = json.load(fh)
        per = prev.get("per_seed", {})
        ckpt = prev.get("ckpt", ckpt)
        print(f"RECOMPUTING from {len(per)} stored draws in {os.path.basename(from_path)} "
              f"— no generation re-run")
    else:
        for seed in seeds:
            log = run_once(ckpt, seed, gen, prompt)
            rec = voice_capture.capture(log, f"{label}_s{seed}", "stdout")
            if not rec["complete"]:
                print(f"seed {seed}: INCOMPLETE {rec['missing']}")
                continue
            m = voice_report.measure(rec["text"], lex)
            per[seed] = m
            print(f"seed {seed}: words={m['words']} in_lex={m['in_lexicon_rate']} "
                  f"oov={m['oov_rate']} d3={m['distinct_3']} @-@={m['at_hyphen_per_100w']}")

    if len(per) < 2:
        print("VOICE_NOISE_UNDECIDED (fewer than 2 usable draws)")
        return 1

    print("-" * 78)
    print(f"SEED-TO-SEED SPREAD ({len(per)} draws, checkpoint HELD FIXED)")
    spread = spread_of(per, all_keys(per))
    for k, s in spread.items():
        print(f"  {k:22} mean {s['mean']:>8}  sd {s['sd']:>8.4f}  range {s['range']:>8.4f}")
    out = os.path.join(TOOLS, "voice_ledger", f"{label}_noise.json")
    with open(out, "w", encoding="utf-8") as fh:
        json.dump({"ckpt": ckpt, "seeds": seeds, "per_seed": per, "spread": spread},
                  fh, indent=2)
    print(f"VOICE_NOISE_WROTE {out}")
    print("VOICE_NOISE_OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
