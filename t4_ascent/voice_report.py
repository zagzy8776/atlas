"""voice_report.py — a QUANTITATIVE instrument for the model's speech.

WHY THIS EXISTS
---------------
"We can see syntax expanding" is a claim, not an observation. To make EVOLUTIONARY
TRACKING real, each utterance must reduce to numbers that a later checkpoint can be
compared against mechanically. This computes those numbers.

THE HONESTY RULES BUILT IN
  * The lexicon is built from a BOUNDED SAMPLE of the corpus, and the sample size is
    printed WITH the result. An OOV rate computed against an unstated sample is not a
    measurement.
  * "in_lexicon" means the word occurs >= `min_count` times in that sample. It is NOT
    a claim that the word is valid English — a corpus word can be a proper noun or a
    typo. The metric is a proxy for "the model reached for something it has seen",
    and it is labelled as such.
  * A metric is only evidence if it SEPARATES its alternatives. `voice_selftest.py`
    therefore grades this instrument against texts that are known to differ.

USAGE
    python voice_report.py <voice.json> [<voice.json> ...]     # table
    python voice_report.py --compare A.json B.json             # delta, with direction
    python voice_report.py <voice.json> --json                 # machine-readable
"""
import concurrent.futures  # noqa: F401  (kept for parity with sibling tooling)
import hashlib
import json
import os
import re
import sys
from collections import Counter

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CORPUS = os.path.join(BASE, "data", "corpus", "wikitext103.jsonl")
LEXICON = os.path.join(BASE, "data", "tok8000", "corpus_lexicon.json")
SAMPLE_BYTES = 64 << 20   # bounded sample; printed with every result
MIN_COUNT = 3
LEX_CAP = 400_000

WORD_RE = re.compile(rb"[A-Za-z]{2,}")
TEXT_WORD_RE = re.compile(r"[A-Za-z']+")
YEAR_PAREN_RE = re.compile(r"\(\s*(1[89]\d\d|20\d\d)\s*\)")


def opt(name, default=None):
    a = sys.argv[1:]
    return a[a.index(name) + 1] if name in a else default


def has(flag):
    return flag in sys.argv[1:]


def build_lexicon(corpus_path, sample_bytes, min_count):
    """Stream a bounded prefix of the corpus and count word forms.

    A chunk boundary can fall inside a word, so the trailing alpha run is held back
    and prepended to the next chunk — otherwise the sample would invent truncated
    word forms (and an OOV metric built on invented words is self-defeating)."""
    counts = Counter()
    read = 0
    carry = b""
    with open(corpus_path, "rb") as fh:
        while read < sample_bytes:
            chunk = fh.read(min(4 << 20, sample_bytes - read))
            if not chunk:
                break
            read += len(chunk)
            buf = carry + chunk
            m = re.search(rb"[A-Za-z]+$", buf)
            if m:
                carry = m.group()
                buf = buf[: m.start()]
            else:
                carry = b""
            for m in WORD_RE.finditer(buf):
                counts[m.group().lower()] += 1
    words = {w.decode("ascii"): c for w, c in counts.items() if c >= min_count}
    if len(words) > LEX_CAP:
        top = sorted(words.items(), key=lambda kv: -kv[1])[:LEX_CAP]
        words = dict(top)
    return {"sample_bytes": read, "min_count": min_count,
            "distinct_forms": len(counts), "words": words}


def load_or_build_lexicon(rebuild=False):
    if os.path.exists(LEXICON) and not rebuild:
        with open(LEXICON, encoding="utf-8") as fh:
            return json.load(fh)
    lex = build_lexicon(CORPUS, SAMPLE_BYTES, MIN_COUNT)
    os.makedirs(os.path.dirname(LEXICON), exist_ok=True)
    with open(LEXICON, "w", encoding="utf-8") as fh:
        json.dump(lex, fh)
    return lex


def measure(text, lexicon):
    """Reduce one utterance to comparable numbers."""
    words = TEXT_WORD_RE.findall(text)
    lw = [w.lower() for w in words]
    n = len(words)
    lex = lexicon["words"]
    in_lex = sum(1 for w in lw if w in lex)

    def distinct(k):
        if n < k:
            return None
        grams = [tuple(lw[i:i + k]) for i in range(n - k + 1)]
        return len(set(grams)) / len(grams)

    run = best = 1 if n else 0
    for i in range(1, n):
        run = run + 1 if lw[i] == lw[i - 1] else 1
        best = max(best, run)

    sentences = [s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]
    cap = sum(1 for s in sentences if s[:1].isupper())
    per100 = (lambda c: round(100.0 * c / n, 2)) if n else (lambda c: 0.0)

    return {
        "chars": len(text),
        "whitespace_tokens": len(text.split()),
        "words": n,
        "mean_word_len": round(sum(len(w) for w in words) / n, 2) if n else 0.0,
        "in_lexicon": in_lex,
        "in_lexicon_rate": round(in_lex / n, 4) if n else 0.0,
        "oov_rate": round(1 - in_lex / n, 4) if n else 0.0,
        "sentences": len(sentences),
        "capitalized_start_rate": round(cap / len(sentences), 4) if sentences else 0.0,
        "distinct_1": round(distinct(1), 4) if distinct(1) is not None else None,
        "distinct_2": round(distinct(2), 4) if distinct(2) is not None else None,
        "distinct_3": round(distinct(3), 4) if distinct(3) is not None else None,
        "max_repeat_run": best,
        "comma_per_100w": per100(text.count(",")),
        "period_per_100w": per100(text.count(".")),
        # Wikitext register markers: these are corpus conventions, not English ones.
        "at_hyphen_per_100w": per100(text.count("@-@")),
        "year_in_parens": len(YEAR_PAREN_RE.findall(text)),
        "bare_years": len(re.findall(r"\b(1[89]\d\d|20\d\d)\b", text)),
        "newlines": text.count("\n"),
    }


# What "better" looks like for each metric, so a delta can be READ rather than guessed.
HIGHER_IS_BETTER = {
    "in_lexicon_rate", "mean_word_len", "distinct_1", "distinct_2", "distinct_3",
    "capitalized_start_rate", "sentences", "comma_per_100w",
    "at_hyphen_per_100w", "year_in_parens", "bare_years", "words",
}
LOWER_IS_BETTER = {"oov_rate", "max_repeat_run"}


def direction(key, delta):
    if delta == 0 or (key not in HIGHER_IS_BETTER and key not in LOWER_IS_BETTER):
        return "="
    good = delta > 0 if key in HIGHER_IS_BETTER else delta < 0
    return "better" if good else "worse"


def noise_band(text, lexicon):
    """Within-sample WOBBLE: split ONE utterance in half and measure each half.

    This is the smallest scale at which a checkpoint-to-checkpoint delta can be
    believed, because the metric moves at least this much WITHIN a single draw. It is
    cheap, self-contained (no extra generation run), and it is the honest answer to
    "the OOV rate moved 4.75 points — is that real?". Measured on the first two voices:
    in_lexicon_rate wobbled 0.100 (Phase C) and 0.077 (Phase D) within a single 96-token
    utterance, so a 0.0475 delta is INSIDE the noise band and cannot be called a finding.
    """
    words = TEXT_WORD_RE.findall(text)
    if len(words) < 8:
        return {}
    # Split the RAW text at the character midpoint, NOT a reconstruction from word
    # tokens. Rebuilding the halves from [A-Za-z']+ drops punctuation, digits and the
    # `@-@` marker, which reported a spurious ZERO wobble for exactly the register
    # metrics the campaign is watching — an instrument that cannot wobble is an
    # instrument that certifies anything.
    mid = len(text) // 2
    cut = text.find(" ", mid)
    if cut < 0:
        cut = mid
    a = measure(text[:cut], lexicon)
    b = measure(text[cut:], lexicon)
    return {k: round(abs(a[k] - b[k]), 4)
            for k in a
            if isinstance(a[k], (int, float)) and isinstance(b[k], (int, float))
            and a[k] is not None and b[k] is not None}


def load_noise(path):
    """Load the seed-to-seed spread written by `voice_noise.py`.

    This is the EMPIRICAL noise floor: the SAME checkpoint, same prompt, same temperature,
    same length — only `ATLAS_SEED` changes. It is stronger evidence than the split-half
    wobble for rare-event metrics, because the two halves of one utterance share a single
    generation trajectory and under-report the true spread: `bare_years` moved only 1 word
    across halves, but ranged 0..4 across independent draws of the SAME checkpoint.
    """
    with open(path, encoding="utf-8") as fh:
        return json.load(fh).get("spread", {})


def separability(ma, mb, spread, z_strong=2.0):
    """Express each delta in units of the noise floor of a TWO-DRAW difference.

    A and B are each ONE draw from their own checkpoint. If the two checkpoints were in fact
    identical, `|A - B|` would be the difference of two independent draws from the SAME
    distribution, whose sd is `sd_single * sqrt(2)`. So:

        z = |delta| / (sd_single * sqrt(2))

    NOTE — the first version of this function asked "is B outside A's own [min, max] range?".
    That test is WRONG, and it produced a blatant absurdity: `distinct_2` was 1.0 on BOTH sides
    (delta exactly 0.0) yet was flagged SEPARABLE, because the A ledger draw (1.0) happened to
    sit above the 5 noise draws' max (0.9839). A metric that did not move cannot be evidence of
    a change. Compare the DELTA against the NOISE, not B against A's range.
    """
    rows, sep = [], []
    for k in ma:
        s = spread.get(k)
        if not s or not isinstance(ma[k], (int, float)) or not isinstance(mb[k], (int, float)):
            continue
        d = round(mb[k] - ma[k], 4)
        band = round(s["sd"] * (2 ** 0.5), 4)     # sd of the difference of two independent draws
        z = round(abs(d) / band, 2) if band > 0 else 0.0
        tag = "strong" if z >= z_strong else "weak" if z > 1.0 else "noise"
        if tag != "noise":
            sep.append(k)
        rows.append((k, ma[k], mb[k], d, s["sd"], band, z, tag))
    return rows, sep


def voice_verdict(ma, mb):
    """Decide whether voice B is an EXPANSION of voice A — and refuse to be fooled.

    The two obvious signals (more in-lexicon words, fewer OOV words) are BOTH satisfied
    by degenerating into a single repeated common word: "the the the the" is 100%
    in-lexicon with a 0% OOV rate. A health verdict that can be reached by collapse is
    not a health verdict, so expansion additionally requires that the text did NOT
    become less varied or more repetitive. (Observed live: the naive two-condition test
    called a degenerate fixture `VOICE_EXPANDING`.)
    """
    if ma is None or mb is None:
        return "VOICE_UNDECIDED", "missing metrics"

    degenerate = (mb["max_repeat_run"] > ma["max_repeat_run"]) or (
        ma.get("distinct_3") is not None and mb.get("distinct_3") is not None
        and mb["distinct_3"] < ma["distinct_3"])

    more_vocab = (mb["in_lexicon_rate"] > ma["in_lexicon_rate"]
                  and mb["oov_rate"] < ma["oov_rate"])

    if more_vocab and not degenerate:
        return "VOICE_EXPANDING", "more attested vocabulary, no degeneration"
    if degenerate:
        return "VOICE_DEGENERATING", (
            f"repeat run {ma['max_repeat_run']}->{mb['max_repeat_run']}, "
            f"distinct_3 {ma.get('distinct_3')}->{mb.get('distinct_3')}")
    return "VOICE_UNCHANGED_OR_REGRESSING", "no vocabulary gain"


def table(rows, headers):
    widths = [max(len(str(r[i])) for r in [headers] + rows) for i in range(len(headers))]
    fmt = "  ".join("{:<" + str(w) + "}" for w in widths)
    out = [fmt.format(*headers), fmt.format(*["-" * w for w in widths])]
    out += [fmt.format(*[str(c) for c in r]) for r in rows]
    return "\n".join(out)


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if not args:
        print(__doc__)
        return 2
    lex = load_or_build_lexicon(rebuild=has("--rebuild-lexicon"))
    print(f"LEXICON forms={len(lex['words']):,} sample={lex['sample_bytes'] / (1<<20):.1f} MiB "
          f"min_count={lex['min_count']} (bounded-sample proxy, NOT a dictionary)")

    recs = []
    for p in args:
        with open(p, encoding="utf-8") as fh:
            r = json.load(fh)
        recs.append(r)

    cmp_mode = has("--compare") or len(recs) == 2
    if cmp_mode:
        a, b = recs[0], recs[1]
        ma, mb = measure(a["text"], lex), measure(b["text"], lex)
        # The wobble INSIDE each single utterance — the floor below which a delta is noise.
        na, nb = noise_band(a["text"], lex), noise_band(b["text"], lex)
        rows = []
        for k in ma:
            da, db = ma[k], mb[k]
            d = None if (da is None or db is None) else round(db - da, 4)
            wob = max(na.get(k, 0.0), nb.get(k, 0.0))
            if d is None:
                sig = "-"
            elif wob > 0:
                sig = "yes" if abs(d) > wob else "noise"
            else:
                # wobble exactly 0 = the metric is stable within BOTH samples, so any
                # non-zero delta exceeds the floor rather than hiding under it.
                sig = "yes" if abs(d) > 0 else "-"
            rows.append((k, da, db, d, wob, sig, direction(k, d if d is not None else 0)))
        print("=" * 90)
        print(f"VOICE COMPARISON   A={a.get('label')}  ->  B={b.get('label')}")
        print("=" * 90)
        print(table(rows, ["metric", f"A ({a.get('ckpt_step')})", f"B ({b.get('ckpt_step')})",
                           "delta", "wobble", "sig?", "reading"]))
        print("-" * 90)
        better = sum(1 for r in rows if r[6] == "better")
        worse = sum(1 for r in rows if r[6] == "worse")
        real = [r for r in rows if r[5] == "yes"]
        print(f"SCORECARD better={better} worse={worse}   "
              f"deltas that EXCEED the within-sample wobble: {len(real)}")
        for r in real:
            print(f"  SIGNIFICANT {r[0]}: {r[1]} -> {r[2]} (delta {r[3]:+}, "
                  f"wobble {r[4]}) reads {r[6]}")
        npath = opt("--noise")
        if npath and os.path.exists(npath):
            sp = load_noise(npath)
            print("-" * 90)
            print(f"EMPIRICAL NOISE FLOOR  ({os.path.basename(npath)} — checkpoint HELD FIXED)")
            nrows, sep = separability(ma, mb, sp)
            print(table(nrows, ["metric", "A", "B", "delta", "A-sd",
                                "2-draw band", "z", "verdict"]))
            print("-" * 90)
            strong = [r[0] for r in nrows if r[7] == "strong"]
            print(f"METRICS TESTED {len(nrows)}   clear z>=2: {len(strong)}"
                  f"{' — ' + ', '.join(strong) if strong else ''}")
            if sep:
                print(f"weak (1 < z < 2, worth watching): "
                      f"{', '.join(r[0] for r in nrows if r[7] == 'weak') or 'none'}")
            else:
                print("NO metric clears the noise floor — the two checkpoints are "
                      "INDISTINGUISHABLE")
                print("at this sample size. (19 correlated metrics at z~1-2 is what chance "
                      "looks like.)")
        verdict, why = voice_verdict(ma, mb)
        print(f"VERDICT {verdict}  ({why})")
    else:
        for r in recs:
            m = measure(r["text"], lex)
            print("-" * 78)
            print(f"VOICE {r.get('label')}  ckpt_step={r.get('ckpt_step')}  "
                  f"plumbing_only={r.get('plumbing_only')}")
            print(json.dumps(m, indent=2, ensure_ascii=False))
            r["metrics"] = m
            path = args[recs.index(r)]
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(r, fh, indent=2, ensure_ascii=False)
            print(f"metrics_written_to {path}")
            print(f"TEXT: {r['text']}")
    if has("--json"):
        print("VOICE_REPORT_JSON " + json.dumps([measure(r["text"], lex) for r in recs],
                                               sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
