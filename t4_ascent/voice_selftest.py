"""voice_selftest.py — grade the VOICE instruments against known-different inputs.

WHY THIS EXISTS
---------------
DOCTRINE §4: "A hypothesis is only evidence if it SEPARATES its alternatives at the
tolerance used." A metric that reports 0.82 on real text is worthless if it also
reports 0.82 on word salad. This file feeds the instrument texts that are KNOWN to
differ and requires the numbers to move in the right direction.

It also locks in the capture bug that was found live: the engine prints the utterance
with Display formatting, so the text can contain RAW NEWLINES, and a line-at-a-time
reader silently truncated the model's speech mid-sentence.

Offline. No GPU, no network, no Kaggle.

USAGE
    python voice_selftest.py
"""
import os
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

TOOLS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, TOOLS)
import voice_capture  # noqa: E402
import voice_report  # noqa: E402

PASS = FAIL = 0


def check(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  ok   {name}")
    else:
        FAIL += 1
        print(f"  FAIL {name}  {detail}")


LEX = {"words": {"the": 9, "cat": 5, "sat": 5, "on": 5, "mat": 5, "and": 5,
                 "dog": 5, "ran": 5, "fast": 5, "in": 5, "2008": 5},
       "sample_bytes": 100, "min_count": 1, "distinct_forms": 11}

FIXTURE_LOG = """\
gen_shard data/corpus/wikitext103.shard.bin tokens 100
gen_ckpt step 7 shard_tokens 200 tensors 111
gen_vocab ids_present 8000/8000
GENERATE prompt_text "hello world"
gen_probe_top8 [1 "a "] [2 "b "]
GENERATE provenance checkpoint x.bin (step 7)
GENERATE params prompt_len 2 gen_len 3 temperature 0.9 top_p 0.95 seed 1
GENERATE prompt_ids [1, 2]
GENERATE new_ids [3, 4, 5]
FIRST_WORD: line one here
 continuation line two
GENERATE_OK
T4_ASCENT_OK
"""


def main():
    print("=" * 78)
    print("VOICE INSTRUMENT SELFTEST (offline)")
    print("=" * 78)

    # ── capture: the multi-line utterance must survive ────────────────────────
    rec = voice_capture.capture(FIXTURE_LOG, "fixture", "fixture.txt")
    check("capture is complete", rec["complete"], str(rec["missing"]))
    check("multi-line FIRST_WORD is NOT truncated at the newline",
          rec["text"] == "line one here\n continuation line two", repr(rec["text"]))
    check("capture reads ckpt_step", rec["ckpt_step"] == 7, rec.get("ckpt_step"))
    check("capture reads ckpt_tensors", rec["ckpt_tensors"] == 111, rec.get("ckpt_tensors"))
    check("capture parses new_ids", rec["new_ids"] == [3, 4, 5], rec.get("new_ids"))
    check("capture parses probe_top8", rec["probe_top8"] == [(1, "a "), (2, "b ")],
          rec.get("probe_top8"))
    check("capture parses prompt_text (Debug-escaped, one line)",
          rec["prompt_text"] == "hello world", rec.get("prompt_text"))
    check("capture flags plumbing_only=False", rec["plumbing_only"] is False)

    # A truncated read must be DETECTED, not filed as a voice.
    bad = voice_capture.capture("gen_shard x\n", "bad", "bad.txt")
    check("an incomplete log is refused", bad["complete"] is False,
          str(bad["missing"]))

    # ── metrics must SEPARATE known-different texts ───────────────────────────
    fluent = voice_report.measure("The cat sat on the mat and the dog ran fast .", LEX)
    degen = voice_report.measure("the the the the the the", LEX)
    novel = voice_report.measure("zorblat quixnar flimbex wibble", LEX)
    register = voice_report.measure(
        'In 2008 the cat @-@ dog ran ( 2008 ) and sat .', LEX)

    check("fluent text is fully in-lexicon", fluent["in_lexicon_rate"] == 1.0,
          fluent["in_lexicon_rate"])
    check("novel text has NO in-lexicon words", novel["in_lexicon_rate"] == 0.0,
          novel["in_lexicon_rate"])
    check("SEPARATES oov: novel > fluent", novel["oov_rate"] > fluent["oov_rate"],
          f"{novel['oov_rate']} vs {fluent['oov_rate']}")
    check("SEPARATES repetition: degenerate run > fluent run",
          degen["max_repeat_run"] > fluent["max_repeat_run"],
          f"{degen['max_repeat_run']} vs {fluent['max_repeat_run']}")
    check("SEPARATES distinct_1: degenerate < fluent",
          degen["distinct_1"] < fluent["distinct_1"],
          f"{degen['distinct_1']} vs {fluent['distinct_1']}")
    check("counts the wikitext @-@ register marker",
          register["at_hyphen_per_100w"] > 0, register["at_hyphen_per_100w"])
    check("counts a year inside parentheses", register["year_in_parens"] == 1,
          register["year_in_parens"])
    check("counts bare years", register["bare_years"] >= 1, register["bare_years"])

    # ── direction reading must not invert ─────────────────────────────────────
    check("oov_rate rising reads as 'worse'", voice_report.direction("oov_rate", 0.1) == "worse")
    check("oov_rate falling reads as 'better'", voice_report.direction("oov_rate", -0.1) == "better")
    check("in_lexicon_rate rising reads as 'better'",
          voice_report.direction("in_lexicon_rate", 0.1) == "better")
    check("max_repeat_run rising reads as 'worse'",
          voice_report.direction("max_repeat_run", 1) == "worse")

    # ── the noise band must be able to SEE the register metrics ──────────────
    nb = voice_report.noise_band("alpha @-@ beta gamma delta epsilon zeta eta theta", LEX)
    check("noise_band splits RAW text, so register metrics can wobble",
          nb.get("at_hyphen_per_100w", 0) > 0, nb)

    # ── SEPARABILITY vs the empirical floor ──────────────────────────────────
    #    z = |delta| / (sd_single * sqrt(2)) — the delta in units of a TWO-DRAW difference,
    #    because A and B are each ONE draw from their own checkpoint.
    spread = {"in_lexicon_rate": {"mean": 0.7947, "sd": 0.0354, "min": 0.7458, "max": 0.8333},
              "distinct_2": {"mean": 0.9668, "sd": 0.024, "min": 0.9296, "max": 0.9839},
              "mean_word_len": {"mean": 4.688, "sd": 0.2739, "min": 4.43, "max": 5.0}}
    rows, _ = voice_report.separability(
        {"in_lexicon_rate": 0.8167, "distinct_2": 1.0, "mean_word_len": 4.87},
        {"in_lexicon_rate": 0.7692, "distinct_2": 1.0, "mean_word_len": 5.46}, spread)
    z = {r[0]: r[6] for r in rows}
    tag = {r[0]: r[7] for r in rows}
    check("z: in_lexicon_rate delta 0.0475 vs 2-draw band 0.0501 -> z~0.95 = noise",
          tag["in_lexicon_rate"] == "noise", z)
    # REGRESSION for the bug this instrument had: the old "is B outside A's range?" test
    # flagged this as SEPARABLE despite delta == 0.0, because A's own draw (1.0) sat above
    # the noise draws' max (0.9839). A metric that did not move is not evidence.
    check("z: delta exactly 0.0 is NEVER evidence, even when A's own draw sits above the "
          "noise range", tag["distinct_2"] == "noise" and z["distinct_2"] == 0.0, z)
    check("z: mean_word_len delta 0.59 vs band 0.387 -> z~1.52 = weak (worth watching)",
          tag["mean_word_len"] == "weak", z)
    big = voice_report.separability({"x": 0.0}, {"x": 0.5},
                                    {"x": {"mean": 0, "sd": 0.0354, "min": -0.1, "max": 0.1}})
    check("z: a large delta clears z>=2 as strong", big[0][0][7] == "strong", big[0])

    # ── the VERDICT must not be satisfiable by degeneration ──────────────────
    m_fluent = voice_report.measure("The cat sat on the mat and the dog ran fast .", LEX)
    m_degen = voice_report.measure("the the the the the the the the", LEX)
    v, why = voice_report.voice_verdict(m_fluent, m_degen)
    check("a degenerate repeat is NOT called VOICE_EXPANDING even though it is "
          "100% in-lexicon with 0% OOV", v != "VOICE_EXPANDING", f"{v} ({why})")
    check("a degenerate repeat is named VOICE_DEGENERATING", v == "VOICE_DEGENERATING", v)

    m_more = voice_report.measure("The cat sat on the mat and the dog ran fast in 2008 .", LEX)
    v2, _ = voice_report.voice_verdict(m_fluent, m_more)
    check("a genuine vocabulary gain is not misread as degeneration",
          v2 in ("VOICE_EXPANDING", "VOICE_UNCHANGED_OR_REGRESSING"), v2)

    # ── the watcher's decision helpers, graded on the REAL status strings ────
    import voice_watch
    check("RUNNING is pending (never fires)",
          voice_watch.classify('amadiisdore/atlas-t4-siege-a has status "KernelWorkerStatus.RUNNING"') == "pending")
    check("COMPLETE is complete",
          voice_watch.classify('amadiisdore/atlas-t4-generalize has status "KernelWorkerStatus.COMPLETE"') == "complete")
    check("ERROR is terminal_bad",
          voice_watch.classify('x has status "KernelWorkerStatus.ERROR"') == "terminal_bad")
    check("CANCELLED is terminal_bad",
          voice_watch.classify('x has status "KernelWorkerStatus.CANCELLED"') == "terminal_bad")
    check("pending does NOT fire", voice_watch.should_fire("pending", False) is False)
    check("complete DOES fire", voice_watch.should_fire("complete", False) is True)
    check("complete does NOT fire twice", voice_watch.should_fire("complete", True) is False)
    check("terminal_bad does NOT fire", voice_watch.should_fire("terminal_bad", False) is False)
    check("a gate block (exit 2) is retryable", 2 in voice_watch.RETRY_CODES)
    check("a failed PUSH (exit 3) is retryable — a transient fault must not be fatal",
          3 in voice_watch.RETRY_CODES)
    check("a terminal failure (exit 1) is NOT retried", 1 not in voice_watch.RETRY_CODES)

    # ── "a CLI error is not proof the act did not happen" ────────────────────
    # Observed live: `kaggle kernels push` exited 1 with an unparseable body while the
    # version WAS created and RUNNING. Grade both directions with a stubbed client.
    import voice_run as vr

    class _FrozenTime:
        sleep = staticmethod(lambda s: None)

    orig_kg, orig_time = vr.kg, vr.time
    try:
        def live_kg(args, timeout=900):
            # SHAPE FROM THE LIVE CALL: the real command is ["kernels","push","-p",DIR].
            # Keying on args[0]=="push" made the stub never fire — the test then passed
            # for the wrong reason (v23: a fixture's shape must come from a live control).
            if args[:2] == ["kernels", "push"]:
                return 1, "Expecting value: line 1 column 1 (char 0)"
            return 0, 'x has status "KernelWorkerStatus.RUNNING"'
        vr.kg, vr.time = live_kg, _FrozenTime
        ok, why = vr.push_and_verify()
        check("push that ERRORS but leaves a LIVE version is treated as SUCCEEDED",
              ok is True and "rc=1" in why, f"{ok} {why}")

        def dead_kg(args, timeout=900):
            if args[:2] == ["kernels", "push"]:
                return 1, "Expecting value: line 1 column 1 (char 0)"
            return 0, 'x has status "KernelWorkerStatus.COMPLETE"'
        vr.kg, vr.time = dead_kg, _FrozenTime
        ok2, why2 = vr.push_and_verify()
        check("push that errors with NO live version is a FAILURE", ok2 is False, why2)

        def clean_kg(args, timeout=900):
            return (0, "Kernel version 2 successfully pushed.") if args[:2] == ["kernels", "push"] else (0, "COMPLETE")
        vr.kg, vr.time = clean_kg, _FrozenTime
        ok3, why3 = vr.push_and_verify()
        check("a clean push (rc=0) is a SUCCESS without polling", ok3 is True and why3 == "rc=0", why3)
    finally:
        vr.kg, vr.time = orig_kg, orig_time

    print("-" * 78)
    print(f"{PASS} passed, {FAIL} failed")
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
