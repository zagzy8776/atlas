"""voice_capture.py — turn an engine stdout log into a machine-readable VOICE record.

WHY THIS EXISTS
---------------
The FIRST WORD log is the only place the model's speech exists. A wall of text in a
transcript is not a dataset: it cannot be diffed, trended, or regression-tested. This
extracts the structured lines the engine prints (`gen_*`, `GENERATE_*`, `FIRST_WORD:`)
into ONE canonical JSON record, so two checkpoints' voices can be compared by machine
instead of by eye.

It is deliberately strict: `FIRST_WORD` and the parameter lines are REQUIRED, because a
record that is missing them is not a voice and must not be filed as one.

USAGE
    python voice_capture.py <engine_log.txt> --label phase_c_step23415 \
        [--out voice_ledger/phase_c_step23415.json]
"""
import ast
import hashlib
import json
import os
import re
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

PROBE_RE = re.compile(r'\[(\d+) ("(?:[^"\\]|\\.)*")\]')


def opt(name, default=None):
    a = sys.argv[1:]
    return a[a.index(name) + 1] if name in a else default


def first_line(log, prefix):
    """The FIRST line starting with `prefix`, with the prefix stripped. First, not
    last: the kernel log can repeat a block, and the first is the one the run
    actually acted on."""
    for ln in log.splitlines():
        if ln.startswith(prefix):
            return ln[len(prefix):].strip()
    return None


def multiline_value(log, prefix, stops):
    """A value that may span MULTIPLE physical lines.

    `GENERATE prompt_text {:?}` uses the Debug format, which escapes newlines, so it
    stays on one line. `FIRST_WORD: {text}` uses the Display format, which does NOT —
    so the model's speech legitimately contains raw newlines and a line-at-a-time read
    SILENTLY TRUNCATES it at the first one. (Observed live: a 2-line utterance was
    captured as 1 line, losing '" According to Ar\\" ( 2008 ) , released ... By TrIn"'.
    The instrument was the liar — DOCTRINE §4.) Read until the next known marker.
    """
    lines = log.splitlines()
    for idx, ln in enumerate(lines):
        if ln.startswith(prefix):
            val = ln[len(prefix):]
            for nxt in lines[idx + 1:]:
                if any(nxt.startswith(s) for s in stops):
                    break
                val += "\n" + nxt
            return val.strip(" ").rstrip("\n")
    return None


def parse_literal(s):
    try:
        return ast.literal_eval(s)
    except Exception:
        return None


def capture(log, label, source):
    rec = {"label": label, "source_log": source}
    rec["shard"] = first_line(log, "gen_shard")
    rec["vocab_present"] = first_line(log, "gen_vocab")

    ck = first_line(log, "gen_ckpt")
    if ck:
        m = re.match(r"step (\d+) shard_tokens (\d+) tensors (\d+)", ck)
        if m:
            rec["ckpt_step"] = int(m.group(1))
            rec["ckpt_shard_tokens"] = int(m.group(2))
            rec["ckpt_tensors"] = int(m.group(3))

    rec["provenance"] = first_line(log, "GENERATE provenance")
    rec["params"] = first_line(log, "GENERATE params")
    ptxt = first_line(log, "GENERATE prompt_text")
    rec["prompt_text"] = parse_literal(ptxt) if ptxt else None
    rec["prompt_ids"] = parse_literal(first_line(log, "GENERATE prompt_ids") or "None")
    rec["new_ids"] = parse_literal(first_line(log, "GENERATE new_ids") or "None")

    probe = first_line(log, "gen_probe_top8")
    rec["probe_top8"] = ([(int(i), parse_literal(q)) for i, q in PROBE_RE.findall(probe)]
                         if probe else None)

    fw = multiline_value(log, "FIRST_WORD:",
                         ("GENERATE_OK", "T4_ASCENT_OK", "FIRST_WORD:", "gen_shard",
                          "gen_ckpt", "GENERATE provenance"))
    rec["text"] = fw
    rec["ok"] = first_line(log, "GENERATE_OK") == ""
    rec["text_sha256"] = (hashlib.sha256(fw.encode("utf-8")).hexdigest()
                          if fw else None)
    rec["plumbing_only"] = bool(rec["provenance"] and "PLUMBING" in rec["provenance"])

    missing = [k for k in ("text", "params", "provenance") if not rec.get(k)]
    rec["complete"] = not missing
    rec["missing"] = missing
    return rec


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    path = sys.argv[1]
    label = opt("--label", os.path.splitext(os.path.basename(path))[0])
    out = opt("--out")
    with open(path, encoding="utf-8", errors="replace") as fh:
        log = fh.read()
    rec = capture(log, label, os.path.basename(path))
    print(json.dumps({k: v for k, v in rec.items() if k != "prompt_ids"}, indent=2,
                     ensure_ascii=False)[:3000])
    if not rec["complete"]:
        print(f"VOICE_CAPTURE_INCOMPLETE missing={rec['missing']}")
        return 1
    if out:
        d = os.path.dirname(out)
        if d:
            os.makedirs(d, exist_ok=True)
        with open(out, "w", encoding="utf-8") as fh:
            json.dump(rec, fh, indent=2, ensure_ascii=False)
        print(f"VOICE_CAPTURE_WROTE {out}")
    print("VOICE_CAPTURE_OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
