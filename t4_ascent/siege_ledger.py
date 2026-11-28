"""siege_ledger.py — the campaign's memory: what each chunk did, and what it cost.

WHY THIS IS A MODULE AND NOT A SPREADSHEET
------------------------------------------
A one-epoch Phase D campaign is ~16 sessions spread over ~5 weeks. Nobody holds
that in their head, and a campaign that depends on the operator remembering which
chunk resumed from which step is a campaign that will one day resume from the wrong
step. The ledger is therefore:

  * MACHINE-READABLE (phaseD_ledger.jsonl) — so the driver can restart itself from
    it and answer "what is the next chunk?" without a human;
  * HUMAN-READABLE (archive/phaseD_war_journal.md) — so the campaign's history
    survives the operator's memory;
  * THE CONTINUITY PROOF — each entry records the step range it ran, and the chain
    assertion is `entry[n].step_to == entry[n+1].step_from`. A break there means the
    campaign silently restarted rather than continued, which is the one failure that
    looks exactly like success on a loss curve.

USAGE
    python siege_ledger.py show
    python siege_ledger.py journal --manifest campaign_phaseD.json
    python siege_ledger.py next --manifest campaign_phaseD.json
    python siege_ledger.py selftest
"""
import json
import os
import sys
from datetime import datetime, timedelta, timezone

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

TOOLS = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(TOOLS)
LEDGER = os.path.join(TOOLS, "phaseD_ledger.jsonl")
JOURNAL = os.path.join(TOOLS, "archive", "phaseD_war_journal.md")

REQUIRED = ("chunk", "slug", "step_from", "step_to", "ckpt_step", "status")


def load(path=None):
    path = path or LEDGER
    out = []
    if not os.path.exists(path):
        return out
    with open(path, encoding="utf-8") as fh:
        for ln in fh:
            ln = ln.strip()
            if ln:
                try:
                    out.append(json.loads(ln))
                except Exception as e:
                    print(f"LEDGER_CORRUPT_LINE {e}")
    return out


def append(entry, path=None):
    """Append one chunk's record. Refuses an entry that cannot be chained."""
    missing = [k for k in REQUIRED if k not in entry]
    if missing:
        raise SystemExit(f"LEDGER_REFUSE missing {missing}")
    entries = load(path)
    if entries and entry["step_from"] != entries[-1]["step_to"]:
        raise SystemExit(
            f"LEDGER_REFUSE continuity break: chunk {entries[-1]['chunk']} ended at "
            f"step {entries[-1]['step_to']} but chunk {entry['chunk']} starts at "
            f"{entry['step_from']} — this is a RESTART, not a continuation")
    if not entries and entry["chunk"] != 1:
        raise SystemExit(f"LEDGER_REFUSE first entry must be chunk 1, got "
                         f"{entry['chunk']}")
    path = path or LEDGER
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, sort_keys=True) + "\n")
    return entry


def next_chunk(manifest, entries):
    """The chain arithmetic, in one place so the driver cannot invent its own."""
    n = manifest["first_chunk"] + len(entries)
    slugs = manifest["slugs"]
    step_from = 0 if not entries else entries[-1]["step_to"]
    return {
        "chunk": n,
        "slug": slugs[(n - 1) % len(slugs)],
        "parent": slugs[(n - 2) % len(slugs)] if n > 1 else None,
        "step_from": step_from,
        "step_to_target": min(step_from + manifest["chunk_steps"],
                              manifest["horizon_step"]),
        "complete": bool(entries) and entries[-1]["step_to"] >= manifest["horizon_step"],
    }


def quota_used(entries, days=7, now=None):
    """GPU hours committed inside the rolling window. The driver will not push a
    chunk that would cross the allowance, because the alternative is discovering the
    limit from Kaggle refusing to start a kernel at the worst moment."""
    now = now or datetime.now(timezone.utc)
    cut = now - timedelta(days=days)
    total = 0.0
    for e in entries:
        ts = e.get("pushed_at")
        if not ts:
            continue
        try:
            t = datetime.fromisoformat(ts.replace("Z", "+00:00"))
        except Exception:
            continue
        if t >= cut:
            total += float(e.get("session_gpu_hours") or 0.0)
    return total


def journal(entries, manifest, path=None):
    path = path or JOURNAL
    os.makedirs(os.path.dirname(path), exist_ok=True)
    horizon = manifest.get("horizon_step") or 1
    per_chunk = manifest.get("chunk_steps") or 0
    allowance = manifest.get("quota_gpu_hours_per_week") or 0
    lines = [
        "# Phase D — the War Journal",
        "",
        f"_{len(entries)} chunk(s) recorded. Horizon "
        f"{horizon:,} steps ({per_chunk:,}/chunk)._\n",
        "| # | slug | pushed | steps | ckpt | loss first -> last | val last | GPU-h | status |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for e in entries:
        lines.append(
            f"| {e['chunk']} | {e['slug'].split('/')[-1]} | "
            f"{(e.get('pushed_at') or '')[:16]} | "
            f"{e['step_from']:,}→{e['step_to']:,} | {e['ckpt_step']:,} | "
            f"{e.get('train_loss_first')} → {e.get('train_loss_last')} | "
            f"{e.get('val_loss_last')} | {e.get('session_gpu_hours')} | "
            f"{e['status']} |")
    done = entries[-1]["step_to"] if entries else 0
    lines += ["", f"Progress: {done:,} / {horizon:,} steps "
                  f"({100.0 * done / horizon:.2f}%)",
              f"Quota committed in the last 7 days: "
              f"{quota_used(entries):.2f} of {allowance:.0f} GPU-h", ""]
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
    return path


def opt(name, default=None):
    a = sys.argv[1:]
    return a[a.index(name) + 1] if name in a else default


def cmd_show(entries):
    if not entries:
        print("LEDGER empty — no chunk has been recorded yet")
        return 0
    print(f"{'#':>3} {'slug':<24} {'from':>9} {'to':>9} {'ckpt':>9} "
          f"{'train loss':>21} {'val':>9} {'gpu-h':>6}  status")
    for e in entries:
        loss = f"{e.get('train_loss_first')} -> {e.get('train_loss_last')}"
        print(f"{e['chunk']:>3} {e['slug'].split('/')[-1]:<24} "
              f"{e['step_from']:>9,} {e['step_to']:>9,} {e['ckpt_step']:>9,} "
              f"{loss:>21} {str(e.get('val_loss_last')):>9} "
              f"{str(e.get('session_gpu_hours')):>6}  {e['status']}")
    breaks = [(a["chunk"], b["chunk"]) for a, b in zip(entries, entries[1:])
              if a["step_to"] != b["step_from"]]
    span = f"{entries[0]['step_from']:,} -> {entries[-1]['step_to']:,}"
    print(f"CHAIN {'BROKEN at ' + str(breaks) if breaks else 'UNBROKEN'} ({span})")
    print(f"quota last 7d: {quota_used(entries):.2f} GPU-h")
    return 1 if breaks else 0


def selftest():
    import tempfile
    passed = 0
    failed = 0

    def check(name, cond, detail=""):
        nonlocal passed, failed
        if cond:
            passed += 1
            print(f"  ok   {name}")
        else:
            failed += 1
            print(f"  FAIL {name}  {detail}")

    manifest = {"first_chunk": 1, "chunk_steps": 33000, "horizon_step": 496713,
                "quota_gpu_hours_per_week": 28, "slugs": ["a/x-a", "a/x-b"]}
    with tempfile.TemporaryDirectory() as tmp:
        led = os.path.join(tmp, "l.jsonl")
        jrn = os.path.join(tmp, "j.md")

        # ── the chain arithmetic ─────────────────────────────────────────────
        n1 = next_chunk(manifest, [])
        check("chunk 1 is cold (no parent, step_from 0)",
              n1["chunk"] == 1 and n1["parent"] is None and n1["step_from"] == 0,
              str(n1))
        check("chunk 1 targets one chunk of steps", n1["step_to_target"] == 33000)
        check("chunk 1 uses slugs[0]", n1["slug"] == "a/x-a")

        e1 = {"chunk": 1, "slug": "a/x-a", "step_from": 0, "step_to": 33000,
              "ckpt_step": 33000, "status": "COMPLETE", "session_gpu_hours": 8.2,
              "pushed_at": datetime.now(timezone.utc).isoformat(),
              "train_loss_first": 8.98, "train_loss_last": 5.4, "val_loss_last": 5.6}
        append(e1, led)
        check("append -> load round-trips", len(load(led)) == 1)

        n2 = next_chunk(manifest, load(led))
        check("chunk 2 resumes at chunk 1's step_to",
              n2["step_from"] == 33000 and n2["step_to_target"] == 66000, str(n2))
        check("chunk 2 alternates to slugs[1]", n2["slug"] == "a/x-b")
        check("chunk 2 sources chunk 1's slug (the chain)", n2["parent"] == "a/x-a")

        # ── the continuity guard actually guards ─────────────────────────────
        broken = dict(e1, chunk=2, slug="a/x-b", step_from=40000, step_to=66000)
        try:
            append(broken, led)
            check("a broken chain is REFUSED", False, "append accepted a restart")
        except SystemExit as ex:
            check("a broken chain is REFUSED", "continuity break" in str(ex), str(ex))
        check("the refused entry was not written", len(load(led)) == 1)

        e2 = dict(e1, chunk=2, slug="a/x-b", step_from=33000, step_to=66000,
                  ckpt_step=66000)
        append(e2, led)
        check("a continuous entry is accepted", len(load(led)) == 2)

        # ── quota accounting ────────────────────────────────────────────────
        check("quota sums the rolling window",
              abs(quota_used(load(led)) - 16.4) < 1e-9, str(quota_used(load(led))))
        old = dict(e1, pushed_at=(datetime.now(timezone.utc)
                                  - timedelta(days=30)).isoformat())
        check("quota excludes entries outside the window",
              abs(quota_used(load(led) + [old]) - 16.4) < 1e-9)

        # ── the journal ─────────────────────────────────────────────────────
        journal(load(led), manifest, jrn)
        md = open(jrn, encoding="utf-8").read()
        check("journal wrote a row per chunk",
              md.count("| 1 |") == 1 and md.count("| 2 |") == 1)
        check("journal states progress", "66,000 / 496,713" in md, md[-200:])

    print("-" * 78)
    print(f"{passed} passed, {failed} failed")
    return 1 if failed else 0


def main():
    a = sys.argv[1:]
    cmd = a[0] if a else "show"
    if cmd == "selftest":
        return selftest()
    manifest_path = opt("--manifest", os.path.join(TOOLS, "campaign_phaseD.json"))
    manifest = json.load(open(manifest_path, encoding="utf-8"))
    entries = load(opt("--ledger"))
    if cmd == "show":
        return cmd_show(entries)
    if cmd == "journal":
        print(f"JOURNAL_WRITTEN {journal(entries, manifest, opt('--journal'))}")
        return 0
    if cmd == "next":
        print(json.dumps(next_chunk(manifest, entries), sort_keys=True))
        return 0
    raise SystemExit(__doc__)


if __name__ == "__main__":
    sys.exit(main())
