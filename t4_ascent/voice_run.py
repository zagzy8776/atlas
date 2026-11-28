"""voice_run.py — the CHRONOLOGICAL VOICE TEST driver.

One command, run after any chunk reaches COMPLETE:

    python voice_run.py --source amadiisdore/atlas-t4-siege-a --label phase_d_c1
    python voice_run.py --source amadiisdore/atlas-t4-siege-a --label phase_d_c1 --dry-run

It:
  1. GATES the source — status must be COMPLETE and its output manifest must list
     `atlas_ckpt.bin`. A checkpoint that is not in the manifest does not exist,
     whatever the log said (DOCTRINE §11).
  2. REPOINTS the FIRST WORD kernel's `kernel_sources` at that slug. The metadata is
     DATA, so a new chunk is a one-line change, not a code fork.
  3. `--dry-run` STOPS HERE and spends nothing (law v14: a dry run must not consume the
     once-only push).
  4. Otherwise PUSHES, polls to a terminal state, pulls the log, captures the VOICE
     record into `voice_ledger/<label>.json`, records its metrics, and prints the
     COMPARISON against the previous voice in the ledger.

Why a driver instead of a manual ritual: the whole value of EVOLUTIONARY TRACKING is
that the comparison happens EVERY time, in the same way, with the same instrument. A
test that depends on the operator remembering the order is a test that will stop
happening exactly when the campaign gets busy.
"""
import json
import os
import subprocess
import sys
import time

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

TOOLS = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(TOOLS)
KDIR = os.path.join(BASE, "kaggle_t4_firstword")
LEDGER = os.path.join(TOOLS, "voice_ledger")
SLUG = "amadiisdore/atlas-first-word"

sys.path.insert(0, TOOLS)
import voice_capture  # noqa: E402


def opt(name, default=None):
    a = sys.argv[1:]
    return a[a.index(name) + 1] if name in a else default


def has(flag):
    return flag in sys.argv[1:]


def kenv():
    tok = open(os.path.expanduser(r"~\.kaggle\access_token"), encoding="utf-8").read().strip()
    env = dict(os.environ)
    env["KAGGLE_API_TOKEN"] = tok
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    return env


def kg(args, timeout=900):
    r = subprocess.run(["kaggle"] + args, capture_output=True, text=True,
                       encoding="utf-8", errors="replace", env=kenv(), timeout=timeout)
    return r.returncode, (r.stdout or "") + (r.stderr or "")


def kg_text(args, timeout=900):
    """`kg` returns (rc, text); most callers only want the text. Keeping ONE return
    shape and adapting at the call site avoids the class of bug where a tuple is
    `.strip()`ed because a sibling helper happened to return a bare string."""
    return kg(args, timeout)[1]


def gate_source(slug):
    """Gate: the parent must be COMPLETE and must actually PUBLISH a checkpoint."""
    rc, st = kg(["kernels", "status", slug])
    st = st.strip()
    print(f"GATE status {slug}: {st[-70:]}")
    if "COMPLETE" not in st:
        return False, f"not COMPLETE ({st[-60:]})"
    rc, man = kg(["kernels", "files", slug, "-v"])
    listed = "atlas_ckpt.bin" in man
    print(f"GATE manifest contains atlas_ckpt.bin: {listed}")
    if not listed:
        return False, "atlas_ckpt.bin NOT in the output manifest"
    return True, man


def repoint(slug):
    """Point the FIRST WORD kernel at a new parent. The metadata is DATA, so a new
    chunk is a one-line change rather than a code fork; printing the old value keeps
    the change visible in the transcript."""
    p = os.path.join(KDIR, "kernel-metadata.json")
    with open(p, encoding="utf-8") as fh:
        meta = json.load(fh)
    old = meta.get("kernel_sources")
    meta["kernel_sources"] = [slug]
    with open(p, "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)
        fh.write("\n")
    print(f"REPOINT kernel_sources {old} -> {meta['kernel_sources']}")
    return meta


def push_and_verify():
    """Push, then VERIFY the act against the server.

    Observed live: `kaggle kernels push` exited 1 with an unparseable body
    ("Expecting value: line 1 column 1 (char 0)") — while the version had in fact
    been created and was RUNNING. A CLI error is NOT proof the act did not happen, so
    the only acceptable evidence is the server's own state. Without this, a watcher
    treats a successful push as a failure and pushes again, and again, burning quota
    on every retry.
    """
    rc, out = kg(["kernels", "push", "-p", KDIR])
    print(out[-700:])
    if rc == 0:
        return True, "rc=0"
    for _ in range(6):
        time.sleep(10)
        st = kg_text(["kernels", "status", SLUG]).strip().upper()
        if "RUNNING" in st or "QUEUED" in st:
            return True, f"rc={rc} but the server shows a LIVE version (push happened)"
    return False, f"rc={rc} and no live version appeared"


def wait_terminal(max_min=100):
    """Poll until the kernel reaches a terminal state. Returns (ok, status)."""
    deadline = time.time() + max_min * 60
    while time.time() < deadline:
        st = kg_text(["kernels", "status", SLUG]).strip()
        if any(s in st.upper() for s in ("COMPLETE", "ERROR", "CANCELLED")):
            print("POLL", st[-60:])
            return "ERROR" not in st.upper() and "CANCELLED" not in st.upper(), st
        time.sleep(45)
    return False, "POLL_TIMEOUT"


def decode_raw(raw):
    """Kaggle serves the log as a JSON array of {data:...} records, and sometimes
    line-delimited. Try both, then fall back to the raw text (law v21)."""
    for cand in (raw, raw.replace("\n,", ",")):
        try:
            arr = json.loads(cand)
        except Exception:
            continue
        if isinstance(arr, dict):
            arr = [arr]
        if isinstance(arr, list) and arr and isinstance(arr[0], dict):
            return "".join(o.get("data", "") for o in arr if isinstance(o, dict))
    return raw


def latest_previous(label):
    """The most recent ledger record OTHER than `label` — the chronological anchor."""
    if not os.path.isdir(LEDGER):
        return None
    files = sorted(f for f in os.listdir(LEDGER) if f.endswith(".json"))
    files = [f for f in files if os.path.splitext(f)[0] != label]
    return os.path.join(LEDGER, files[-1]) if files else None


def main():
    source = opt("--source")
    label = opt("--label")
    if not source or not label:
        print(__doc__)
        return 2
    os.makedirs(LEDGER, exist_ok=True)

    if has("--capture-only"):
        print("CAPTURE_ONLY: attaching to the version already in flight (no gate, no push)")
    else:
        ok, detail = gate_source(source)
        if not ok:
            print(f"VOICE_RUN_BLOCKED {detail}")
            return 2
        repoint(source)
        if has("--dry-run"):
            print("VOICE_RUN_DRY_OK (nothing pushed — run without --dry-run to spend the push)")
            return 0
        ok_push, why = push_and_verify()
        print(f"PUSH {why}")
        if not ok_push:
            print("VOICE_RUN_PUSH_FAILED (retryable)")
            return 3

    ok_run, st = wait_terminal()
    if not ok_run:
        print(f"VOICE_RUN_POLL_FAILED {st[-60:]}")
        return 1

    rc, raw = kg(["kernels", "logs", SLUG])
    rawpath = os.path.join(TOOLS, f"_voice_raw_{label}.txt")
    with open(rawpath, "w", encoding="utf-8") as fh:
        fh.write(raw)
    rec = voice_capture.capture(decode_raw(raw), label, os.path.basename(rawpath))
    out_json = os.path.join(LEDGER, f"{label}.json")
    with open(out_json, "w", encoding="utf-8") as fh:
        json.dump(rec, fh, indent=2, ensure_ascii=False)
    print(f"VOICE_RUN_CAPTURED {out_json} complete={rec['complete']} "
          f"ckpt_step={rec.get('ckpt_step')} plumbing={rec['plumbing_only']}")
    if not rec["complete"]:
        print(f"VOICE_RUN_INCOMPLETE missing={rec['missing']}")
        return 1

    # Embed metrics into the new record (single-file mode writes them back).
    subprocess.run([sys.executable, os.path.join(TOOLS, "voice_report.py"), out_json],
                   capture_output=True, text=True, encoding="utf-8", errors="replace")

    prev = latest_previous(label)
    if prev:
        r2 = subprocess.run([sys.executable, os.path.join(TOOLS, "voice_report.py"),
                             "--compare", prev, out_json],
                            capture_output=True, text=True, encoding="utf-8",
                            errors="replace")
        print(r2.stdout)
        if r2.stderr:
            print(r2.stderr[-400:])
    else:
        print("(no previous voice in the ledger — this run IS the anchor)")
    print("VOICE_RUN_OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())

