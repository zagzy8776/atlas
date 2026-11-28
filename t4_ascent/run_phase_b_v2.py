"""run_phase_b_v2.py — the Phase C -> Phase B v2 hand-off, in ONE gated command.

WHY A SCRIPT AND NOT A CHECKLIST
--------------------------------
The order is "execute Phase B v2 immediately upon Phase C's completion", and the
lesson of this session is that the fixture must be proven to exist before anything
is built on it. Both of those belong in executable gates, not in the operator's
memory at 01:30.

GATE 1  Phase C's status is COMPLETE (RUNNING / ERROR / QUEUED all abort).
GATE 2  THE LAW OF PERSISTED STATE: `kaggle kernels files <C>` must list
        atlas_ckpt.bin. The manifest is printed either way. A checkpoint that is
        not in the manifest does not exist, no matter what the log says. This gate
        RETRIES (code 2) because a just-completed version can still be finalising its
        output — a transient empty manifest must not kill an unattended watchdog.
GATE 3  Phase C's log is analysed (curve_report) so the resume gate's continuity
        claim is read against the number the campaign actually ended on. Gate 3 is
        AUTONOMOUS: if the poller has not yet written its captured copy, Gate 3
        fetches the log itself (`kaggle kernels logs`) instead of waiting on another
        process to win a race. Failing to obtain a log is a WARN, never a gate
        failure - the hand-off must not be held hostage by a diagnostic.
GATE 4  `preflight.py kaggle_t4_resume_v2` must PASS (session keys, shard, slug,
        arithmetic, control arm).
GATE 5  Phase B v2 is pushed and polled to completion by push_logs.py.

Every gate aborts loudly and pushes nothing. Run it any time; it is safe to re-run
(a FAIL leaves the system untouched).

FALLBACK (if the child logs RESUME_NONE despite Gate 2 passing): Kaggle did not
mount the parent's output for this kernel. Then
    kaggle kernels output amadiisdore/atlas-t4-generalize -p t4_ascent/phaseC_out
    (upload that file as a dataset) -> add it to dataset_sources, re-push.
"""
import json
import os
import subprocess
import sys
import time

# The parent's OWN stdout can be a pipe under an unknown console encoding, and this script
# prints whatever its children produce: with errors="replace" a stray byte becomes U+FFFD,
# which cp1252 CANNOT encode — a UnicodeEncodeError raised by the keystone script itself, at
# the worst possible moment. Same guard as klog.py / siege_run.py / hb_pull.py.
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOLS = os.path.join(BASE, "t4_ascent")
C_SLUG = "amadiisdore/atlas-t4-generalize"
B_DIR = "kaggle_t4_resume_v2"
C_LOG = os.path.join(TOOLS, "_kaggle_log_generalize.txt")
# The poller (push_logs.py) TRUNCATES C_LOG with mode "w" when it captures the run, so
# Gate 3's self-fetch must never write there — a sibling path keeps the two writers
# from colliding and corrupting each other's evidence.
C_LOG_ALT = os.path.join(TOOLS, "_kaggle_log_generalize.gate3.txt")
# Law v19: a child process's default stdout encoding on Windows is cp1252, and ONE
# un-encodable glyph kills the *reader* from inside its own thread. Every child we
# spawn now inherits an explicit utf-8 environment rather than the console's locale.
UTF8_ENV = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}


def kaggle(args, timeout=180):
    tok = open(os.path.expanduser(r"~\.kaggle\access_token"), encoding="utf-8").read().strip()
    env = dict(UTF8_ENV)
    env["KAGGLE_API_TOKEN"] = tok
    r = subprocess.run(["kaggle", *args], capture_output=True, text=True, encoding="utf-8",
                       errors="replace", env=env, timeout=timeout)
    return r.returncode, (r.stdout or "") + (r.stderr or "")


def abort(msg, extra="", code=1):
    """Exit codes are contractual for the watchdog: 2 = 'not ready yet, retry',
    1 = 'hard gate failure, a human must decide', 0 = pushed."""
    print(f"HANDOFF_ABORT {msg}")
    if extra:
        print(extra)
    raise SystemExit(code)


KAGGLE_LOG_MARKERS = ("step ", "val step ", "XRAY_VERDICT", "ASCENT", "PREFLIGHT",
                      "epoch ", "T4_")


def unwrap_kaggle_log(raw):
    """`kaggle kernels logs` returns JSON-LINES, not plain text:
        [{"stream_name":"stdout","time":0.64,"data":"[cmd] nvidia-smi\\n"}, {...}]
    Writing that payload to disk verbatim produces a file curve_report cannot parse —
    its STEP_RE needs a line to START with `step `, and a raw JSON line starts with
    `[{"stream_name"...`. That is a fetch which "succeeds" while carrying no evidence,
    which is exactly the failure this module exists to prevent. The shape was confirmed
    against a COMPLETE kernel (68,956 bytes) and against a RUNNING one (2 bytes, empty).

    push_logs.py already unwraps this in its decode(), but it is a SCRIPT: importing it
    pushes and polls. So the semantics are mirrored here, and gate3_selftest.py asserts
    the two implementations agree on the same fixture — a copy that is tested against
    the original is not an unverified copy.

    A payload that is not JSON (or unwraps to nothing) is returned UNCHANGED, so a
    plain-text producer loses nothing.
    """
    try:
        arr = json.loads(raw.replace("\n,", ","))
    except Exception:
        arr = []
    if isinstance(arr, dict):
        arr = [arr]
    if isinstance(arr, list):
        joined = "".join(o.get("data", "") for o in arr if isinstance(o, dict))
        if joined.strip():
            return joined
    return raw


def phase_c_log_path():
    """Gate 3's evidence must not depend on ANOTHER process winning a race.

    The Phase C poller writes `_kaggle_log_generalize.txt` at the moment it observes
    COMPLETE, and this watchdog wakes on that same event every 300 s. If the watchdog
    wins, the curve report -- our only read of the resume gate's continuity claim
    against the number the campaign actually ended on -- was silently lost.

    So: if the captured log is absent or empty, fetch it with our own authority via the
    API. This never writes C_LOG (the poller truncates that path); a sibling file keeps
    the two writers from colliding. Returns (path_or_None, provenance_string).
    """
    try:
        if os.path.getsize(C_LOG) > 0:
            return C_LOG, f"captured log {C_LOG} ({os.path.getsize(C_LOG)} B)"
    except OSError:
        pass

    # Bounded retry: a kernel that flipped to COMPLETE seconds ago may still be
    # finalising its log, and the API returns EMPTY while a kernel is RUNNING (verified:
    # a COMPLETE kernel yields ~69 KB, a RUNNING one yields 2 bytes). Three attempts
    # cost ~40 s of an ~8 h hand-off and are spent ONLY when the poller has not already
    # written its copy. Nothing here can abort the hand-off: the worst outcome is a WARN.
    last = "no attempt ran"
    for attempt in range(3):
        rc, raw = kaggle(["kernels", "logs", C_SLUG], timeout=300)
        if rc != 0:
            last = f"attempt {attempt + 1}: kaggle exit {rc}: {raw.strip()[:200]}"
        else:
            txt = unwrap_kaggle_log(raw).strip()
            if len(txt) >= 200 and any(m in txt for m in KAGGLE_LOG_MARKERS):
                try:
                    with open(C_LOG_ALT, "w", encoding="utf-8", errors="replace") as fh:
                        fh.write(txt)
                except OSError as exc:
                    return None, (f"UNAVAILABLE: self-fetched {len(txt)} chars but could "
                                  f"not persist them: {exc}")
                return C_LOG_ALT, (f"SELF-FETCHED via `kaggle kernels logs {C_SLUG}` "
                                   f"({len(txt)} chars -> {os.path.basename(C_LOG_ALT)}); "
                                   "the poller had not written the captured log yet")
            # Guards the RUNNING-kernel case: a 2-byte `[]` is not a log, and reporting
            # SELF-FETCHED on it would hand curve_report an empty curve.
            last = (f"attempt {attempt + 1}: {len(txt)} chars, no recognisable engine "
                    f"output: {raw.strip()[:120]!r}")
        if attempt < 2:
            time.sleep(20)
    return None, f"UNAVAILABLE: no captured log yet, and the self-fetch found none ({last})"


def main():
    print("=" * 78)
    print("PHASE C -> PHASE B v2 HANDOFF")
    print("=" * 78)

    # ── GATE 1: Phase C finished, and finished CLEANLY ───────────────────────
    rc, st = kaggle(["kernels", "status", C_SLUG])
    st = st.strip()
    print(f"GATE 1 status: {st}")
    if "COMPLETE" not in st:
        abort("Phase C is not COMPLETE yet (or did not complete cleanly)", st, code=2)

    # ── GATE 2: THE LAW OF PERSISTED STATE ───────────────────────────────────
    rc, man = kaggle(["kernels", "files", C_SLUG])
    print("GATE 2 manifest of the parent's output:")
    for line in man.strip().splitlines():
        print("   " + line)
    if "atlas_ckpt.bin" not in man:
        # Retryable: a just-COMPLETED version can still be finalising its output, and
        # a transient "not yet in the manifest" must not kill an unattended watchdog.
        abort("atlas_ckpt.bin is not in the parent's output manifest YET — will re-check "
              "(if this repeats for an hour the artifact does not exist; see the Law of "
              "Persisted State)", man, code=2)
    print("GATE 2 PASS — the checkpoint is in the manifest")

    # ── GATE 3: the campaign's own final numbers ─────────────────────────────
    log_path, provenance = phase_c_log_path()
    print(f"GATE 3 log provenance: {provenance}")
    if log_path:
        print("GATE 3 curve report of Phase C:")
        r = subprocess.run([sys.executable, os.path.join(TOOLS, "curve_report.py"), log_path,
                            "--yardstick", os.path.join(BASE, "data", "corpus",
                                                        "wikitext_smoke_curve.json")],
                           capture_output=True, text=True, encoding="utf-8",
                           errors="replace", env=UTF8_ENV)
        print((r.stdout or "")[-4000:])
        if r.returncode != 0:
            print(f"GATE 3 WARN: curve_report exited {r.returncode}: {(r.stderr or '')[-500:]}")
    else:
        print("GATE 3 WARN: no curve report available (see provenance above). "
              "NOT a gate failure - the hand-off proceeds.")

    # ── GATE 4: the resume gate's own pre-flight ─────────────────────────────
    print("GATE 4 preflight of the resume gate:")
    r = subprocess.run([sys.executable, os.path.join(TOOLS, "preflight.py"), B_DIR],
                       capture_output=True, text=True, encoding="utf-8",
                       errors="replace", cwd=BASE, env=UTF8_ENV)
    print(r.stdout)
    if r.returncode != 0:
        abort("resume gate failed preflight", r.stdout + r.stderr)

    # ── GATE 5: push and poll ────────────────────────────────────────────────
    print("GATE 5 pushing Phase B v2 (control arm armed) and polling to completion")
    log = open(os.path.join(TOOLS, "handoff_push.log"), "ab")
    p = subprocess.Popen([sys.executable, os.path.join(TOOLS, "push_logs.py"),
                          "--dir", B_DIR],
                         cwd=TOOLS, stdout=log, stderr=subprocess.STDOUT, env=UTF8_ENV)
    print(f"HANDOFF_PUSHED pid={p.pid} -> t4_ascent/push_status_resume_v2.txt")
    print("HANDOFF_OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
