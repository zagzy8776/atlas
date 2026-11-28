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
        claim is read against the number the campaign actually ended on.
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

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOLS = os.path.join(BASE, "t4_ascent")
C_SLUG = "amadiisdore/atlas-t4-generalize"
B_DIR = "kaggle_t4_resume_v2"
C_LOG = os.path.join(TOOLS, "_kaggle_log_generalize.txt")


def kaggle(args, timeout=180):
    tok = open(os.path.expanduser(r"~\.kaggle\access_token"), encoding="utf-8").read().strip()
    env = dict(os.environ)
    env["KAGGLE_API_TOKEN"] = tok
    env["PYTHONIOENCODING"] = "utf-8"
    r = subprocess.run(["kaggle", *args], capture_output=True, text=True, env=env,
                       timeout=timeout)
    return r.returncode, (r.stdout or "") + (r.stderr or "")


def abort(msg, extra="", code=1):
    """Exit codes are contractual for the watchdog: 2 = 'not ready yet, retry',
    1 = 'hard gate failure, a human must decide', 0 = pushed."""
    print(f"HANDOFF_ABORT {msg}")
    if extra:
        print(extra)
    raise SystemExit(code)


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
    if os.path.exists(C_LOG):
        print("GATE 3 curve report of Phase C:")
        r = subprocess.run([sys.executable, os.path.join(TOOLS, "curve_report.py"), C_LOG,
                            "--yardstick", os.path.join(BASE, "data", "corpus",
                                                        "wikitext_smoke_curve.json")],
                           capture_output=True, text=True)
        print(r.stdout[-4000:])
    else:
        print(f"GATE 3 WARN: no captured log at {C_LOG} (poller may still be writing)")

    # ── GATE 4: the resume gate's own pre-flight ─────────────────────────────
    print("GATE 4 preflight of the resume gate:")
    r = subprocess.run([sys.executable, os.path.join(TOOLS, "preflight.py"), B_DIR],
                       capture_output=True, text=True, cwd=BASE)
    print(r.stdout)
    if r.returncode != 0:
        abort("resume gate failed preflight", r.stdout + r.stderr)

    # ── GATE 5: push and poll ────────────────────────────────────────────────
    print("GATE 5 pushing Phase B v2 (control arm armed) and polling to completion")
    log = open(os.path.join(TOOLS, "handoff_push.log"), "ab")
    p = subprocess.Popen([sys.executable, os.path.join(TOOLS, "push_logs.py"),
                          "--dir", B_DIR],
                         cwd=TOOLS, stdout=log, stderr=subprocess.STDOUT)
    print(f"HANDOFF_PUSHED pid={p.pid} -> t4_ascent/push_status_resume_v2.txt")
    print("HANDOFF_OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
