"""gate3_selftest.py — grade Gate 3 of the Phase C -> Phase B v2 hand-off, OFFLINE.

WHY THIS EXISTS
---------------
Gate 3 is the hand-off's only intelligence sensor: the curve report is how the resume
gate's continuity claim gets read against the number the campaign actually ended on.
It was ALSO a race — the poller writes `_kaggle_log_generalize.txt` when it observes
COMPLETE, and the watchdog wakes on that same event every 300 s. If the watchdog won,
the report vanished exactly at the moment of transition. Gate 3 now fetches the log
itself when the poller has not yet written it.

A gate is only as trustworthy as the conditions it has been shown to survive, and these
are conditions that cannot be summoned on demand in production:

  poller WON          -> must spend ZERO API calls (quota discipline)
  poller MID-WRITE    -> C_LOG exists but is 0 bytes (push_logs truncates with "w")
  poller NEVER WROTE  -> self-fetch, persisted to a SIBLING path; C_LOG stays untouched
  API ERRORED         -> UNAVAILABLE, exit code surfaced, no bogus report written
  a future edit drops utf-8 -> caught statically, before it reaches the watchdog

The module under test is IMPORTED and monkeypatched, never re-typed: a test of a copy
proves the copy works, not the code that ships.

USAGE
    python gate3_selftest.py            # offline, no API calls
    python gate3_selftest.py --live     # + one real `kaggle kernels logs` fetch
    python gate3_selftest.py --live --live-target amadiisdore/<slug>
                                        # prove the fetch chain against a COMPLETE kernel
"""
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import types

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
HANDOFF = os.path.join(HERE, "run_phase_b_v2.py")
CURVE = os.path.join(HERE, "curve_report.py")
YARD = os.path.join(BASE, "data", "corpus", "wikitext_smoke_curve.json")

PASS = 0
FAIL = 0

# Real log grammar (curve_report.STEP_RE), so the downstream consumer is graded on
# lines it actually parses rather than on text that merely looks plausible.
LINES = [
    "data segments_per_epoch 693 tokens_per_epoch 7000000 shard_tokens 97622 "
    "val_segments 8 val_tokens 8192",
    "step 0 epoch 0 loss 9.0123 lr 0.000000 grad_norm 1.20 ms 840 vram_mb 1536 "
    "elapsed_min 0",
    "step 1 epoch 0 loss 8.8000 lr 0.000010 grad_norm 1.10 ms 838 vram_mb 1536 "
    "elapsed_min 0",
    "val step 1 loss 8.9500",
    "ASCENT_OK",
]
FETCH_TEXT = "".join(ln + "\n" for ln in LINES)


def kaggle_json(lines):
    """The CLI's REAL payload: objects carrying a `data` field, escaped newlines, and the
    pretty-printer's newline BEFORE each comma (`\\n,`). Measured against a COMPLETE kernel
    (68,956 bytes of exactly this) and a RUNNING one (2 bytes)."""
    objs = [{"stream_name": "stdout", "time": 0.5 + i, "data": ln + "\n"}
            for i, ln in enumerate(lines)]
    return "[" + "\n,".join(json.dumps(o, ensure_ascii=False) for o in objs) + "]"


CLI_JSON = kaggle_json(LINES)


def run_curve(path):
    r = subprocess.run([sys.executable, CURVE, path, "--yardstick", YARD],
                       capture_output=True, text=True,
                       env=dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1"))
    return (r.stdout or "") + (r.stderr or "")


def decode_push_logs(raw):
    """Extract decode() FROM push_logs.py and exec it — never re-typed. The hand-off
    mirrors that semantics, so agreement on one fixture is the assertion."""
    src = open(os.path.join(HERE, "push_logs.py"), encoding="utf-8").read()
    i = src.index("def decode(")
    ns = {"json": json}
    exec(src[i:src.index("\ndef ", i + 1)], ns)
    return ns["decode"](raw)


def check(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  ok   {name}")
    else:
        FAIL += 1
        print(f"  FAIL {name}  {detail}")


def rm(path):
    """Tolerant removal: several sections deliberately leave no file behind, so a bare
    os.remove() turns an expected absence into a crash that hides later checks."""
    try:
        os.remove(path)
    except OSError:
        pass


def load():
    """Import the SHIPPING hand-off module. Importing runs no gates: main() is guarded
    and the API token is read lazily inside kaggle(), so this is side-effect free."""
    spec = importlib.util.spec_from_file_location("rpb2_under_test", HANDOFF)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def stub(calls, rc=0, text=FETCH_TEXT):
    def _kaggle(args, timeout=180):
        calls.append(list(args))
        return rc, text
    return _kaggle


def spawn_calls(src):
    """Return the source text of each `capture_output=True, text=True` spawn, bounded at the
    next blank line. A LINE-scoped regex is not enough: the calls are wrapped across lines,
    so `env=` legitimately lands on the next one, and a line-scoped pattern reports a
    violation that does not exist (it did exactly that once)."""
    out = []
    i = -1
    needle = "capture_output=True, text=True"
    while True:
        i = src.find(needle, i + 1)
        if i < 0:
            return out
        tail = src[i:]
        j = tail.find("\n\n")
        out.append(tail[:j] if 0 <= j < 500 else tail[:500])


def main():
    tmp = tempfile.mkdtemp(prefix="atlas_gate3_")
    p_cap = os.path.join(tmp, "captured.txt")
    p_alt = os.path.join(tmp, "sibling.txt")
    m = load()
    m.C_LOG, m.C_LOG_ALT = p_cap, p_alt

    # ── the poller won: the happy path, and it must cost nothing ─────────────
    open(p_cap, "w", encoding="utf-8").write(FETCH_TEXT)
    calls = []
    m.kaggle = stub(calls)
    path, prov = m.phase_c_log_path()
    check("poller won: returns the captured log", path == p_cap, str(path))
    check("poller won: provenance names the captured log", "captured log" in prov, prov)
    check("poller won: ZERO API calls spent", calls == [], str(calls))
    check("poller won: no sibling file created", not os.path.exists(p_alt))

    # ── the poller is mid-write: 0 bytes is a real state, not a log ──────────
    open(p_cap, "w", encoding="utf-8").close()
    calls2 = []
    m.kaggle = stub(calls2)
    path2, prov2 = m.phase_c_log_path()
    check("0-byte captured log triggers the self-fetch", len(calls2) == 1, str(calls2))
    check("0-byte: fetch used `kernels logs`",
          bool(calls2) and calls2[0][:2] == ["kernels", "logs"], str(calls2))
    check("0-byte: provenance records SELF-FETCHED", "SELF-FETCHED" in prov2, prov2)
    check("0-byte: returns the sibling path", path2 == p_alt, str(path2))
    check("0-byte: C_LOG left untouched (the poller owns it)",
          os.path.getsize(p_cap) == 0)
    check("0-byte: fetched text persisted byte-for-byte",
          open(p_alt, encoding="utf-8").read() == FETCH_TEXT.strip())

    # ── the CLI's REAL shape is JSON-lines: a verbatim write is not a log ───
    check("unwrap: raw JSON would NOT parse as a log (the trap)",
          not any(ln.startswith("step ") for ln in CLI_JSON.splitlines()))
    check("unwrap: JSON-lines unwrap to the plain log",
          m.unwrap_kaggle_log(CLI_JSON) == FETCH_TEXT)
    check("unwrap: result has the line-start `step ` curve_report needs",
          any(ln.startswith("step ") for ln in m.unwrap_kaggle_log(CLI_JSON).splitlines()))
    check("unwrap agrees with push_logs.decode on the same fixture",
          decode_push_logs(CLI_JSON) == m.unwrap_kaggle_log(CLI_JSON))
    check("unwrap: plain text is returned unchanged",
          m.unwrap_kaggle_log(FETCH_TEXT) == FETCH_TEXT)

    open(p_cap, "w", encoding="utf-8").close()
    rm(p_alt)
    m.kaggle = stub([], text=CLI_JSON)
    pj, provj = m.phase_c_log_path()
    check("JSON fetch: persisted as UNWRAPPED text",
          pj == p_alt and open(p_alt, encoding="utf-8").read().startswith(
              "data segments_per_epoch"), provj)
    rj = run_curve(pj)
    check("JSON fetch: curve_report parses a real curve from it", "CURVE (" in rj,
          rj[:300])

    # ── the RUNNING-kernel payload must not pass as a log ───────────────────
    open(p_cap, "w", encoding="utf-8").close()
    rm(p_alt)
    slept = []
    calls_r = []
    m.time = types.SimpleNamespace(sleep=lambda s: slept.append(s))
    m.kaggle = stub(calls_r, text="[]")
    pr, provr = m.phase_c_log_path()
    check("RUNNING-state `[]` is refused, not reported as a log",
          pr is None and "UNAVAILABLE" in provr, provr)
    check("RUNNING-state: nothing written (no empty curve downstream)",
          not os.path.exists(p_alt))
    check("RUNNING-state: the retry is bounded at 3 attempts", len(calls_r) == 3,
          str(len(calls_r)))
    check("RUNNING-state: 20s between attempts, not a hot loop", slept == [20, 20],
          str(slept))

    # ── the API errored: surface it, write nothing ──────────────────────────
    open(p_cap, "w", encoding="utf-8").close()
    rm(p_alt)
    m.kaggle = stub([], rc=1, text="403 Client Error: Forbidden")
    pathc, provc = m.phase_c_log_path()
    check("API error: reports UNAVAILABLE and no path",
          pathc is None and "UNAVAILABLE" in provc, provc)
    check("API error: the exit code is surfaced for diagnosis", "403" in provc, provc)
    check("API error: no file written (no error text posing as a log)",
          not os.path.exists(p_alt))

    # ── a successful but empty fetch is not a report ────────────────────────
    m.kaggle = stub([], rc=0, text="   \n")
    pathd, provd = m.phase_c_log_path()
    check("empty fetch: UNAVAILABLE, never an empty report",
          pathd is None and "UNAVAILABLE" in provd, provd)

    # ── the downstream consumer must accept what the self-fetch produced ────
    m.kaggle = stub([])
    path_e, _ = m.phase_c_log_path()
    out = run_curve(path_e)
    check("curve_report accepts the self-fetched log", "CURVE (" in out, out[:300])
    check("curve_report reads the fetched train loss", "8.8000" in out, out[:400])
    check("curve_report emits no traceback", "Traceback" not in out, out[-300:])

    # ── Law v19: every child inherits utf-8, and it cannot be edited away ───
    check("UTF8_ENV forces PYTHONIOENCODING=utf-8",
          m.UTF8_ENV.get("PYTHONIOENCODING") == "utf-8")
    check("UTF8_ENV forces PYTHONUTF8=1", m.UTF8_ENV.get("PYTHONUTF8") == "1")
    check("UTF8_ENV inherits the parent environment", len(m.UTF8_ENV) > 3)
    src = open(HANDOFF, encoding="utf-8").read()
    check("all three child spawns carry env=UTF8_ENV",
          src.count("env=UTF8_ENV") == 3, str(src.count("env=UTF8_ENV")))
    spawns = spawn_calls(src)
    check("all three text-mode spawns are found", len(spawns) == 3, str(len(spawns)))
    check("every text-mode capture declares an explicit env",
          all("env=" in s for s in spawns),
          str([s.replace("\n", " ")[:90] for s in spawns if "env=" not in s]))
    check("every text-mode capture DECODES as utf-8 (Law v19's other half)",
          all("encoding=" in s for s in spawns),
          str([s.replace("\n", " ")[:90] for s in spawns if "encoding=" not in s]))
    check("the hand-off hardens its OWN stdout (U+FFFD cannot encode to cp1252)",
          'sys.stdout.reconfigure(encoding="utf-8", errors="replace")' in src)
    blk = src.split("GATE 3 log provenance")[1].split("GATE 4")[0]
    check("Gate 3 cannot abort the hand-off (no abort in its block)",
          "abort(" not in blk, blk[:200])

    # ── the exit-code contract the watchdog depends on ──────────────────────
    got = None
    try:
        m.abort("synthetic", code=2)
    except SystemExit as exc:
        got = exc.code
    check("abort(code=2) exits 2 -> the watchdog retries", got == 2, str(got))
    got1 = None
    try:
        m.abort("synthetic")
    except SystemExit as exc:
        got1 = exc.code
    check("abort() defaults to 1 -> a human decides", got1 == 1, str(got1))

    # ── opt-in: the real API, once ──────────────────────────────────────────
    # `kaggle kernels logs` is EMPTY while a kernel runs and returns the full JSON-lines
    # afterwards (measured: a COMPLETE kernel 68,956 B, a RUNNING one 2 B). So the live
    # test asserts the HONEST outcome for whichever state the target is in, rather than
    # failing whenever it happens to be run mid-flight.
    if "--live" in sys.argv:
        live = load()
        # Point the live probe at any kernel: `--live-target <slug>`. A COMPLETE kernel
        # can be used to prove the whole fetch->unwrap->curve chain right now, in exactly
        # the state Gate 3 will find Phase C in.
        if "--live-target" in sys.argv:
            live.C_SLUG = sys.argv[sys.argv.index("--live-target") + 1]
        # A module-level binding BEFORE the fetch policy: `time.sleep` is stubbed so the
        # retry cannot add 40 s to the suite.
        live.time = types.SimpleNamespace(sleep=lambda s: None)
        rcs, st = live.kaggle(["kernels", "status", live.C_SLUG])
        # A FINISHED kernel has a log; a RUNNING or QUEUED one does not. Measured: an
        # ERRORED kernel still serves its full log (34,369 chars unwrapped), while a
        # RUNNING one serves 0-2 chars. Gate 1 is what demands COMPLETE; log availability
        # only needs "finished", and conflating the two made this test wrong once.
        finished = any(s in st for s in ("COMPLETE", "ERROR", "CANCELLED", "CANCELED"))
        live.C_LOG = os.path.join(tmp, "never_written.txt")
        live.C_LOG_ALT = os.path.join(tmp, "live.txt")
        lpath, lprov = live.phase_c_log_path()
        print(f"  ..   LIVE status: {st.strip()[-60:]}")
        print(f"  ..   LIVE provenance: {lprov}")
        if finished:
            check("LIVE: a finished kernel self-fetches its log", bool(lpath), lprov)
            if lpath:
                size = os.path.getsize(lpath)
                check("LIVE: fetched log is substantial", size > 10000, str(size))
                txt = open(lpath, encoding="utf-8", errors="replace").read()
                check("LIVE: fetched log is unwrapped TEXT, not JSON",
                      not txt.lstrip().startswith("[{"), txt[:120])
                check("LIVE: fetched log carries engine markers",
                      any(k in txt for k in m.KAGGLE_LOG_MARKERS))
                rout = run_curve(lpath)
                check("LIVE: curve_report does not traceback", "Traceback" not in rout)
                if any(ln.startswith("step ") for ln in txt.splitlines()):
                    check("LIVE: curve_report parses the live curve", "CURVE (" in rout)
                else:
                    print("  ..   no `step ` lines in this target's log, so the curve "
                          "parse does not apply (a parity run, not a training run)")
        else:
            check("LIVE: a still-running kernel is honestly UNAVAILABLE (no bogus log)",
                  lpath is None and "UNAVAILABLE" in lprov, lprov)
        check("LIVE: the fetch did not create C_LOG itself",
              not os.path.exists(live.C_LOG))

    print("-" * 78)
    print(f"{PASS} passed, {FAIL} failed")
    print(f"artifacts: {tmp}")
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
