"""siege_run.py — the quartermaster for the Phase D campaign.

WHAT THIS IS
------------
One epoch over 127M tokens is ~496,713 steps ~116 GPU-h, and a T4 session is ~8 h,
so the epoch is not a run — it is a CAMPAIGN of ~16 chunks, each a separate Kaggle
kernel that must resume exactly where the last one stopped. The campaign exists only
because main.rs derives the step counter, the per-epoch shuffle, the LR cosine and
the AdamW bias correction from a GLOBAL step restored from the checkpoint
(main.rs:2110-2130). This driver is what keeps that true.

It owns the four things that must not be left to an operator at 03:00:
  * PACING      — commit no more GPU hours than the weekly allowance permits;
  * THE CHAIN   — chunk N+1 resumes from chunk N's checkpoint, or nothing is pushed;
  * THE RECORD  — every chunk lands in the ledger, which is how the campaign
                  survives a rebooted host and a fallible memory;
  * THE VERDICT — each chunk's log is graded for continuity before it counts.

Exit codes are contractual (same as run_phase_b_v2.py): 0 pushed, 1 hard stop that
needs a human, 2 not ready yet / retry later.

USAGE
    python siege_run.py plan                 # the whole campaign, from the ledger
    python siege_run.py next --dry-run       # materialise + gate chore N, push nothing
    python siege_run.py next                 # materialise + gate + push + poll + record
    python siege_run.py journal              # rewrite the War Journal
    python siege_run.py heartbeat            # pull the live curve
"""
import json
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone

TOOLS = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(TOOLS)
sys.path.insert(0, TOOLS)
import siege_ledger as L  # noqa: E402  (the ledger owns the chain arithmetic)

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

CHUNKS = os.path.join(TOOLS, "siege_chunks")
MANIFEST = os.path.join(TOOLS, "campaign_phaseD.json")
DATA = os.path.join(BASE, "kaggle_data")


def kaggle(args, timeout=300):
    """The CLI, with the network treated as UNRELIABLE rather than absent: the
    watchdog lost three polls to ConnectTimeout/WinError 10061 in one evening, so a
    transport error must be a retryable value, never an exception that ends a run."""
    try:
        tok = open(os.path.expanduser(r"~\.kaggle\access_token"),
                   encoding="utf-8").read().strip()
    except OSError as e:
        return 997, f"no access token: {e}"
    env = dict(os.environ)
    env["KAGGLE_API_TOKEN"] = tok
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    try:
        r = subprocess.run(["kaggle", *args], capture_output=True, text=True,
                           env=env, timeout=timeout)
        return r.returncode, (r.stdout or "") + (r.stderr or "")
    except subprocess.TimeoutExpired:
        return 998, f"timeout after {timeout}s"
    except OSError as e:
        return 999, f"transport: {e}"


def opt(name, default=None):
    a = sys.argv[1:]
    return a[a.index(name) + 1] if name in a else default


def die(msg, code=1):
    print(f"SIEGE_ABORT {msg}")
    raise SystemExit(code)


def load_manifest(path=None):
    m = json.load(open(path or MANIFEST, encoding="utf-8"))
    for k in ("slugs", "horizon_step", "chunk_steps", "chunk_max_minutes",
              "payload_dataset", "session_dataset", "cred_dataset",
              "quota_gpu_hours_per_week", "session_gpu_hours_per_chunk"):
        if k not in m:
            die(f"manifest missing {k}")
    return m


# ── GATE 1: quota ────────────────────────────────────────────────────────────
def gate_quota(manifest, entries):
    used = L.quota_used(entries)
    est = float(manifest["session_gpu_hours_per_chunk"])
    allow = float(manifest["quota_gpu_hours_per_week"])
    print(f"GATE 1 quota: {used:.2f} GPU-h committed in the rolling 7 days, "
          f"allowance {allow:.0f}, this chore costs {est:.2f}")
    if used + est > allow:
        die(f"the weekly allowance would be exceeded ({used:.2f} + {est:.2f} > "
            f"{allow:.0f} GPU-h). Wait for the window to roll, or raise the "
            f"allowance deliberately in the manifest.", code=2)
    print(f"GATE 1 PASS — {allow - used - est:.2f} GPU-h of headroom after this chore")


# ── GATE 2: THE CONTINUITY GATE ──────────────────────────────────────────────
def gate_session_contract(manifest):
    """ATLAS_TOTAL must be the GLOBAL horizon in every chunk. If it is not, the LR
    cosine silently restarts at each session boundary and the campaign becomes a
    sequence of warmup restarts that LOOKS like one run on the loss curve. This is
    the single most dangerous mis-setting in the design, so it is a hard gate
    rather than a comment."""
    sdir = None
    for name in sorted(os.listdir(DATA)):
        d = os.path.join(DATA, name)
        p = os.path.join(d, "dataset-metadata.json")
        if not os.path.exists(p):
            continue
        if json.load(open(p, encoding="utf-8")).get("id") == manifest["session_dataset"]:
            sdir = d
            break
    if not sdir:
        die(f"no local dataset directory declares {manifest['session_dataset']} — "
            f"a push would 404")
    sp = os.path.join(sdir, "atlas_session.json")
    sess = json.load(open(sp, encoding="utf-8"))
    print(f"GATE 2 session contract from {os.path.relpath(sp, BASE)}:")
    for k in ("ATLAS_TOTAL", "ATLAS_STEPS", "ATLAS_MAX_MINUTES", "ATLAS_LR",
              "ATLAS_WARMUP", "ATLAS_VAL_SEGS", "ATLAS_HB_EVERY"):
        print(f"    {k} = {sess.get(k)}")
    horizon = int(manifest["horizon_step"])
    if int(sess.get("ATLAS_TOTAL", 0)) != horizon:
        die(f"ATLAS_TOTAL is {sess.get('ATLAS_TOTAL')} but the campaign horizon is "
            f"{horizon}. The LR cosine would restart in every chunk: this is a "
            f"CONTINUITY BREAK, not a preference.")
    if int(sess.get("ATLAS_STEPS", 0)) != int(manifest["chunk_steps"]):
        die(f"ATLAS_STEPS {sess.get('ATLAS_STEPS')} is not the manifest's chunk "
            f"length {manifest['chunk_steps']}")
    if int(sess.get("ATLAS_MAX_MINUTES", 0)) != int(manifest["chunk_max_minutes"]):
        die(f"ATLAS_MAX_MINUTES {sess.get('ATLAS_MAX_MINUTES')} != manifest "
            f"{manifest['chunk_max_minutes']} — the graceful stop must agree with "
            f"the length the ledger records")
    print("GATE 2 PASS — one global cosine, and the graceful stop agrees with the "
          "chunk length")
    return sess


# ── GATE 3: the parent really published a checkpoint ─────────────────────────
def gate_parent(plan):
    """THE LAW OF PERSISTED STATE, applied to the chain: a checkpoint that is not in
    the parent's output manifest does not exist, whatever its log said. Retryable
    (code 2) because a just-COMPLETED version can still be finalising its output."""
    if not plan["parent"]:
        print("GATE 3 parent: none — this is the cold start of the campaign")
        return
    rc, st = kaggle(["kernels", "status", plan["parent"]])
    st = st.strip()
    print(f"GATE 3 parent {plan['parent']} status: {st[-60:]}")
    if "COMPLETE" not in st:
        die(f"parent {plan['parent']} is not COMPLETE — cannot chain from it yet",
            code=2)
    rc, man = kaggle(["kernels", "files", plan["parent"]])
    if "atlas_ckpt.bin" not in man:
        die(f"parent {plan['parent']} is COMPLETE but atlas_ckpt.bin is NOT in its "
            f"output manifest. The chain has no checkpoint to resume from.", code=2)
    for line in man.strip().splitlines():
        if "atlas_ckpt" in line or "name" in line.lower():
            print("    " + line.strip()[:120])
    print(f"GATE 3 PASS — parent's checkpoint is published")


POLL_EVERY = 60


def materialize(manifest, plan):
    """Build the chunk's kernel directory. Two invariants are enforced here: the
    engine is a byte-identical COPY of the gated snapshot (a chunk that ran a
    different binary than the one the gates approved would make every gate a lie),
    and a chore can only be pushed once."""
    cdir = os.path.join(CHUNKS, f"c{plan['chunk']}")
    os.makedirs(cdir, exist_ok=True)
    pending = os.path.join(cdir, "pending.json")
    if os.path.exists(pending) and "--force" not in sys.argv:
        p = json.load(open(pending, encoding="utf-8"))
        die(f"chore {plan['chunk']} was already materialised {p.get('at')} for "
            f"{p.get('slug')} and is not in the ledger. Re-pushing would spend the "
            f"quota twice. Inspect it, then re-run with --force.", code=2)

    tpl = os.path.join(BASE, manifest["kernel_dir_template"])
    meta = json.load(open(os.path.join(tpl, "kernel-metadata.json"), encoding="utf-8"))
    src = os.path.join(tpl, "ascent.py")
    shutil.copy(src, os.path.join(cdir, "ascent.py"))
    idx = manifest["slugs"].index(plan["slug"])
    meta["id"] = plan["slug"]
    meta["title"] = f"Atlas T4 Siege {chr(65 + idx)}"
    meta["dataset_sources"] = [manifest["payload_dataset"],
                               manifest["session_dataset"],
                               manifest["cred_dataset"]]
    meta["kernel_sources"] = [plan["parent"]] if plan["parent"] else []
    with open(os.path.join(cdir, "kernel-metadata.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)
    print(f"MATERIALIZED {os.path.relpath(cdir, BASE)}  engine sha {_sha(src)[:16]}")
    print(f"    id             {meta['id']}")
    print(f"    dataset_sources{meta['dataset_sources']}")
    print(f"    kernel_sources {meta['kernel_sources']}   <- the chain edge")
    return cdir


def mark_pending(cdir, plan):
    """The once-only token, written immediately BEFORE the push. A dry run does not
    write it, so rehearsing the whole flow costs nothing and blocks nothing."""
    with open(os.path.join(cdir, "pending.json"), "w", encoding="utf-8") as fh:
        json.dump({"chunk": plan["chunk"], "slug": plan["slug"],
                   "at": datetime.now(timezone.utc).isoformat(),
                   "ascent_sha": _sha(os.path.join(cdir, "ascent.py"))}, fh, indent=1)


def _sha(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for c in iter(lambda: fh.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def decode(raw):
    """Kaggle returns the log as a JSON array whose entries are separated by "\\n,".
    The old per-line parse yielded 0 chars and the poll loop was blind (push_logs.py
    carries the same fix); this is the same normalisation, kept in one place here."""
    try:
        arr = json.loads(raw.replace("\n,", ","))
    except Exception:
        return ""
    if isinstance(arr, dict):
        arr = [arr]
    return "".join(o.get("data", "") for o in arr if isinstance(o, dict))


def fetch_logs(slug):
    rc, raw = kaggle(["kernels", "logs", slug])
    return decode(raw)


def progress_line():
    """Pull the heartbeat WHILE the chunk is running — the entire point of the
    pulse. Never fatal: if the dataset is not readable yet, say so and carry on."""
    try:
        r = subprocess.run([sys.executable, os.path.join(TOOLS, "hb_pull.py"),
                            "--quiet"], capture_output=True, text=True, timeout=300)
        for ln in (r.stdout or "").splitlines():
            if ln.startswith("HB_SUMMARY"):
                s = json.loads(ln[len("HB_SUMMARY "):])
                if s.get("step_last"):
                    return (f"step {s['step_last']:,} loss {s.get('loss_last')} "
                            f"val {s.get('val_last')} {s.get('ms_median')} ms "
                            f"({s.get('elapsed_min')} min)")
                return "heartbeat up, no metrics yet"
    except Exception as e:
        return f"heartbeat unavailable ({type(e).__name__})"
    return "heartbeat unchanged"


def push_and_poll(manifest, plan, cdir):
    rc, out = kaggle(["kernels", "push", "-p", cdir], timeout=900)
    print(f"PUSH rc={rc} {out.strip()[-300:]}")
    if rc != 0:
        die(f"push failed — nothing was spent: {out.strip()[-300:]}")
    budget = (int(manifest["chunk_max_minutes"]) + 75) * 60
    t0 = time.time()
    st = ""
    while time.time() - t0 < budget:
        time.sleep(POLL_EVERY)
        rc, st = kaggle(["kernels", "status", plan["slug"]])
        st = st.strip()
        mins = (time.time() - t0) / 60.0
        if int(mins) % 5 == 0:
            print(f"  t+{mins:5.1f} min  {progress_line()}")
        print(f"  t+{mins:5.1f} min  status {st[-44:]}")
        if any(s in st for s in ("COMPLETE", "ERROR", "CANCELLED", "CANCELED")):
            break
    else:
        die(f"poll budget exhausted after {budget // 60} min without a terminal "
            f"status — the chore may still be running; check it by hand", code=2)
    print(f"POLL_DONE {st}")
    log = fetch_logs(plan["slug"])
    print(f"LOG captured {len(log)} chars")
    return st, log


STEP_RE = re.compile(r"^step (\d+) epoch (\d+) loss ([-\w.+]+) lr ([-\w.+]+) "
                     r"grad_norm ([-\w.+]+) ms (\d+) vram_mb (\d+) elapsed_min (\d+)$",
                     re.M)
VAL_RE = re.compile(r"^val step (\d+) loss ([-\w.+]+)\s*$", re.M)
PRETRAIN_RE = re.compile(r"^val step (\d+) loss ([-\w.+]+) pre_training$", re.M)
CKPT_RE = re.compile(r"^CKPT_WRITTEN step (\d+) path (\S+) bytes (\d+)$", re.M)

# How far a chunk's held-out loss may sit from the previous chunk's last reading
# before it is worth a human's attention. They are DIFFERENT steps (a chunk ends on
# a checkpoint step; validation runs every ATLAS_VAL_EVERY), so this is a TREND
# band, not an equality — it catches a restarted or corrupted state, which shows up
# as a jump, not a wobble.
VAL_TREND_TOL = 0.75


def forensics(plan, log, manifest, prev_entry):
    """Grade a finished chunk's log. Returns (fields, problems). A chunk with
    problems is NOT recorded and NOT chained from: the campaign stops and waits."""
    problems, f = [], {}
    steps = [(int(a), int(b), float(c), int(g)) for a, b, c, _lr, _gn, g, _v, _e
             in STEP_RE.findall(log)]
    vals = [(int(a), float(b)) for a, b in VAL_RE.findall(log)]
    pre = PRETRAIN_RE.search(log)
    ck = CKPT_RE.findall(log)

    m = re.search(r"^training_steps (\d+) from_step (\d+)", log, re.M)
    if not m:
        problems.append("no training_steps line — the engine never reached the loop")
    else:
        f["requested_steps"] = int(m.group(1))
        f["step_from"] = int(m.group(2))
        if f["step_from"] != plan["step_from"]:
            problems.append(
                f"CHAIN BREAK: the engine resumed from step {f['step_from']} but the "
                f"ledger says chunk {plan['chunk']} starts at {plan['step_from']}")

    # ── the checkpoint is the only authority on where a chunk ended ──────────
    f["ckpt_step"] = max((int(s) for s, _p, _b in ck), default=0)
    f["ckpt_bytes"] = max((int(b) for _s, _p, b in ck), default=0)
    f["ckpt_writes"] = len(ck)
    if not ck:
        problems.append("NO CHECKPOINT WRITTEN — the chunk would burn quota and "
                        "leave nothing to chain from")
    fs = re.search(r"^final_step (\d+)", log, re.M)
    f["final_step"] = int(fs.group(1)) if fs else None
    if f["final_step"] is not None and f["ckpt_step"] and \
            f["final_step"] != f["ckpt_step"]:
        problems.append(f"the last checkpoint (step {f['ckpt_step']}) disagrees with "
                        f"final_step {f['final_step']}")
    if f["step_from"] is not None and f["ckpt_step"] <= f["step_from"]:
        problems.append(f"the chunk ended at step {f['ckpt_step']}, not later than it "
                        f"started ({f['step_from']}) — the chain cannot advance")

    # ── the cold-start / resume expectation ─────────────────────────────────
    if plan["chunk"] == 1:
        if "RESUME_NONE" not in log:
            problems.append("chunk 1 was supposed to start COLD but did not report "
                            "RESUME_NONE — a stray checkpoint was mounted")
    else:
        if "RESUME_FOUND" not in log:
            problems.append(f"chunk {plan['chunk']} did not find a checkpoint to "
                            f"resume from — this is a RESTART, not a continuation")
        if "RESUME_PARITY_OK" not in log:
            problems.append("RESUME_PARITY_OK is absent: the restored weights did not "
                            "pass the engine's own CPU-vs-GPU loss parity guard")

    # ── the boundary trend ──────────────────────────────────────────────────
    f["pre_training_val"], f["pre_training_step"] = None, None
    if pre:
        f["pre_training_step"] = int(pre.group(1))
        f["pre_training_val"] = float(pre.group(2))
        if prev_entry and prev_entry.get("val_loss_last") is not None:
            d = abs(f["pre_training_val"] - float(prev_entry["val_loss_last"]))
            print(f"  boundary: chunk {plan['chunk'] - 1} last held-out "
                  f"{prev_entry['val_loss_last']} -> this chunk pre-training "
                  f"{f['pre_training_val']} (|Δ| {d:.4f}, band {VAL_TREND_TOL})")
            if d > VAL_TREND_TOL:
                problems.append(f"held-out loss jumped {d:.4f} across the session "
                                f"boundary — investigate before chaining")
    elif plan["chunk"] > 1:
        problems.append("a resumed chunk printed no pre_training held-out reading")

    # ── the run finished, and finished cleanly ──────────────────────────────
    if "T4_ASCENT_OK" not in log and "ASCENT_OK" not in log:
        problems.append("neither T4_ASCENT_OK nor ASCENT_OK is in the log")
    if "TIME_BUDGET_REACHED" in log:
        print("  the chunk hit ATLAS_MAX_MINUTES and stopped gracefully "
              "(expected for a session-sized chunk)")

    f["train_loss_first"] = steps[0][2] if steps else None
    f["train_loss_last"] = steps[-1][2] if steps else None
    f["val_loss_last"] = vals[-1][1] if vals else None
    f["step_last_seen"] = steps[-1][0] if steps else None
    f["pulses"] = log.count("HB pulse ")
    f["time_budget"] = "TIME_BUDGET_REACHED" in log
    return f, problems


def cmd_plan(manifest, entries):
    horizon = int(manifest["horizon_step"])
    done = entries[-1]["step_to"] if entries else 0
    print("=" * 78)
    print(f"CAMPAIGN {manifest['campaign']}")
    print("=" * 78)
    print(f"  horizon   {horizon:,} steps, {manifest['chunk_steps']:,}/chunk "
          f"~{manifest['training_gpu_hours_per_chunk']} GPU-h each")
    print(f"  progress  {done:,} / {horizon:,} ({100.0 * done / horizon:.2f}%) "
          f"— {len(entries)} chunk(s) recorded")
    print(f"  quota     {L.quota_used(entries):.2f} of "
          f"{manifest['quota_gpu_hours_per_week']:.0f} GPU-h in the last 7 days")
    if done >= horizon:
        print("  CAMPAIGN_COMPLETE — the epoch is finished")
        return 0
    print("  next chores:")
    ent = list(entries)
    for _ in range(6):
        p = L.next_chunk(manifest, ent)
        if p["complete"]:
            break
        print(f"    c{p['chunk']:<3} {p['slug'].split('/')[-1]:<20} "
              f"{p['step_from']:>9,} -> {p['step_to_target']:>9,}   "
              f"parent {p['parent'] or '(cold start)'}")
        ent.append({"chunk": p["chunk"], "step_to": p["step_to_target"]})
    train_h = (manifest["training_gpu_hours_per_chunk"] * horizon
               / manifest["chunk_steps"])
    tot_h = (manifest["session_gpu_hours_per_chunk"] * horizon
             / manifest["chunk_steps"])
    per_week = manifest["quota_gpu_hours_per_week"]
    print(f"  arithmetic {train_h:.0f} GPU-h of training + session overhead "
          f"= {tot_h:.0f} GPU-h")
    print(f"             at {per_week:.0f} GPU-h/week that is "
          f"~{tot_h / per_week:.1f} weeks for the epoch, "
          f"~{horizon / manifest['chunk_steps']:.0f} chunks")
    print("  NOTE the binding constraint is the WEEKLY QUOTA, not the session "
          "length: larger chunks do not buy calendar time, they only buy fewer "
          "handovers.")
    return 0


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "plan"
    manifest = load_manifest(opt("--manifest"))
    entries = L.load(opt("--ledger"))
    if cmd == "plan":
        return cmd_plan(manifest, entries)
    if cmd == "journal":
        print(f"JOURNAL_WRITTEN {L.journal(entries, manifest, opt('--journal'))}")
        return 0
    if cmd == "heartbeat":
        return subprocess.run([sys.executable, os.path.join(TOOLS, "hb_pull.py"),
                               *sys.argv[2:]]).returncode
    if cmd != "next":
        raise SystemExit(__doc__)

    dry = "--dry-run" in sys.argv
    plan = L.next_chunk(manifest, entries)
    if plan["complete"]:
        print("CAMPAIGN_COMPLETE — the epoch is finished; nothing to push")
        return 0
    print("=" * 78)
    print(f"CHORE c{plan['chunk']}  slug {plan['slug']}  "
          f"parent {plan['parent'] or '(cold start)'}")
    print(f"  steps {plan['step_from']:,} -> at most {plan['step_to_target']:,} "
          f"(the checkpoint, not this plan, decides where it ends)")
    print("=" * 78)

    gate_quota(manifest, entries)
    gate_session_contract(manifest)
    gate_parent(plan)
    cdir = materialize(manifest, plan)

    r = subprocess.run([sys.executable, os.path.join(TOOLS, "preflight.py"),
                        os.path.relpath(cdir, BASE)], cwd=BASE, capture_output=True,
                       text=True)
    print(r.stdout[-2500:])
    if r.returncode != 0:
        die(f"preflight failed for {os.path.relpath(cdir, BASE)}: {r.stderr[-500:]}")

    if dry:
        print("DRY_RUN — every gate passed, nothing was pushed, no quota spent")
        return 0

    mark_pending(cdir, plan)
    st, log = push_and_poll(manifest, plan, cdir)
    logpath = os.path.join(TOOLS, f"_kaggle_log_siege_c{plan['chunk']}.txt")
    with open(logpath, "w", encoding="utf-8") as fh:
        fh.write(log)
    print(f"LOG_WRITTEN {os.path.relpath(logpath, BASE)}")

    f, problems = forensics(plan, log, manifest, entries[-1] if entries else None)
    if problems:
        for p in problems:
            print("PROBLEM " + p)
        die(f"chore c{plan['chunk']} failed forensics — NOT recorded and NOT chained "
            f"from. A human reads the log first: {os.path.relpath(logpath, BASE)}")
    if f["ckpt_step"] >= int(manifest["horizon_step"]):
        print("  the epoch's last step has been reached")

    ms = re.search(r"KernelWorkerStatus\.(\w+)", st)
    pending = json.load(open(os.path.join(cdir, "pending.json"), encoding="utf-8"))
    entry = {
        "chunk": plan["chunk"], "slug": plan["slug"], "parent": plan["parent"],
        "pushed_at": datetime.now(timezone.utc).isoformat(),
        "status": ms.group(1) if ms else "UNKNOWN",
        "step_from": plan["step_from"], "step_to": f["ckpt_step"],
        "ckpt_step": f["ckpt_step"], "ckpt_bytes": f["ckpt_bytes"],
        "ckpt_writes": f["ckpt_writes"], "requested_steps": f.get("requested_steps"),
        "final_step": f["final_step"], "time_budget": f["time_budget"],
        "train_loss_first": f["train_loss_first"],
        "train_loss_last": f["train_loss_last"],
        "val_loss_last": f["val_loss_last"],
        "pre_training_val": f["pre_training_val"],
        "pre_training_step": f["pre_training_step"],
        "pulses": f["pulses"], "engine_sha256": pending.get("ascent_sha"),
        "session_gpu_hours": manifest["session_gpu_hours_per_chunk"],
        "log": os.path.relpath(logpath, BASE),
    }
    L.append(entry)
    L.journal(entries + [entry], manifest)
    pct = 100.0 * entry["step_to"] / int(manifest["horizon_step"])
    print(f"SIEGE_CHUNK_RECORDED c{entry['chunk']} step_to {entry['step_to']:,} "
          f"({pct:.2f}% of the epoch) loss {entry['train_loss_first']} -> "
          f"{entry['train_loss_last']} val {entry['val_loss_last']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())




