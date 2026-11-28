"""siege_selftest.py — grade the QUARTERMASTER offline, against the shipped code.

WHY THIS EXISTS
---------------
siege_run.forensics() is the gate that decides whether an 8-hour chunk counts and
whether the campaign daisy-chains from it. Too lenient and a broken chain is recorded
as success, so the epoch becomes a string of silent restarts. Too strict and a
perfectly good chunk is discarded with its quota. Both failures are invisible until a
GPU session has already paid for them, so the grader is exercised here against
synthetic logs shaped exactly like the engine's real output.

Imported rather than re-typed: siege_run.py has no import side effects, so this tests
the function that ships.

USAGE
    python siege_selftest.py
"""
import os
import sys
import tempfile

TOOLS = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(TOOLS)
sys.path.insert(0, TOOLS)

import siege_run as S  # noqa: E402
import siege_ledger as L  # noqa: E402

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

PASS = 0
FAIL = 0


def check(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  ok   {name}")
    else:
        FAIL += 1
        print(f"  FAIL {name}  {detail}")


def make_log(step_from=0, n_steps=33000, ckpt_step=None, resumed=0,
             parity=True, final_marker=True, tb=False, pre_val=None,
             val_last=5.40, ckpt_bytes=736000000, final_step=None, log_every=1000,
             val_every=1000):
    """A log shaped like the engine's real output."""
    if ckpt_step is None:
        ckpt_step = step_from + n_steps
    if final_step is None:
        final_step = ckpt_step
    lines = ["SESSION_PARAMS {\"ATLAS_STEPS\": \"33000\", \"ATLAS_TOTAL\": \"496713\"}",
             "HB_STARTED thread=atlas-heartbeat every=2000 dataset=x",
             "RESUME_FOUND" if resumed is not None else "RESUME_NONE",
             "HB_CHUNK_SOURCE 0 resume=yes" if resumed is not None
             else "HB_CHUNK_SOURCE 0 resume=cold"]
    if resumed is not None:
        lines += [f"RESUMED from /kaggle/input/p/atlas_ckpt.bin at step {resumed}",
                  "resume_parity gpu 5.401000 cpu 5.401200 abs_diff 0.000200"]
        if parity:
            lines.append("RESUME_PARITY_OK")
    lines.append(f"training_steps {n_steps} from_step {step_from} lr 0.0003 "
                 f"warmup 200 total 496713 beta2 0.98 wd 0.1 clip 1")
    lines.append("data segments_per_epoch 496713 tokens_per_epoch 127158528 "
                 "shard_tokens 127162547 val_segments 16 val_tokens 4096")
    if pre_val is not None:
        lines.append(f"val step {step_from} loss {pre_val:.6f} pre_training")
    lines.append(f"epoch 0 begins at step {step_from}")
    for k in range(step_from, ckpt_step + 1, log_every):
        frac = (k - step_from) / max(1, n_steps)
        lines.append(f"step {k} epoch 0 loss {8.98 - 3.5 * frac:.6f} lr 0.0003 "
                     f"grad_norm 1.0 ms 840 vram_mb 1200 "
                     f"elapsed_min {int(840 * (k - step_from) / 60000)}")
        if k > step_from and k % val_every == 0 and k != ckpt_step:
            lines.append(f"val step {k} loss {val_last + 0.1:.6f}")
    pulses = max(1, (ckpt_step - step_from) // 2000)
    for n in range(1, pulses + 1):
        lines.append(f"HB pulse {n} step {min(step_from + 2000 * n, ckpt_step)} "
                     f"rc=0 Successfully created version {n + 1}")
    if tb:
        lines.append(f"TIME_BUDGET_REACHED after {ckpt_step - step_from} steps "
                     f"(470 min)")
    if val_last is not None:
        lines.append(f"val step {ckpt_step} loss {val_last:.6f}")
    lines.append(f"CKPT_WRITTEN step {ckpt_step} path /kaggle/working/atlas_ckpt.bin "
                 f"bytes {ckpt_bytes}")
    lines.append(f"final_step {final_step}")
    if final_marker:
        lines.append(f"CKPT_FILE /kaggle/working/atlas_ckpt.bin bytes {ckpt_bytes}")
        lines.append("ASCENT_OK")
    return "\n".join(lines) + "\n"


PLAN1 = {"chunk": 1, "slug": "a/x-a", "parent": None, "step_from": 0,
         "step_to_target": 33000}
PLAN2 = {"chunk": 2, "slug": "a/x-b", "parent": "a/x-a", "step_from": 33000,
         "step_to_target": 66000}
PREV = {"val_loss_last": 5.40, "step_to": 33000}


def main():
    print("=" * 78)
    print("SIEGE QUARTERMASTER SELFTEST (offline)")
    print("=" * 78)

    # ── 1. a good cold chunk is accepted, and read correctly ────────────────
    f, pr = S.forensics(PLAN1, make_log(resumed=None), None, None)
    check("a healthy cold chunk has no problems", pr == [], str(pr))
    check("ckpt_step comes from CKPT_WRITTEN",
          f["ckpt_step"] == 33000, str(f["ckpt_step"]))
    check("final_step agrees", f["final_step"] == 33000)
    check("ckpt_bytes captured", f["ckpt_bytes"] == 736000000)
    check("train losses captured and falling",
          f["train_loss_first"] == 8.98 and f["train_loss_last"] < 8.98)
    check("val_loss_last captured", f["val_loss_last"] == 5.40,
          str(f["val_loss_last"]))
    check("pulses counted", f["pulses"] >= 15, str(f["pulses"]))

    # ── 2. the pre_training reading must NOT be mistaken for a plain val ────
    f2, pr2 = S.forensics(PLAN2, make_log(step_from=33000, resumed=33000,
                                          pre_val=5.35), None, PREV)
    check("a healthy resumed chunk has no problems", pr2 == [], str(pr2))
    check("pre_training val IS captured as the boundary instrument",
          f2["pre_training_val"] == 5.35 and f2["pre_training_step"] == 33000, str(f2))
    check("pre_training is NOT double-counted as a plain val",
          f2["val_loss_last"] == 5.40, str(f2["val_loss_last"]))
    check("a 0.05 wobble across the boundary is tolerated", pr2 == [])

    # ── 3. THE CHAIN BREAK: resumed from the wrong step ─────────────────────
    _, pr3 = S.forensics(PLAN2, make_log(step_from=5000, resumed=5000), None, PREV)
    check("resuming from the wrong step is a CHAIN BREAK",
          any("CHAIN BREAK" in x for x in pr3), str(pr3))

    # ── 4. the state-integrity marker ───────────────────────────────────────
    _, pr4 = S.forensics(PLAN2, make_log(step_from=33000, resumed=33000,
                                         pre_val=5.35, parity=False), None, PREV)
    check("a resumed chunk without RESUME_PARITY_OK is rejected",
          any("RESUME_PARITY_OK is absent" in x for x in pr4), str(pr4))

    # ── 5. nothing to chain from ────────────────────────────────────────────
    _, pr5 = S.forensics(PLAN1,
                         make_log(resumed=None).replace("CKPT_WRITTEN",
                                                        "XX_CKPT_WRITTEN"),
                         None, None)
    check("a chunk with no checkpoint is rejected",
          any("NO CHECKPOINT WRITTEN" in x for x in pr5), str(pr5))

    # ── 6. a chunk that ended where it started cannot be chained from ───────
    # (a checkpoint written at the very step the chunk began would make the next
    # chore re-run the identical range forever — a quota-eating infinite loop)
    _, pr6 = S.forensics(PLAN1, make_log(resumed=None, n_steps=0), None, None)
    check("a chunk that advanced nowhere is rejected",
          any("cannot advance" in x for x in pr6), str(pr6))

    # ── 7. cold/resume expectations are enforced BOTH ways ─────────────────
    _, pr7 = S.forensics(PLAN1, make_log(resumed=0), None, None)
    check("chunk 1 that found a checkpoint is rejected (stray mount)",
          any("supposed to start COLD" in x for x in pr7), str(pr7))
    _, pr8 = S.forensics(PLAN2, make_log(step_from=33000, resumed=None), None, PREV)
    check("a resumed chunk with no checkpoint is rejected (silent restart)",
          any("did not find a checkpoint" in x for x in pr8), str(pr8))

    # ── 8. the boundary jump is caught ──────────────────────────────────────
    _, pr9 = S.forensics(PLAN2, make_log(step_from=33000, resumed=33000,
                                         pre_val=9.10), None, PREV)
    check("a 3.7 jump in held-out loss across the boundary is rejected",
          any("jumped" in x for x in pr9), str(pr9))

    # ── 9. disagreement between the two step authorities ───────────────────
    _, pr10 = S.forensics(PLAN1, make_log(resumed=None, final_step=12345), None, None)
    check("final_step disagreeing with the last checkpoint is rejected",
          any("disagrees" in x for x in pr10), str(pr10))

    # ── 10. a run that did not finish cleanly ──────────────────────────────
    _, pr11 = S.forensics(PLAN1, make_log(resumed=None, final_marker=False), None,
                          None)
    check("a chunk that did not report ASCENT_OK is rejected",
          any("ASCENT_OK" in x for x in pr11), str(pr11))

    # ── 11. a GRACEFUL partial chunk is ACCEPTED (this is the design) ──────
    f12, pr12 = S.forensics(PLAN1, make_log(resumed=None, n_steps=31500, tb=True),
                            None, None)
    check("a chunk stopped by ATLAS_MAX_MINUTES is accepted", pr12 == [], str(pr12))
    check("its true end is the checkpoint's step, not the plan's",
          f12["ckpt_step"] == 31500, str(f12["ckpt_step"]))
    check("the time-budget flag is recorded", f12["time_budget"] is True)

    # ── 12. a partial chunk chains from its REAL end ───────────────────────
    manifest = {"first_chunk": 1, "chunk_steps": 33000, "horizon_step": 496713,
                "quota_gpu_hours_per_week": 28, "slugs": ["a/x-a", "a/x-b"]}
    with tempfile.TemporaryDirectory() as tmp:
        led = os.path.join(tmp, "l.jsonl")
        L.append({"chunk": 1, "slug": "a/x-a", "step_from": 0, "step_to": 31500,
                  "ckpt_step": 31500, "status": "COMPLETE",
                  "session_gpu_hours": 8.2}, led)
        nxt = L.next_chunk(manifest, L.load(led))
        check("a short chunk is chained from its REAL end, not its target",
              nxt["step_from"] == 31500 and nxt["parent"] == "a/x-a", str(nxt))
        check("the next chunk is on the alternate slug", nxt["slug"] == "a/x-b")

    print("-" * 78)
    print(f"{PASS} passed, {FAIL} failed")
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())

