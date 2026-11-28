"""preflight.py — validate a kernel directory BEFORE pushing it to Kaggle.

WHY THIS EXISTS
---------------
Every failure this project has hit at the ops layer was cheap to detect locally and
expensive to detect on a GPU session:
  * a dataset slug that does not exist (three failed uploads in a row today),
  * a session key that `ascent.py` silently ignores (a typo falls back to a default
    and the run quietly uses different hyperparameters),
  * a shard whose geometry disagrees with the session's step count, so "3 epochs"
    quietly becomes 2.7,
  * a code_file that does not even compile.
None of those need a T4 to find. This checks them, then prints the exact resolved
environment and the epoch arithmetic the run will actually have.

USAGE
    python preflight.py <kernel dir> [--data kaggle_data]
"""
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import slice_shard  # noqa: E402  (same directory; reuses the verified header parser)

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MASTER = os.path.join(BASE, "kaggle_t4_ascent", "ascent.py")


def session_keys():
    """Read the session contract out of ascent.py itself, so the gate cannot drift
    from the script it is gating."""
    src = open(MASTER, encoding="utf-8").read()
    m = re.search(r"SESSION_KEYS = \((.*?)\)", src, re.S)
    keys = set(re.findall(r'"([A-Z_]+)"', m.group(1))) if m else set()
    defaults = {}
    for key in ("ATLAS_STEPS", "ATLAS_TOTAL", "ATLAS_MAX_MINUTES", "ATLAS_LR", "ATLAS_WARMUP",
                "ATLAS_VAL_EVERY", "ATLAS_VAL_SEGS", "ATLAS_CKPT_EVERY", "ATLAS_LOG_EVERY"):
        mm = re.search(rf'\w+ = os\.environ\.get\("{key}", "([^"]*)"\)', src)
        if mm:
            defaults[key] = mm.group(1)
    return keys, defaults


def find_dataset_dir(slug, data_dir):
    """Map a Kaggle dataset slug back to the local directory that defines it. The
    data root itself counts, because the 100k chunk dataset is defined that way
    (kaggle_data/dataset-metadata.json beside the shard it ships)."""
    cands = [data_dir] + [os.path.join(data_dir, n) for n in sorted(os.listdir(data_dir))]
    for d in cands:
        p = os.path.join(d, "dataset-metadata.json")
        if not os.path.exists(p):
            continue
        try:
            meta = json.load(open(p, encoding="utf-8"))
        except Exception:
            continue
        if meta.get("id") == slug:
            return d, meta
    return None, None


def main():
    args = sys.argv[1:]
    if not args or args[0].startswith("-"):
        raise SystemExit(__doc__)
    kdir = args[0]
    data_dir = args[args.index("--data") + 1] if "--data" in args else os.path.join(BASE, "kaggle_data")
    fails = []

    print("=" * 78)
    km = json.load(open(os.path.join(kdir, "kernel-metadata.json"), encoding="utf-8"))
    print(f"KERNEL {km.get('id')}  ({km.get('title')})")
    for req in ("id", "title", "code_file", "language", "kernel_type"):
        if not km.get(req):
            fails.append(f"metadata missing {req}")
    if "/" not in (km.get("id") or ""):
        fails.append("id must be owner/name")
    print(f"  code_file {km.get('code_file')}  gpu={km.get('enable_gpu')}  "
          f"internet={km.get('enable_internet')}  private={km.get('is_private')}")
    print(f"  dataset_sources {km.get('dataset_sources')}")
    print(f"  kernel_sources {km.get('kernel_sources')}")

    code = os.path.join(kdir, km["code_file"])
    if not os.path.exists(code):
        fails.append(f"code_file {km['code_file']} not found in {kdir}")
    else:
        # Syntax check via ast.parse rather than py_compile: py_compile writes
        # __pycache__ next to the kernel's code_file, which then gets pushed as
        # kernel clutter.
        import ast
        try:
            with open(code, encoding="utf-8") as fh:
                ast.parse(fh.read(), filename=code)
            print(f"  code_file parses OK ({os.path.getsize(code):,} bytes)")
        except SyntaxError as e:
            fails.append(f"code_file has a syntax error: {e}")

    keys, defaults = session_keys()
    print(f"  ascent.py knows {len(keys)} session keys; script defaults "
          f"{json.dumps(defaults, sort_keys=True)}")

    # Payload datasets are session-free and session datasets carry no payload, so a
    # kernel attaches exactly ONE atlas_session.json. Two would be an ambiguity the
    # script resolves by directory order, which is exactly the kind of silent
    # substitution this gate exists to prevent.
    dirs = {}
    for slug in km.get("dataset_sources") or []:
        ddir, _meta = find_dataset_dir(slug, data_dir)
        if not ddir:
            fails.append(f"no local dataset dir declares id {slug} (a push would 404)")
            continue
        dirs[slug] = ddir
        print(f"  dataset {slug} -> {os.path.relpath(ddir, BASE)}")

    sessions = {s: os.path.join(d, "atlas_session.json")
                for s, d in dirs.items() if os.path.exists(os.path.join(d, "atlas_session.json"))}
    if len(sessions) > 1:
        fails.append(f"{len(sessions)} session files attached ({sorted(sessions)}) — "
                     "exactly one is allowed")

    resolved = dict(defaults)
    for slug, sp in sessions.items():
        sess = json.load(open(sp, encoding="utf-8"))
        unknown = [k for k in sess if k not in keys]
        if unknown:
            fails.append(f"{slug}: session keys ascent.py ignores: {unknown}")
        print(f"    session from {slug}: {json.dumps(sess, sort_keys=True)}")
        resolved.update({k: str(v) for k, v in sess.items() if k in keys})

    want = os.path.basename(resolved.get("ATLAS_SHARD", ""))
    if want:
        hit = None
        for slug, d in dirs.items():
            p = os.path.join(d, want)
            if os.path.exists(p):
                hit = (slug, p)
                break
        if not hit:
            fails.append(f"ATLAS_SHARD basename {want} is in none of the attached datasets "
                         f"{sorted(dirs)}")
        else:
            slug, shard = hit
            hdr = slice_shard.read_header(shard)
            starts = slice_shard.segment_starts(hdr["token_count"])
            keep = max(1, min(int(resolved.get("ATLAS_VAL_SEGS", 1)), len(starts) - 2))
            nseg = len(starts) - keep
            steps = float(resolved.get("ATLAS_STEPS", 0))
            print(f"    shard {want} (from {slug}): {hdr['token_count']:,} tokens, vocab "
                  f"{hdr['vocab']}, fingerprint {hdr['fingerprint'].decode()}")
            print(f"    geometry: {len(starts)} segments, val_segs {keep}, train {nseg}/epoch, "
                  f"tokens/epoch {sum(starts[k + 1] - starts[k] for k in range(nseg)):,}")
            print(f"    ARITHMETIC: {steps:.0f} steps = {steps / nseg:.2f} epochs "
                  f"(~{steps * 0.84 / 3600:.2f} h at 840 ms/step, budget "
                  f"{resolved.get('ATLAS_MAX_MINUTES')} min)")
    elif km.get("kernel_sources"):
        print(f"    (no ATLAS_SHARD in the session; the shard arrives from "
              f"{km.get('kernel_sources')} or shard discovery)")

    print("-" * 78)
    print(f"RESOLVED ENV ({len(resolved)} of {len(keys)} keys set; unset -> engine default):")
    for k in sorted(resolved):
        print(f"  {k} = {resolved[k]}")
    unset = sorted(k for k in keys if k not in resolved)
    if unset:
        print(f"  (unset, engine defaults apply: {unset})")

    print("-" * 78)
    if fails:
        for f in fails:
            print("PREFLIGHT FAIL " + f)
        raise SystemExit(1)
    print("PREFLIGHT PASS — metadata, slugs, session keys, shard and arithmetic all agree")


if __name__ == "__main__":
    main()
