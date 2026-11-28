#!/usr/bin/env python3
# build_v13_dialogue.py — SPEC-v13-dialogue-corpus
# Dialogue corpus in the EXACT engine serving envelope ([SYSTEM]/[USER]/[ASSISTANT]/[END])
# + replay sampled from domain_v12 to prevent forgetting. Packed with the gated tokenizer.
#
# Run from repo root:  python src/build_v13_dialogue.py
import hashlib
import json
import os
import random
import re
import subprocess
import sys
import urllib.request

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(REPO, "data", "corpus", "download_v13")
OUT = os.path.join(REPO, "data", "corpus", "domain_v13")
V12_JSONL = os.path.join(REPO, "data", "corpus", "domain_v12", "mixed_train.jsonl")
PACK_SHARD = os.path.join(REPO, "target", "release", "pack_shard.exe")
VOCAB = os.path.join(REPO, "checkpoints", "tokenizer_domain_v10.bin")
EXPECTED_FINGERPRINT = "4edeab6b4bac90dc"

SEED = 20261103
DIALOGUE_CHARS = 38_000_000
REPLAY_CHARS = 70_000_000
THREAD_CHAR_BUDGET = 1500
USER_TURN_MAX = 600
CONTEXT_MAX = 380
REPLY_MAX = 400
OASST_MAX_PAIRS = 4

DOLLY_URL = "https://huggingface.co/datasets/databricks/databricks-dolly-15k/resolve/main/databricks-dolly-15k.jsonl"
OASST_URL = "https://huggingface.co/datasets/OpenAssistant/oasst-top1/resolve/main/oasst_top1_2023-08-25_train.jsonl"
# Canonical yanran.li zip is GONE (domain parked, serves a for-sale page). OpenRL/daily_dialog
# is a parquet conversion of the same DailyDialog data (li2017dailydialog/daily_dialog).
DAILY_URL = "https://huggingface.co/datasets/OpenRL/daily_dialog/resolve/main/data/train-00000-of-00001-f151c79abb2c1fd5.parquet"

SYSTEM_LINE = ("[SYSTEM] You are Atlas Cognitive Core, an autonomous cognitive agent. "
               "Answer the request directly and completely.")
MARKER_RE = re.compile(r"\[(END|USER|ASSISTANT|SYSTEM|GOAL|TOOLS|MEMORY)\]", re.IGNORECASE)
SENT_RE = re.compile(r"[.!?](?=\s|$)")


def download(url, dest, min_bytes=1):
    if os.path.exists(dest) and os.path.getsize(dest) >= min_bytes:
        print(f"  cache hit: {dest} ({os.path.getsize(dest)} B)")
        return dest
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    tmp = dest + ".part"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 atlas-v13"})
    done = 0
    with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
            done += len(chunk)
            if done % (20 << 20) < (1 << 20):
                print(f"    {done/1e6:.0f} MB" + (f" / {total/1e6:.0f} MB" if total else ""), flush=True)
    if done < min_bytes:
        raise RuntimeError(f"download too small: {done} B")
    os.replace(tmp, dest)
    print(f"  downloaded: {dest} ({done} B)")
    return dest


def sanitize(t):
    t = t.replace("\r", " ").replace("\t", " ")
    t = MARKER_RE.sub(" ", t)
    t = "".join(ch for ch in t if ch == "\n" or ord(ch) >= 32)
    t = re.sub(r"\n{3,}", "\n\n", t)
    t = re.sub(r"[ \t]{2,}", " ", t)
    return t.strip()


def clip_sentence(text, cap):
    if len(text) <= cap:
        return text
    cut = text[:cap]
    m = None
    for m_ in SENT_RE.finditer(cut):
        m = m_
    if m:
        return cut[: m.end()].strip()
    sp = cut.rfind(" ")
    return (cut[:sp] if sp > 40 else cut).strip()


def format_thread(pairs):
    lines = [SYSTEM_LINE]
    n = len(SYSTEM_LINE)
    for i, (u, a) in enumerate(pairs):
        add = len(u) + len(a) + len("[USER] ") + len("[ASSISTANT] ") + len("[END]") + (3 if lines else 0)
        if n + add > THREAD_CHAR_BUDGET:
            if i == 0:
                return None
            break
        lines.append(f"[USER] {u}")
        lines.append(f"[ASSISTANT] {a}")
        lines.append("[END]")
        n += add
    return "\n".join(lines)


def parse_dolly(path):
    recs = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                v = json.loads(line)
            except json.JSONDecodeError:
                continue
            inst = sanitize(v.get("instruction", ""))
            ctx = sanitize(v.get("context", ""))
            resp = sanitize(v.get("response", ""))
            if not inst or not resp:
                continue
            if ctx:
                ctx = clip_sentence(ctx, CONTEXT_MAX)
                user = f"{inst}\n\n{ctx}"
            else:
                user = inst
            user = clip_sentence(user, USER_TURN_MAX)
            resp = clip_sentence(resp, REPLY_MAX)
            if user and resp:
                recs.append((user, resp))
    return recs


def parse_chatml(text):
    turns = []
    for chunk in text.split("<|im_start|>")[1:]:
        if "<|im_end|>" not in chunk:
            continue
        body = chunk.split("<|im_end|>")[0]
        if "\n" not in body:
            continue
        role, content = body.split("\n", 1)
        turns.append((role.strip(), content.strip()))
    pairs, pending = [], None
    for role, content in turns:
        if role == "user":
            pending = content
        elif role == "assistant" and pending:
            pairs.append((pending, content))
            pending = None
    return pairs


STOP = set(("the of and to a in is it you that he was for on are with as i his they be at one have "
            "this or had by word but what some we can out other were all there when up use your how "
            "said an each she which do their time if will way about many then them write would like "
            "so these her long make thing see him two has look more day could go come did number "
            "sound no most people my over know water than call first who may down side been now find "
            "not from what think good need want help work well just").split())


def is_english(text):
    toks = re.findall(r"[A-Za-z']+", text.lower())
    if not toks:
        return False
    score = sum(1 for t in toks if t in STOP) / len(toks)
    printable = sum(1 for c in text if (c.isascii() and (c.isprintable() or c in "\n\t")) or ord(c) > 159)
    # 0.05, not 0.08: short casual replies ("Yes.") carry zero stopwords and are exactly
    # the register this corpus exists to teach — don't kill them.
    return score >= 0.05 and printable / max(1, len(text)) >= 0.95


def parse_daily(parquet_path):
    import pandas as pd
    df = pd.read_parquet(parquet_path)
    out = []
    for dialog in df["dialog"]:
        turns = [str(t).strip() for t in dialog if str(t).strip()]
        pairs = [(turns[i], turns[i + 1]) for i in range(0, len(turns) - 1, 2)]
        if pairs:
            out.append(pairs)
    return out


def build_dialogue_docs(raw_pairs, source, license_, rng, seen, is_oasst=False):
    docs = []
    dropped_lang = dropped_len = dupes = 0
    rng.shuffle(raw_pairs)
    for pairs in raw_pairs:
        if is_oasst:
            pairs = pairs[:OASST_MAX_PAIRS]
        clean = []
        ok = True
        for u, a in pairs:
            u, a = sanitize(u), sanitize(a)
            if not u or not a:
                ok = False
                break
            clean.append((clip_sentence(u, USER_TURN_MAX), clip_sentence(a, REPLY_MAX)))
        if not ok or not clean:
            dropped_len += 1
            continue
        probe = " ".join(x for p in clean for x in p)
        if is_oasst and not is_english(probe):
            dropped_lang += 1
            continue
        doc = format_thread(clean)
        if doc is None:
            dropped_len += 1
            continue
        key = hashlib.md5(re.sub(r"\s+", " ", doc.lower()).encode("utf-8")).hexdigest()
        if key in seen:
            dupes += 1
            continue
        seen.add(key)
        docs.append({"prompt": doc, "response": "", "source": source, "license": license_})
    print(f"  {source}: {len(docs)} docs (lang-dropped {dropped_lang}, short-dropped {dropped_len}, dupes {dupes})")
    return docs


def sample_replay(path, target_chars, rng, exclude_offsets=frozenset()):
    offs = []
    with open(path, "rb") as f:
        pos = 0
        for line in f:
            offs.append(pos)
            pos += len(line)
    idx = [i for i in range(len(offs)) if i not in exclude_offsets]
    rng.shuffle(idx)
    picked, chars = [], 0
    with open(path, "rb") as f:
        for i in idx:
            f.seek(offs[i])
            line = f.readline()
            if not line:
                continue
            picked.append(offs[i])
            chars += len(line)
            if chars >= target_chars:
                break
    docs = []
    with open(path, "rb") as f:
        for i, off in enumerate(picked):
            f.seek(off)
            line = f.readline()
            try:
                v = json.loads(line.decode("utf-8"))
            except (json.JSONDecodeError, UnicodeDecodeError):
                continue
            if isinstance(v.get("prompt"), str) and v["prompt"]:
                docs.append(v)
    print(f"  replay: {len(docs)} docs, {sum(len(json.dumps(d)) for d in docs)/1e6:.1f} MB jsonl")
    return docs, set(picked)


def fmt_audit(docs):
    bad_start = bad_end = bad_marker = 0
    for d in docs:
        if not d["prompt"].startswith(SYSTEM_LINE):
            bad_start += 1
        if d["prompt"].count("[END]") != d["prompt"].count("[ASSISTANT]"):
            bad_end += 1
        for seg in d["prompt"].split("[ASSISTANT] ")[1:]:
            body = seg.split("\n[END]")[0]
            if MARKER_RE.search(body):
                bad_marker += 1
    return bad_start, bad_end, bad_marker


def main():
    rng = random.Random(SEED)
    seen = set()
    os.makedirs(OUT, exist_ok=True)

    print("== downloads ==")
    dolly_p = download(DOLLY_URL, os.path.join(CACHE, "databricks-dolly-15k.jsonl"))
    oasst_p = download(OASST_URL, os.path.join(CACHE, "oasst_top1_2023-08-25_train.jsonl"))
    daily_p = download(DAILY_URL, os.path.join(CACHE, "dailydialog_train.parquet"), min_bytes=100000)

    print("== parse + format ==")
    pools = {
        "dolly-15k": build_dialogue_docs([[r] for r in parse_dolly(dolly_p)], "dolly-15k", "CC BY-SA 3.0", rng, seen),
        "daily-dialog": build_dialogue_docs(parse_daily(daily_p), "daily-dialog", "research-use (flagged)", rng, seen),
        "oasst-top1": build_dialogue_docs(
            [parse_chatml(json.loads(l)["text"]) for l in open(oasst_p, encoding="utf-8") if l.strip()],
            "oasst-top1", "Apache 2.0", rng, seen, is_oasst=True),
    }

    # val first (disjoint), then train to the dialogue budget
    val_docs, train_pools = [], {}
    for src, docs in pools.items():
        n_val = min(500, len(docs) // 10)
        val_docs.extend(docs[:n_val])
        train_pools[src] = docs[n_val:]

    total = sum(len(" ".join(d["prompt"].split("\n"))) for d in val_docs)
    print(f"  val dialogue: {len(val_docs)} docs, ~{total/1e6:.1f} M chars")

    train_dialogue = []
    budget = DIALOGUE_CHARS
    order = ["dolly-15k", "daily-dialog", "oasst-top1"]
    counts = {s: 0 for s in order}
    for src in order:
        for d in train_pools[src]:
            c = len(d["prompt"])
            if c > budget:
                break
            train_dialogue.append(d)
            counts[src] += 1
            budget -= c
    print(f"  train dialogue: {len(train_dialogue)} docs ({(DIALOGUE_CHARS - budget)/1e6:.1f} M chars)")
    print(f"    by source: {counts}")

    print("== replay from domain_v12 ==")
    replay_train, replay_val, used = [], [], set()
    replay_train, used = sample_replay(V12_JSONL, REPLAY_CHARS, rng)
    rng2 = random.Random(SEED + 1)
    replay_val, extra = sample_replay(V12_JSONL, 2_000_000, rng2, exclude_offsets=used)

    train_all = train_dialogue + replay_train
    # The trainer's validation = the LAST ATLAS_VAL_SEGS(16) fixed 255-token windows of the
    # TRAIN shard (ascent.py segment_starts; mixed_val.shard.bin is never read). Pin dialogue
    # docs at the end so the val curve measures the new skill, not a 5%-dialogue mix.
    # ~60 docs x ~700 chars ~= 42k chars ~= 9.6k tokens ~= 38 windows: all 16 val windows land
    # on dialogue, the rest still train.
    val_pin = train_dialogue[-60:]
    pinned = {id(d) for d in val_pin}
    train_all = [d for d in train_all if id(d) not in pinned]
    rng.shuffle(train_all)
    train_all.extend(val_pin)
    val_all = val_docs + replay_val
    rng2.shuffle(val_all)

    replay_ids = {id(d) for d in replay_train}
    bad = fmt_audit([d for d in train_all if id(d) not in replay_ids])
    print(f"== audit: bad_start={bad[0]} bad_end={bad[1]} bad_marker={bad[2]} ==")
    if bad[0] or bad[1] or bad[2]:
        print("AUDIT FAILED — refusing to write corpus")
        sys.exit(1)

    tr = os.path.join(OUT, "mixed_train.jsonl")
    va = os.path.join(OUT, "mixed_val.jsonl")
    with open(tr, "w", encoding="utf-8", newline="\n") as f:
        for d in train_all:
            f.write(json.dumps(d, ensure_ascii=True) + "\n")
    with open(va, "w", encoding="utf-8", newline="\n") as f:
        for d in val_all:
            f.write(json.dumps(d, ensure_ascii=True) + "\n")
    print(f"  wrote {tr} ({os.path.getsize(tr)/1e6:.1f} MB, {len(train_all)} docs)")
    print(f"  wrote {va} ({os.path.getsize(va)/1e6:.1f} MB, {len(val_all)} docs)")

    manifest = {
        "spec": "SPEC-v13-dialogue-corpus",
        "tokenizer": "checkpoints/tokenizer_domain_v10.bin",
        "fingerprint": EXPECTED_FINGERPRINT,
        "sources": [
            {"source": s, "license": lic, "train_records": counts.get(s, 0),
             "val_records": min(500, len(pools[s]) // 10)}
            for s, lic in [("dolly-15k", "CC BY-SA 3.0"), ("daily-dialog", "research-use (flagged)"),
                           ("oasst-top1", "Apache 2.0")]
        ],
        "replay": {"source": "domain_v12/mixed_train.jsonl", "train_records": len(replay_train),
                   "val_records": len(replay_val)},
        "dialogue_chars_target": DIALOGUE_CHARS,
        "replay_chars_target": REPLAY_CHARS,
        "note": ("threads use the exact engine serving envelope (identity 'Atlas Cognitive Core'); "
                 "[END] terminator after every assistant turn; replay prevents v12 forgetting"),
    }
    with open(os.path.join(OUT, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print("  manifest written")

    print("== pack ==")
    for name in ("mixed_train", "mixed_val"):
        cmd = [PACK_SHARD, "--corpus", os.path.join(OUT, name + ".jsonl"),
               "--out", os.path.join(OUT, name + ".shard.bin"), "--vocab", VOCAB]
        print(" ", " ".join(cmd))
        r = subprocess.run(cmd, capture_output=True, text=True)
        sys.stdout.write(r.stdout)
        sys.stderr.write(r.stderr)
        if r.returncode != 0:
            sys.exit(f"pack_shard failed for {name}")
        for line in r.stdout.splitlines():
            if "fingerprint" in line and EXPECTED_FINGERPRINT not in line:
                sys.exit("FINGERPRINT MISMATCH — shard was not packed with the gated tokenizer")

    print("V13 BUILD OK")


if __name__ == "__main__":
    main()
