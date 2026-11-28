#!/usr/bin/env python3
"""Teacher-in-the-loop distillation corpus generator for Atlas.

WHAT THIS DOES
--------------
The live engine's *answers* come from a remote teacher LLM (the "remote-llm"
backend in ``src/learning/router.rs``). The local Rust Transformer that ships in
``brain_weights.bin`` is a ~50M-parameter model that has never been trained. This
script builds a supervised corpus by asking the teacher the same questions the
teacher would answer in chat, then writes ``data/distill_corpus.jsonl`` so the
local Transformer can be micro-trained on the teacher's answers via
``/brain/train``.

It deliberately reuses the SAME wire format the engine uses (openai-compatible
``POST {base}/chat/completions`` with ``{model, messages, max_tokens}``), so a
corpus produced here is byte-for-byte what the live engine already knows how to
consume. It reads credentials from ``.env`` exactly like ``chat.py``.

THE TOKENIZER TRAP (IMPORTANT)
------------------------------
``build_examples`` in ``src/main.rs`` tokenizes training text with the MODEL's
OWN tokenizer. The shipped tokenizer is byte-level (vocab 0..=255, no merges), so
every token id fits an embedding row. If ``/tokenizer/train`` is ever run with
``persist:true`` and merges are learned, ids >= 256 appear and distillation would
feed out-of-range indices into the embedding table. This script refuses to run
when the live tokenizer reports any merges, so a corpus can never be generated
against a tokenizer that would poison training.

USAGE
-----
    python distill.py                 # full run (default 150 prompts)
    python distill.py --limit 20      # smoke test
    python distill.py --out data/foo.jsonl
    python distill.py --resume        # keep already-collected rows, fill the rest
"""

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

HERE = os.path.dirname(os.path.abspath(__file__))

# The engine that will consume the corpus. We only talk to it for the pre-flight
# tokenizer guard; the teacher is called directly so a generation run never
# contends with the serving weights lock.
BASE_URL = os.environ.get("ATLAS_BASE_URL", "http://localhost:8080")
DEFAULT_OUT = os.path.join(HERE, "data", "distill_corpus.jsonl")



# ── config loading (same rules as chat.py) ───────────────────────────────────


def load_env():
    """Read `.env` next to this script into a dict without clobbering real env.

    Values already present in the process environment win, so an operator can
    override one call without editing the file.
    """
    cfg = {}
    env_path = os.path.join(HERE, ".env")
    try:
        with open(env_path, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, value = line.split("=", 1)
                cfg[key.strip()] = value.strip().strip('"').strip("'")
    except OSError:
        pass
    for key in list(cfg):
        if os.environ.get(key):
            cfg[key] = os.environ[key]
    return cfg


def teacher_config(cfg):
    """Return (url, key, model, timeout) for the OpenAI-compatible teacher.

    Mirrors ``RemoteLlmBackend::from_env`` in ``src/learning/router.rs``: a bare
    base URL (``.../v1``) gets ``/chat/completions`` appended; the key may come
    from ``ATLAS_LLM_KEY``, ``OPENAI_API_KEY`` or ``GEMINI_API_KEY``.
    """
    url = (cfg.get("ATLAS_LLM_URL") or "").strip()
    if url and "/chat/completions" not in url:
        url = url.rstrip("/") + "/chat/completions"
    key = (
        cfg.get("ATLAS_LLM_KEY")
        or cfg.get("OPENAI_API_KEY")
        or cfg.get("GEMINI_API_KEY")
        or ""
    ).strip()
    model = (cfg.get("ATLAS_LLM_MODEL") or "gpt-4o-mini").strip()
    try:
        timeout = int(cfg.get("ATLAS_LLM_TIMEOUT", "60"))
    except ValueError:
        timeout = 60
    # A single teaching call can be slower than the engine's own budget; give it
    # headroom so a slow-but-alive teacher is not mistaken for a dead one.
    return url, key, model, max(timeout, 30)


def engine_token(cfg):
    """Operator token for the engine's read-only measurement routes."""
    return (cfg.get("ATLAS_API_TOKEN") or "").strip()


# ── pre-flight guard ─────────────────────────────────────────────────────────


class PreflightError(Exception):
    """Raised when the engine's state would make distillation unsafe."""


def tokenizer_guard(token):
    """Refuse to build a corpus if the engine's tokenizer has learned merges.

    The local Transformer's embeddings only cover the 256 byte ids. A tokenizer
    with merges emits ids >= 256 into ``build_examples``, which would index past
    the embedding table during ``/brain/train`` — silently poisoning the model.
    """
    headers = {"Content-Type": "application/json"}
    if token:
        headers["x-atlas-token"] = token
    body = json.dumps({"corpus": ["preflight probe"]}).encode("utf-8")
    req = urllib.request.Request(
        f"{BASE_URL}/tokenizer/metrics", data=body, headers=headers
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, OSError) as exc:
        raise PreflightError(
            f"engine not reachable at {BASE_URL} for the tokenizer pre-flight "
            f"({exc}). Start the engine before generating a corpus."
        ) from None
    except json.JSONDecodeError:
        raise PreflightError(
            "engine returned non-JSON from /tokenizer/metrics"
        ) from None

    merges = int(data.get("merges", 0) or 0)
    vocab = int(data.get("metrics", {}).get("vocab_size", 0) or 0)
    if merges > 0:
        raise PreflightError(
            f"the live tokenizer has {merges} merges (vocab_size={vocab}). "
            "Training text is tokenized with the model's own tokenizer, so ids "
            ">= 256 would index past the embedding table and poison the model. "
            "Re-ship the byte-level tokenizer (or re-init embeddings to cover "
            "the merged vocab) before distilling."
        )
    print(f"[preflight] tokenizer OK — merges={merges}, vocab_size={vocab} "
          "(byte-level, all ids < 256)", flush=True)


# ── teacher calls ────────────────────────────────────────────────────────────


class TeacherError(Exception):
    """The teacher explained (or the transport failed) — keep the real reason."""

    def __init__(self, status, detail):
        self.status = status
        self.detail = detail
        super().__init__(f"HTTP {status}: {detail}" if status else detail)


# A short system prompt keeps the teacher terse and answer-shaped. The corpus is
# for next-token distillation, so consistent, complete-sentence answers beat
# chatty ones.
SYSTEM_PROMPT = (
    "You are a helpful expert teacher. Answer the user's question directly and "
    "accurately in at most three short sentences. Do not use markdown, bullet "
    "points, or headings — write plain prose. If the question is a request to "
    "compute something, state the final answer explicitly."
)


def ask_teacher(url, key, model, timeout, prompt, max_tokens, temperature,
                retries, backoff):
    """Ask the teacher one question, retrying transient failures with backoff.

    Returns the answer string, or raises ``TeacherError`` after the last retry so
    the caller can skip-and-continue without losing the rest of the corpus.
    """
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    data = json.dumps(payload).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {key}",
    }
    last = TeacherError(0, "no attempt made")
    for attempt in range(retries + 1):
        if attempt:
            wait = backoff * (2 ** (attempt - 1))
            print(f"    retry {attempt}/{retries} in {wait:.1f}s ...", flush=True)
            time.sleep(wait)
        req = urllib.request.Request(url, data=data, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            text = (
                body.get("choices", [{}])[0].get("message", {}).get("content", "")
            )
            text = (text or "").strip()
            if not text:
                last = TeacherError(0, "teacher returned an empty completion")
                continue
            return text
        except urllib.error.HTTPError as exc:
            raw = exc.read().decode("utf-8", "replace")
            # 4xx (except 429) won't succeed on retry — fail fast, no backoff.
            if 400 <= exc.code < 500 and exc.code != 429:
                raise TeacherError(exc.code, raw.strip()[:300]) from None
            last = TeacherError(exc.code, raw.strip()[:300])
        except urllib.error.URLError as exc:
            last = TeacherError(0, f"{getattr(exc, 'reason', exc)}")
        except (json.JSONDecodeError, TimeoutError) as exc:
            last = TeacherError(0, f"{type(exc).__name__}: {exc}")
    raise last


# ── curated, domain-agnostic prompt set ──────────────────────────────────────
# Deliberately mixed across reasoning / coding / science / general so the corpus
# teaches the Transformer varied phrasing, not one narrow template. Kept short so
# the teacher's prose answers fit comfortably under max_tokens.
PROMPTS = [
    # reasoning
    "If all roses are flowers and some flowers fade quickly, can we conclude some roses fade quickly? Explain briefly.",
    "A bat and a ball cost $1.10 together. The bat costs $1.00 more than the ball. How much is the ball?",
    "What is the next number in the sequence 2, 6, 12, 20, 30 and why?",
    "Explain why correlation does not imply causation in one or two sentences.",
    "If today is Wednesday, what day will it be 100 days from now?",
    "Three friends split a bill of $60 evenly but one forgot their wallet. How much do the other two now pay each?",
    "What is the difference between deductive and inductive reasoning?",
    "A train leaves at 3 PM travelling 60 km/h. Another leaves the same station at 4 PM travelling 90 km/h. When does the second catch the first?",
    "Explain the base-rate fallacy with a short everyday example.",
    "What logical fallacy is committed by attacking the person instead of the argument?",
    # coding
    "What does the phrase time complexity O(n log n) mean in plain language?",
    "Explain what a hash table is and when it is faster than a sorted array.",
    "What is the difference between a stack and a queue? Give one use for each.",
    "Explain what recursion is and give a simple example.",
    "What is the purpose of a version control system like Git?",
    "Why is it bad practice to store passwords in plain text?",
    "What is an API in simple terms?",
    "Explain the difference between compiled and interpreted languages.",
    "What does it mean for code to be idempotent?",
    "Describe what a race condition is in concurrent programming.",
    "What is the difference between SQL and NoSQL databases?",
    "Explain what unit testing is and why it matters.",
    "What is a null pointer and why can it crash a program?",
    "Explain the concept of immutability in programming.",
    "What is the difference between a process and a thread?",
    # science
    "What is photosynthesis and why is it important for life on Earth?",
    "Explain Newton's three laws of motion briefly.",
    "What causes the seasons on Earth?",
    "What is the difference between an atom and a molecule?",
    "Explain how vaccines train the immune system.",
    "What is gravity according to general relativity?",
    "What is the water cycle? Describe its main stages.",
    "Why does the sky appear blue during the day?",
    "What is DNA and what does it do?",
    "Explain the difference between a virus and a bacterium.",
    "What is entropy in thermodynamics?",
    "How do tectonic plates cause earthquakes?",
    "What is the greenhouse effect?",
    "Explain what a black hole is.",
    "What is the difference between mass and weight?",
    # general knowledge / language
    "What is the difference between weather and climate?",
    "Explain what inflation means in economics.",
    "What is the purpose of the United Nations?",
    "Describe the difference between a metaphor and a simile.",
    "What is supply and demand?",
    "Explain what a democracy is.",
    "What is the difference between a hypothesis and a theory in science?",
    "What is the role of the heart in the human body?",
    "Explain why sleep is important for health.",
    "What is the difference between renewable and nonrenewable energy?",
    "What is compound interest and why does it matter for saving?",
    "Describe the three branches of government in many democracies.",
    "What is the difference between empathy and sympathy?",
    "Explain what artificial intelligence is in simple terms.",
    "What is a carbon footprint?",
]


# ── driver ───────────────────────────────────────────────────────────────────


def load_existing(path):
    """Return the set of already-collected prompts (for --resume)."""
    seen = set()
    if not os.path.exists(path):
        return seen
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                seen.add(json.loads(line)["prompt"])
            except (json.JSONDecodeError, KeyError):
                continue
    return seen


def main():
    ap = argparse.ArgumentParser(description="Generate a distillation corpus "
                                             "from the Atlas teacher LLM.")
    ap.add_argument("--limit", type=int, default=len(PROMPTS),
                    help="how many prompts to answer (default: all)")
    ap.add_argument("--out", default=DEFAULT_OUT,
                    help="output JSONL path (default: data/distill_corpus.jsonl)")
    ap.add_argument("--max-tokens", type=int, default=200,
                    help="teacher max_tokens per answer (default: 200)")
    ap.add_argument("--temperature", type=float, default=0.2,
                    help="teacher sampling temperature (default: 0.2)")
    ap.add_argument("--retries", type=int, default=3,
                    help="retries per prompt on transient failure (default: 3)")
    ap.add_argument("--backoff", type=float, default=2.0,
                    help="base seconds for exponential backoff (default: 2.0)")
    ap.add_argument("--resume", action="store_true",
                    help="keep existing rows and only fetch missing prompts")
    ap.add_argument("--skip-preflight", action="store_true",
                    help="skip the tokenizer guard (NOT recommended)")
    args = ap.parse_args()

    cfg = load_env()
    url, key, model, timeout = teacher_config(cfg)
    token = engine_token(cfg)

    if not key:
        print("[config] no teacher key found (ATLAS_LLM_KEY / OPENAI_API_KEY / "
              "GEMINI_API_KEY). Set it in .env.", flush=True)
        return 2
    print(f"[config] teacher={model} @ {url}  timeout={timeout}s", flush=True)

    # Pre-flight: never build a corpus that would poison training.
    if not args.skip_preflight:
        tokenizer_guard(token)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

    done = load_existing(args.out) if args.resume else set()
    if args.resume and not done:
        print("[resume] no existing rows — starting fresh", flush=True)

    todo = [p for p in PROMPTS[: args.limit] if p not in done]
    print(f"[plan] {len(todo)} prompt(s) to fetch "
          f"({len(done)} already present)\n", flush=True)

    collected = succeeded = failed = 0
    started = time.monotonic()
    mode = "a" if args.resume else "w"
    with open(args.out, mode, encoding="utf-8") as out:
        for i, prompt in enumerate(todo, 1):
            collected += 1
            label = prompt if len(prompt) <= 60 else prompt[:57] + "..."
            print(f"[{i}/{len(todo)}] {label}", flush=True)
            t0 = time.monotonic()
            try:
                answer = ask_teacher(
                    url, key, model, timeout, prompt,
                    args.max_tokens, args.temperature,
                    args.retries, args.backoff,
                )
            except TeacherError as exc:
                failed += 1
                print(f"    SKIP ({time.monotonic() - t0:.1f}s): {exc}\n",
                      flush=True)
                continue
            dt = time.monotonic() - t0
            row = {
                "prompt": prompt,
                "response": answer,
                "model": model,
                "ts": int(time.time()),
            }
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()  # a killed run keeps every row it already paid for
            succeeded += 1
            preview = answer if len(answer) <= 80 else answer[:77] + "..."
            print(f"    OK ({dt:.1f}s, {len(answer)} chars): {preview}\n",
                  flush=True)

    elapsed = time.monotonic() - started
    print("=" * 74)
    print(f"[summary] wanted={len(todo)} succeeded={succeeded} failed={failed} "
          f"in {elapsed:.1f}s")
    print(f"[summary] wrote {os.path.abspath(args.out)}")
    print("=" * 74)
    return 0 if succeeded else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except PreflightError as exc:
        print(f"[preflight FAILED] {exc}", flush=True)
        sys.exit(3)
    except KeyboardInterrupt:
        print("\n[cancelled] partial rows already flushed to disk.", flush=True)
        sys.exit(130)

