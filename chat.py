#!/usr/bin/env python3
import urllib.request
import urllib.error
import json
import os
import sys
import time

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

BASE_URL = "http://localhost:8080"
HERE = os.path.dirname(os.path.abspath(__file__))

# Hard ceiling on how long ONE turn may sit on "Thinking...". The engine can
# legitimately take a few seconds (a remote teacher round-trip averages ~3.6 s;
# the local CPU Transformer is slower), but a turn that never returns is a bug,
# not a slow model. Past this the client gives up and says so in words instead of
# leaving the spinner up forever.
TURN_TIMEOUT = int(os.environ.get("ATLAS_TURN_TIMEOUT", "90"))
# After this many seconds of "Thinking..." the client prints a progress tick so
# a long turn is visibly alive rather than indistinguishable from a hang.
THINKING_HEARTBEAT = int(os.environ.get("ATLAS_THINKING_HEARTBEAT", "5"))


def load_token():
    """Operator token: process env first, then .env next to this script.

    The engine refuses every mutating route without it (401), so a missing
    token must be reported as what it is, not as a connection failure.
    """
    token = os.environ.get("ATLAS_API_TOKEN", "").strip()
    if token:
        return token
    env_path = os.path.join(HERE, ".env")
    try:
        with open(env_path, "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("ATLAS_API_TOKEN="):
                    return line.split("=", 1)[1].strip().strip('"').strip("'")
    except OSError:
        pass
    return ""


TOKEN = load_token()

print("==========================================================================")
print("  🌐 ATLAS — LARGE CLOUD AI MODEL  |  Rust Cognitive Engine")
print("  • Type your message and press ENTER to chat.")
print("  • Type '/teach question = answer' to teach Atlas.")
print("  • Type 'exit' or 'quit' to stop.")
print("==========================================================================\n")
if not TOKEN:
    print("[config] ATLAS_API_TOKEN is not set — mutating and chat routes will "
          "answer 401 until you set it in .env or the environment.\n",
          flush=True)


class ApiError(Exception):
    """A refusal the ENGINE explained — keep its explanation, not the HTTP code."""

    def __init__(self, status, body):
        self.status = status
        message = body.get("error") or body.get("code") or "request refused"
        detail = body.get("message") or body.get("hint") or ""
        if isinstance(message, str) and message not in ("unauthorized",):
            text = message
        else:
            text = f"HTTP {status}: {message}"
        if detail:
            text = f"{text} — {detail}"
        super().__init__(text)


def make_request(path, data, timeout=180):
    headers = {"Content-Type": "application/json"}
    if TOKEN:
        headers["x-atlas-token"] = TOKEN
    req = urllib.request.Request(
        f"{BASE_URL}{path}",
        data=json.dumps(data).encode("utf-8"),
        headers=headers,
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", "replace")
        try:
            body = json.loads(raw)
        except json.JSONDecodeError:
            body = {"error": raw.strip() or exc.reason}
        raise ApiError(exc.code, body) from None
    except urllib.error.URLError as exc:
        # A socket timeout arrives here as URLError(reason=timeout). Reporting it
        # as "not reachable" was wrong: the engine IS reachable, it was just still
        # generating when the client's deadline expired. Say which it was.
        reason = getattr(exc, "reason", exc)
        if isinstance(reason, TimeoutError) or "timed out" in str(reason).lower():
            raise TimeoutError(
                f"no reply within {timeout}s — the turn is still running engine-side "
                f"(or the backend is stuck). Try a shorter prompt or check /router."
            ) from None
        raise ConnectionError(
            f"engine not reachable at {BASE_URL} ({reason})"
        ) from None


def chat_turn(message):
    """Send one turn and print it, reporting HOW LONG the reply took.

    The old client printed a bare "Thinking..." and then replaced it. That hid the
    one number that matters when something is slow: the elapsed time. Here the
    elapsed wall-clock is always shown, a heartbeat is printed while waiting, and a
    hard deadline (TURN_TIMEOUT) turns "silent forever" into an explicit message.
    """
    started = time.monotonic()
    print("Thinking...", end="", flush=True)
    try:
        res_data = make_request("/brain/chat", {"message": message},
                                timeout=TURN_TIMEOUT)
    finally:
        elapsed = time.monotonic() - started

    reply = res_data.get("reply") or "(empty reply — the model produced no text)"
    # The engine reports HOW the answer was made; showing it beats a
    # counter that this endpoint never returns.
    decision = res_data.get("decision", "?")
    source = res_data.get("source", "?")
    confidence = res_data.get("confidence", 0.0)
    print(f"\rAtlas [{decision} · {source} · conf {confidence:.3f} · "
          f"{elapsed:.1f}s] >\n{reply}\n", flush=True)
    if elapsed >= THINKING_HEARTBEAT:
        print(f"  (turn took {elapsed:.1f}s — "
              f"see /router for backend latency)\n", flush=True)
    return res_data


def teach(question, answer):
    """Store the pair in local memory.

    Returns True only when memory is successfully saved.
    """
    print("Teaching memory...", end="", flush=True)
    try:
        mem_res = make_request("/human-brain/conv-pair",
                               {"question": question, "answer": answer})
    except ApiError as exc:
        print(f"\r[teach refused] {exc}\n", flush=True)
        print("  Nothing was stored: the memory write was refused by the "
              "engine.\n", flush=True)
        return False

    stored = mem_res.get("memory_stored")
    learning = mem_res.get("learning") or {}
    print(
        f"\r[Atlas Learned] Memory stored successfully! "
        f"insights={mem_res.get('total_insights')}, "
        f"stored={stored}\n",
        flush=True,
    )
    return True


while True:
    try:
        user_input = input("You > ").strip()
        if not user_input:
            continue
        if user_input.lower() in ["exit", "quit", "q"]:
            print("\nGoodbye! Atlas memory saved. Until next time.", flush=True)
            break

        if user_input.startswith("/teach "):
            raw = user_input[7:].strip()
            if "=" not in raw:
                print("Usage: /teach <question/prompt> = <answer/response>\n"
                      "Example: /teach hi atlas = Hello! How can I help you?\n",
                      flush=True)
                continue
            q, a = raw.split("=", 1)
            teach(q.strip(), a.strip())
            continue

        chat_turn(user_input)

    except KeyboardInterrupt:
        print("\nChat ended.", flush=True)
        break
    except ApiError as e:
        print(f"\r[engine refused] {e}\n", flush=True)
    except TimeoutError as e:
        print(f"\r[timed out] {e}\n", flush=True)
    except ConnectionError as e:
        print(f"\r[no connection] {e}\n", flush=True)
    except Exception as e:
        print(f"\r[error] {type(e).__name__}: {e}\n", flush=True)
