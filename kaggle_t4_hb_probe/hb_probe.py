"""Heartbeat capability probe — CPU ONLY, so it costs ZERO GPU quota.

THE QUESTION
------------
The Phase D plan publishes live telemetry by versioning a tiny dataset from inside
the training kernel. That rests on three assumptions about a CLI-pushed, SCRIPT-type
Kaggle kernel, none of which has ever been tested here:

  1. the `kaggle` CLI is on the image and can reach api.kaggle.com;
  2. `kaggle_secrets` is importable and the secret KAGGLE_API_TOKEN is readable
     (Secrets are a notebook-UI feature, and these kernels are pushed as scripts);
  3. that credential can actually create/version a dataset.

Discovering a broken assumption eight hours into a chunk would cost a whole chunk's
quota for nothing. Answering it here costs about two minutes of CPU and NO GPU time
(enable_gpu is false), which is why this kernel exists instead of a guess.

It writes its verdict INTO the heartbeat dataset, so the host verifies the entire
round trip — credential, upload, download — with one pull.
"""
import json
import os
import re
import subprocess
import sys

HB_DIR = "/kaggle/working/hb"
HB_DATASET = os.environ.get("ATLAS_HB_DATASET", "amadiisdore/atlas-t4-heartbeat")
REPORT = {}


def sh(cmd, env=None, timeout=300):
    try:
        r = subprocess.run(cmd, shell=isinstance(cmd, str), capture_output=True,
                           text=True, env=env, timeout=timeout)
        out = ((r.stdout or "") + (r.stderr or "")).strip()
        return r.returncode, out
    except Exception as e:
        return 999, f"{type(e).__name__}: {e}"


def main():
    print("=" * 78)
    print("HEARTBEAT CAPABILITY PROBE (CPU only; zero GPU quota)")
    print("=" * 78)

    # ── 1. the CLI itself ────────────────────────────────────────────────────
    rc, out = sh("kaggle --version")
    REPORT["kaggle_cli"] = {"ok": rc == 0, "detail": out[:140]}
    print(f"[1] kaggle CLI: rc={rc} {out[:140]}")

    # ── 2. the credential ────────────────────────────────────────────────────
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    source = None
    try:
        import kaggle_secrets
        REPORT["kaggle_secrets_module"] = {
            "ok": True, "detail": getattr(kaggle_secrets, "__file__", "?")}
        try:
            names = list(kaggle_secrets.UserSecretsClient().get_secrets())
            REPORT["secret_names"] = {"ok": True, "detail": names}
            print(f"[2a] secrets visible to this kernel: {names}")
        except Exception as e:
            REPORT["secret_names"] = {"ok": False,
                                      "detail": f"{type(e).__name__}: {e}"}
        tok = kaggle_secrets.UserSecretsClient().get_secret("KAGGLE_API_TOKEN")
        if tok and tok.strip():
            env["KAGGLE_API_TOKEN"] = tok.strip()
            source = "secret"
            REPORT["credential"] = {"ok": True, "detail": f"secret, len={len(tok)}"}
        else:
            REPORT["credential"] = {"ok": False,
                                    "detail": "secret present but empty"}
    except Exception as e:
        REPORT["kaggle_secrets_module"] = {"ok": False,
                                           "detail": f"{type(e).__name__}: {e}"}
        REPORT["credential"] = {"ok": False,
                                "detail": f"no module ({type(e).__name__})"}
    print(f"[2] credential source: {source or 'NONE'}  "
          f"({REPORT['credential']['detail']})")

    # Fallback: a credential FILE mounted from a private dataset. This is the path
    # that needs no UI action at all, so the probe tests it explicitly and reports
    # which filename it found.
    if source is None:
        for root, _d, files in os.walk("/kaggle/input"):
            for fn in ("access_token", "kaggle.json", "kaggle_token"):
                if fn not in files:
                    continue
                try:
                    raw = open(os.path.join(root, fn), encoding="utf-8").read().strip()
                    if raw.startswith("{"):
                        d = json.loads(raw)
                        raw = (d.get("key") or d.get("access_token")
                               or d.get("token") or "").strip()
                    if raw:
                        env["KAGGLE_API_TOKEN"] = raw
                        source = f"{fn} from /kaggle/input"
                        REPORT["credential"] = {"ok": True,
                                                "detail": f"{fn} at {root}"}
                    else:
                        REPORT["credential"] = {"ok": False,
                                                "detail": f"{fn} is empty"}
                except Exception as e:
                    REPORT["credential"] = {"ok": False,
                                            "detail": f"{fn} unreadable: {e}"}
                break
            if source is not None:
                break
        print(f"[2b] after fallback: source={source or 'NONE'}")

    # 2c. The CLI must be modern enough to present a KGAT_ token AT ALL. The stock
    # image ships 2.0.2, which predates the token format — so this is not a detail,
    # it is a precondition, and it is measured here rather than discovered later.
    _, vout = sh("kaggle --version")
    m = re.search(r"(\d+)\.(\d+)\.(\d+)", vout)
    before = ".".join(m.groups()) if m else "?"
    if m and tuple(int(x) for x in m.groups()) < (2, 2, 0):
        rc, out = sh([sys.executable, "-m", "pip", "install", "-q", "--upgrade",
                      "--disable-pip-version-check", "kaggle"], timeout=900)
        _, vout2 = sh("kaggle --version")
        m2 = re.search(r"(\d+)\.(\d+)\.(\d+)", vout2)
        after = ".".join(m2.groups()) if m2 else "?"
        REPORT["cli_upgrade"] = {
            "ok": rc == 0 and bool(m2) and tuple(int(x) for x in m2.groups()) >= (2, 2, 0),
            "detail": f"pip rc={rc}: {before} -> {after} {(out or '')[-140:]}"}
    else:
        REPORT["cli_upgrade"] = {"ok": bool(m),
                                 "detail": f"{before} needs no upgrade"}
    print(f"[2c] {REPORT['cli_upgrade']['detail'][:200]}")

    # ── 3. the actual round trip: write a payload, publish the dataset ───────
    os.makedirs(HB_DIR, exist_ok=True)
    with open(os.path.join(HB_DIR, "atlas_metrics.jsonl"), "w",
              encoding="utf-8") as fh:
        fh.write(json.dumps({"k": "probe", "step": 0, "loss": None,
                             "probe": True}) + "\n")
    with open(os.path.join(HB_DIR, "dataset-metadata.json"), "w",
              encoding="utf-8") as fh:
        json.dump({"title": "Atlas T4 Heartbeat", "id": HB_DATASET,
                   "licenses": [{"name": "CC0-1.0"}]}, fh)

    # ── 3. Write the report BEFORE publishing, because the point of the probe is
    # that its verdict travels WITH the payload: a host that downloads the dataset
    # then sees the evidence without needing the kernel log. The publish outcome is
    # the one field unknowable in advance, so it is filled in below.
    REPORT["dataset_publish"] = {"ok": None,
                                 "detail": "publishing this very snapshot"}
    with open(os.path.join(HB_DIR, "probe_report.json"), "w", encoding="utf-8") as fh:
        json.dump(REPORT, fh, indent=1)

    ok, out = False, "no credential to try"
    if source is not None:
        rc, out = sh(["kaggle", "datasets", "version", "-p", HB_DIR, "-q",
                      "-m", "probe"], env=env)
        if rc != 0:
            print(f"[3] version rc={rc} — retrying as CREATE")
            rc, out = sh(["kaggle", "datasets", "create", "-p", HB_DIR, "-q"],
                         env=env)
        ok = rc == 0
        print(f"[3] dataset publish rc={rc}\n{out[:400]}")
    else:
        print("[3] SKIPPED — no credential")

    # ── 4. the verdict the host reads back ───────────────────────────────────
    REPORT["dataset_publish"] = {"ok": ok, "detail": out[:400]}
    print("HB_PROBE_REPORT " + json.dumps(REPORT))

    if REPORT.get("credential", {}).get("ok") and ok:
        print(f"HB_PROBE_VERDICT OK — telemetry channel is live (source={source})")
        return 0
    if REPORT.get("credential", {}).get("ok"):
        print("HB_PROBE_VERDICT CREDS_OK_PUBLISH_FAILED — credential works, "
              "dataset publishing does not")
    else:
        print("HB_PROBE_VERDICT NO_CREDS — fall back to a kaggle.json dataset")
    raise SystemExit(1)


if __name__ == "__main__":
    sys.exit(main())
