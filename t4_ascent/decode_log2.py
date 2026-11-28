import json
base = r"e:\realssabot-main (1)\realssabot-main"
raw = open(base + r"\t4_ascent\_kaggle_raw.txt", encoding="utf-8", errors="replace").read()
parts = []
for line in raw.splitlines():
    line = line.strip()
    if not line:
        continue
    try:
        o = json.loads(line)
    except Exception:
        continue
    d = o.get("data")
    if isinstance(d, str):
        parts.append(d)
log = "".join(parts)
open(base + r"\t4_ascent\_kaggle_log.txt", "w", encoding="utf-8").write(log)
print("decoded chars:", len(log))
print("BUFFER AUDIT count:", log.count("BUFFER AUDIT"))
print("VERDICT count:", log.count("VERDICT"))
print("T4_ASCENT_OK count:", log.count("T4_ASCENT_OK"))
i = log.find("BUFFER AUDIT")
print("--- context ---")
print(log[max(0, i - 1500): i + 2500])
