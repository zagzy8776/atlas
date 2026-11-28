import json
base = r"e:\realssabot-main (1)\realssabot-main"
raw = open(base + r"\t4_ascent\_kaggle_raw.txt", encoding="utf-8", errors="replace").read()
# Kaggle emits a JSON array whose entries are separated by "\n," -> normalise to a
# valid array by replacing newlines that sit between entries.
norm = raw.replace("\n,", ",")
try:
    arr = json.loads(norm)
except Exception as e:
    print("array parse failed:", e)
    arr = []
if not isinstance(arr, list):
    arr = [arr]
parts = [o.get("data", "") for o in arr if isinstance(o, dict)]
log = "".join(parts)
open(base + r"\t4_ascent\_kaggle_log.txt", "w", encoding="utf-8").write(log)
print("entries:", len(arr), "decoded chars:", len(log))
for marker in ("BUFFER AUDIT", "VERDICT", "T4_ASCENT_OK", "XRAY"):
    print(f"  {marker}: {log.count(marker)}")
