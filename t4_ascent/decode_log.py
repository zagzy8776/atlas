import re
base = r"e:\realssabot-main (1)\realssabot-main"
raw = open(base + r"\t4_ascent\_kaggle_raw.txt", encoding="utf-8", errors="replace").read()
chunks = re.findall(r'"data":"((?:[^"\\]|\\.)*)"', raw)
log = "".join(c.encode("utf-8").decode("unicode_escape", errors="replace") for c in chunks)
open(base + r"\t4_ascent\_kaggle_log.txt", "w", encoding="utf-8").write(log)
print("decoded chars:", len(log))
i = log.find("BUFFER AUDIT")
print("=== AUDIT REGION ===" if i >= 0 else "=== TAIL ===")
print(log[max(0, i - 300): i + 2200] if i >= 0 else log[-2500:])
