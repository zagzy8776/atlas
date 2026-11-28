import re, io
base = r"e:\realssabot-main (1)\realssabot-main"
main_rs = open(base + r"\t4_ascent\src\main.rs", encoding="utf-8").read()
path = base + r"\kaggle_t4_ascent\ascent.py"
src = open(path, encoding="utf-8").read()
m = re.search(r"MAIN_RS = r'''(.*?)'''", src, re.S)
assert m, "MAIN_RS not found"
new_src = src[: m.start(1)] + main_rs + src[m.end(1) :]
open(path, "w", encoding="utf-8", newline="\n").write(new_src)
# Verify byte-identical round-trip.
src2 = open(path, encoding="utf-8").read()
m2 = re.search(r"MAIN_RS = r'''(.*?)'''", src2, re.S)
print("old len", len(m.group(1)), "new len", len(m2.group(1)), "identical:", m2.group(1) == main_rs)
