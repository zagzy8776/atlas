"""build_firstword.py — assemble the FIRST WORD kernel from the live sources.

The kernel's `ascent.py` is GENERATED, never hand-edited: the engine (`main.rs`) and
the decode table are embedded VERBATIM, so the kernel cannot drift from the pieces
that were verified locally. Re-run this after any change to main.rs or the table.

USAGE
    python t4_ascent/build_firstword.py
"""
import os
import sys

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MAIN = os.path.join(BASE, "t4_ascent", "src", "main.rs")
VOCAB = os.path.join(BASE, "data", "tok8000", "atlas_vocab.txt")
TEMPLATE = os.path.join(BASE, "t4_ascent", "_firstword_template.py")
KDIR = os.path.join(BASE, "kaggle_t4_firstword")
OUT = os.path.join(KDIR, "ascent.py")

META = {
    # Law v18: the SLUG is derived from the TITLE. "Atlas First Word" resolves to
    # `atlas-first-word`, so declare THAT id — a mismatched id makes a poller poll a
    # kernel that does not exist.
    "id": "amadiisdore/atlas-first-word",
    "title": "Atlas First Word",
    "code_file": "ascent.py",
    "language": "python",
    "kernel_type": "script",
    "is_private": True,
    "enable_gpu": False,
    "enable_internet": True,
    "dataset_sources": ["amadiisdore/atlas-t4-103-full-v1"],
    "competition_sources": [],
    "model_sources": [],
    # `kernel_sources` mounts a COMPLETE run's /kaggle/working as /kaggle/input/<slug>/,
    # so the 702 MB checkpoint never crosses the operator's link.
    "kernel_sources": ["amadiisdore/atlas-t4-generalize"],
}


def main():
    main_rs = open(MAIN, encoding="utf-8").read()
    vocab = open(VOCAB, encoding="utf-8").read()
    tmpl = open(TEMPLATE, encoding="utf-8").read()

    for marker, blobby, what in (("__MAIN_RS__", main_rs, "main.rs"),
                                 ("__VOCAB_TXT__", vocab, "decode table")):
        if tmpl.count(marker) != 1:
            sys.exit(f"FAIL: template must contain exactly one {marker}")
        if "'''" in blobby:
            sys.exit(f"FAIL: {what} contains a triple-quote — cannot embed raw")
        tmpl = tmpl.replace(marker, blobby)

    os.makedirs(KDIR, exist_ok=True)
    with open(OUT, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(tmpl)
    with open(os.path.join(KDIR, "kernel-metadata.json"), "w", encoding="utf-8") as fh:
        import json
        json.dump(META, fh, indent=2)
        fh.write("\n")

    # Verify the round trip: the embedded engine must be byte-identical to main.rs.
    import re
    back = open(OUT, encoding="utf-8").read()
    m = re.search(r"MAIN_RS = r'''(.*?)'''", back, re.S)
    ok_main = bool(m) and m.group(1) == main_rs
    m2 = re.search(r"VOCAB_TXT = r'''(.*?)'''", back, re.S)
    ok_vocab = bool(m2) and m2.group(1) == vocab
    n_lines = len(vocab.splitlines())
    print(f"wrote {OUT} ({os.path.getsize(OUT):,} bytes)")
    print(f"  MAIN_RS  identical to main.rs : {ok_main} ({len(main_rs):,} bytes)")
    print(f"  VOCAB_TXT identical to table  : {ok_vocab} ({n_lines} ids)")
    if not (ok_main and ok_vocab):
        sys.exit("FAIL: embedded blobs are not byte-identical")
    print("BUILD_FIRSTWORD_OK")


if __name__ == "__main__":
    main()
