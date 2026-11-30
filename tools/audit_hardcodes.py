"""audit_hardcodes.py — find hardcoded model geometry and dtype assumptions, and say which ones bite.

The FL2VA failure made the pattern obvious: AdaLN was read as F16 because a comment said the
checkpoint stores F16; MAX_SEQ was 256 in one tool; HIDDEN/IH/HEADS were macros in five files. A
constant that is *correct for today's checkpoint* is still a latent bug, and the only difference
between the two is which checkpoint you hand the tool.

This scanner does not decide anything on its own. It reports:
  - compile-time geometry macros and where they are used
  - literal buffer sizes that look like sequence lengths
  - dtype-specific readers called on tensors with no dtype check

usage: python tools/audit_hardcodes.py [--json out.json]
"""
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIRS = ["src", "."]
EXCLUDE = ("legacy", "reference", "build", ".git", "third_party", "node_modules")

GEOM_MACROS = {
    "H": "hidden size", "HIDDEN": "hidden size", "TE": "timestep-embed dim",
    "IH": "inner hidden (qkv width)", "HEADS": "attention heads", "HDIM": "head dim",
    "HD": "head dim", "FD": "ffn inner", "FFN": "ffn inner", "FF_HID": "ffn inner",
    "FF_OUT": "ffn out", "TEXT_DIM": "text encoder width", "MAX_SEQ": "max sequence length",
    "MAX_SEQ_LEN": "max sequence length", "LATENT_C": "latent channels",
    "ADALN_SZ": "adaLN output size", "VOCAB": "vocab size",
}

# readers that assume one dtype; a call on a tensor of another dtype silently reinterprets bytes
DTYPE_READERS = ("wubumm_st_get_f16_as_f32", "wubumm_st_get_f32_direct",
                 "wubumm_st_get_bf16_as_f32", "wubumm_st_get_i8_as_f32")

LITERAL_SEQ = re.compile(r"\[\s*(2\d\d|3\d\d|4\d\d|5\d\d|6\d\d|7\d\d|8\d\d)\s*\]")


def c_files():
    for d in SRC_DIRS:
        base = os.path.join(ROOT, d)
        for dirpath, dirnames, filenames in os.walk(base):
            dirnames[:] = [x for x in dirnames if x not in EXCLUDE and not x.startswith(".")]
            if os.path.relpath(dirpath, ROOT).count(os.sep) > 2:
                dirnames[:] = []
            for f in filenames:
                if f.endswith((".c", ".h")):
                    yield os.path.join(dirpath, f)


def main() -> int:
    macros, uses, dtypes, literals = [], [], [], []
    for path in c_files():
        rel = os.path.relpath(path, ROOT)
        try:
            text = open(path, encoding="utf-8", errors="replace").read()
        except OSError:
            continue
        for i, line in enumerate(text.splitlines(), 1):
            st = line.strip()
            m = re.match(r"^#define\s+([A-Z_0-9]+)\s+(.+)$", st)
            if m and m.group(1) in GEOM_MACROS:
                macros.append({"file": rel, "line": i, "macro": m.group(1),
                               "value": m.group(2)[:40], "means": GEOM_MACROS[m.group(1)]})
            for r in DTYPE_READERS:
                if r + "(" in st and "st, " in st:
                    dtypes.append({"file": rel, "line": i, "reader": r, "code": st[:110]})
            if LITERAL_SEQ.search(st) and ("float" in st or "uint16" in st or "malloc" in st):
                literals.append({"file": rel, "line": i, "code": st[:110]})

    out = {"geometry_macros": macros, "dtype_readers": dtypes, "suspicious_literals": literals}
    if "--json" in sys.argv:
        p = sys.argv[sys.argv.index("--json") + 1]
        json.dump(out, open(p, "w"), indent=1)
        print(f"wrote {p}")

    print(f"compile-time geometry macros: {len(macros)}")
    by_file = {}
    for m in macros:
        by_file.setdefault(m["file"], []).append(m)
    for f, ms in sorted(by_file.items(), key=lambda kv: -len(kv[1])):
        vals = ", ".join(f'{m["macro"]}={m["value"]}' for m in ms)
        print(f"  {f}: {vals}")
    print(f"\ndtype-specific readers (each needs a dtype guard): {len(dtypes)}")
    for d in dtypes[:12]:
        print(f"  {d['file']}:{d['line']}  {d['reader']}")
    print(f"\nsuspicious fixed-size buffers: {len(literals)}")
    for l in literals[:12]:
        print(f"  {l['file']}:{l['line']}  {l['code']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
