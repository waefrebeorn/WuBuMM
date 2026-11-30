#!/usr/bin/env python3
"""audit_capacity_limits.py -- find hardcoded CAPACITY limits that decide what the engine can accept.

Acceptance criteria this guards (owner's words):
    all models must load
    all media must make
    all prompts must load
    all resolutions must load or scale load

A capacity hardcode is anything that silently decides one of those four: a fixed array sized for a
prompt, a resolution clamp, a buffer big enough "for now", a magic byte budget, an early `if (x > N)
return -1`. Unlike audit_hardcodes.py (which finds geometry and dtype literals), this looks for the
places where a bigger input makes the program wrong or dead instead of slow.

Usage:  python tools/audit_capacity_limits.py [--root .] [--tsv out.tsv]

Writes a grouped report to stdout and, with --tsv, one row per hit for diffing between runs.
"""
import argparse
import os
import re
import sys

C_EXTS = {".c", ".h"}

# (group, regex, why it matters). Each regex is applied per line; matched text is reported verbatim.
RULES = [
    # --- prompts -------------------------------------------------------------------------------
    ("prompt: fixed array", re.compile(r"\b(?:float|int|double|uint\w*_t|int\w*_t|char)\s+\w+\s*\[\s*(?:128|256|512|1024|2048|4096|8192)\s*\]"),
     "fixed-size buffer with no length check; a longer prompt overruns it"),
    ("prompt: MAX_* macro", re.compile(r"\bMAX_(?:TEXT|SEQ|TOKEN|PROMPT|LEN|CTX)\w*\b"),
     "a compiled-in prompt/context ceiling"),
    ("prompt: len guard", re.compile(r"\bif\s*\(\s*\w*(?:len|n_tok|tokens)\w*\s*>\s*\d+"),
     "silently rejects or truncates input past N"),
    ("prompt: truncation", re.compile(r"\bif\s*\(\s*\w*(?:len|n_tok|tokens)\w*\s*>\s*\w+\s*\)\s*\w*(?:len|n_tok|tokens)\w*\s*=\s*\w+"),
     "clamps the prompt instead of sizing for it"),

    # --- resolutions / media --------------------------------------------------------------------
    ("media: resolution literal", re.compile(r"\b(?:1920|1080|1280|720|854|480|224|448|896|1080)\b\s*[,;)]"),
     "baked-in frame dimension; a different resolution will not fit"),
    ("media: W/H macro", re.compile(r"\b(?:MAX|FIXED|DEFAULT)_(?:W|H|WIDTH|HEIGHT|RES|FRAMES?)\w*\b"),
     "compiled-in media geometry"),
    ("media: frame ceiling", re.compile(r"\bif\s*\(\s*\w*(?:frames?|T|nframes)\w*\s*>\s*\d+"),
     "caps clip length at a constant"),
    ("media: pixel cap", re.compile(r"\b(?:w|width|h|height)\s*\*\s*(?:h|height|w|width)\s*[<>]=?\s*\d+"),
     "pixel-count clamp instead of a scaled path"),

    # --- models ---------------------------------------------------------------------------------
    ("model: tensor dim literal", re.compile(r"\b(?:5376|7168|14336|5120|96768|21504|28672)\b"),
     "a specific checkpoint's dimension written into generic code"),
    ("model: layer count", re.compile(r"\b(?:n_layers|n_blocks|num_layers)\s*=\s*\d+\b"),
     "hardcoded depth instead of reading the header"),
    ("model: dtype width", re.compile(r"\b(?:==\s*2\s*\?|\*\s*2\s*:|/\s*2\s*;).*dtype|dtype.*\b(?:2|4)\b\s*/\s*"),
     "assumes element width instead of asking the tensor"),

    # --- generic capacity -----------------------------------------------------------------------
    ("capacity: magic byte budget", re.compile(r"#define\s+\w*(?:CAP|MAX|BUF|LIMIT)\w*\s+\(\s*\d+\s*(?:u|U|ul|UL|ull|ULL)?\s*<<\s*\d+\s*\)"),
     "byte budget measured once, not derived from a device limit"),
    ("capacity: magic size literal", re.compile(r"\bsizeof\s*\(\s*\w+\s*\)\s*\*\s*\d{3,}\b"),
     "array sized for a guessed element count"),
]

# Lines that are documentation or already-correct patterns get skipped.
SKIP_LINE = re.compile(r"^\s*(?://|\*|/\*)")


def scan(root: str):
    hits = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in
                       {".git", "build", "third_party", "external", "node_modules", "__pycache__",
                        ".hermes",
                        # vendored / foreign sources: not ours to fix, and they drown the signal
                        "reference", "sd-cpp", "mlx-serve", "llama.cpp", "whisper.cpp"}
                       and not d.startswith(".venv")]
        for fn in filenames:
            if os.path.splitext(fn)[1].lower() not in C_EXTS:
                continue
            path = os.path.join(dirpath, fn)
            try:
                with open(path, encoding="utf-8", errors="replace") as f:
                    for lineno, line in enumerate(f, 1):
                        if SKIP_LINE.match(line):
                            continue
                        for group, rx, why in RULES:
                            m = rx.search(line)
                            if m:
                                hits.append((group, why, path, lineno,
                                             line.strip()[:150], m.group(0)))
            except OSError:
                continue
    return hits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--tsv", default=None)
    args = ap.parse_args()

    hits = scan(args.root)
    by_group = {}
    for h in hits:
        by_group.setdefault(h[0], []).append(h)

    order = [g for g, _, _ in RULES]
    total = 0
    for group in order:
        rows = by_group.get(group)
        if not rows:
            continue
        print(f"\n{group}  ({len(rows)})")
        for _, why, path, lineno, text, _m in sorted(rows)[:40]:
            print(f"  {os.path.relpath(path, args.root)}:{lineno}  {text}")
        if len(rows) > 40:
            print(f"  ... {len(rows) - 40} more")
        total += len(rows)

    print(f"\nTOTAL capacity hardcodes: {total}")

    if args.tsv:
        import csv
        with open(args.tsv, "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f, delimiter="\t", lineterminator="\n")
            w.writerow(["group", "file", "line", "match", "line_text"])
            for group, why, path, lineno, text, m in sorted(hits):
                w.writerow([group, os.path.relpath(path, args.root), lineno, m, text])
        print(f"wrote {args.tsv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
