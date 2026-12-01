#!/usr/bin/env python3
"""unicode_split_parity.py — every Unicode codepoint, C11 vs reference, one probe each.

The tokenizer gates prove 5,040 sampled strings and the 12 real prompts. That is a sample of a space where the risk lives
in the pre-tokenizer's character classes and the normaliser, so this closes it exhaustively: for each codepoint, encode
"a<cp>b" on both backends and compare id-for-id.

    python tools/unicode_split_parity.py                 # full sweep
    python tools/unicode_split_parity.py 0 4096          # a range
    python tools/unicode_split_parity.py --standalone    # probe "<cp>" alone instead of "a<cp>b"

Progress goes to stderr every 50k codepoints; every mismatch is written to build/unicode_mismatches.txt and the first 20
are printed. Exit 0 only if nothing diverges. Surrogates (D800-DFFF) are skipped: neither side can encode them as UTF-8.
"""
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from wubu_tokenizer import C11Tokenizer, HFTokenizer  # noqa: E402

OUT = os.path.join(ROOT, "build", "unicode_mismatches.txt")
SKIP = range(0xD800, 0xE000)


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    standalone = "--standalone" in sys.argv
    lo = int(args[0], 0) if len(args) > 0 else 0
    hi = int(args[1], 0) if len(args) > 1 else 0x110000

    c11 = C11Tokenizer()
    hf = HFTokenizer()
    c11.encode("warm")  # pay the tokenizer.json parse before timing

    mismatches = 0
    checked = 0
    t0 = time.perf_counter()
    with open(OUT, "w", encoding="utf-8") as log:
        for cp in range(lo, hi):
            if cp in SKIP:
                continue
            ch = chr(cp)
            probe = ch if standalone else "a" + ch + "b"
            a = c11.encode(probe)
            b = hf.encode(probe)
            checked += 1
            if a != b:
                mismatches += 1
                rec = f"U+{cp:04X} {ch!r}  c11={a}  hf={b}\n"
                log.write(rec)
                if mismatches <= 20:
                    print(rec.rstrip())
            if checked % 50000 == 0:
                el = time.perf_counter() - t0
                sys.stderr.write(f"  {checked} codepoints, {mismatches} mismatches, {el:.0f}s, "
                                 f"{checked / el:.0f}/s\n")
                sys.stderr.flush()

    el = time.perf_counter() - t0
    c11.close()
    verdict = "MATCH" if mismatches == 0 else "DIVERGENT"
    print(f"UNICODE PARITY: {verdict}  {checked} codepoints, {mismatches} mismatches, {el:.0f}s"
          + ("" if mismatches == 0 else f"  (details: {os.path.relpath(OUT, ROOT)})"))
    return 0 if mismatches == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
