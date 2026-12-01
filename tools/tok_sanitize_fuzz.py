#!/usr/bin/env python3
"""The UTF-8 sanitiser has no natural oracle in C: "reasonable output" is not the spec, byte-identical output with
bytes.decode("utf-8", errors="replace") is. This compares them on crafted malformations plus seeded random byte strings.

Crafted cases are the ones a hand-written validator gets wrong: overlong encodings, surrogates, code points above U+10FFFF,
5/6-byte forms, truncated sequences at end of input, and stray continuation bytes. Random cases catch the rest.

The first run of this idea found six disagreements (0xF5..0xF7 accepted, and text-mode stdio corrupting the comparison), so
it is kept in the gate rather than run once during development.
"""
import argparse
import os
import random
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_BIN = os.path.join(REPO, "build", "detok_sanitize_probe.exe")

CRAFTED = [
    b"", b"abc", b"\xff", b"\xe0\x80", b"\xe0\xa0", b"\xed\xa0\x80", b"\xf0\x9f", b"\xf0\x9f\x92\xa9",
    b"\xc0\xaf", b"\xc1\xbf", b"\xf5\x80\x80\x80", b"\xf7\xbf\xbf\xbf", b"\xe2\x82", b"a\xffb",
    b"\xf8\x88\x80\x80\x80", b"\xfc\x84\x80\x80\x80\x80", b"\x80\x80", b"\xc2", b"hello \xc3\x28 world",
    b"\xe0\xa0\x80", b"\xf4\x90\x80\x80", b"\xf4\x8f\xbf\xbf", b"\x1a", b"a\x1ab", b"\x00\x1a\xff",
    b"line1\nline2", b"crlf\r\n", b"\xed\xbf\xbf", b"\xef\xbf\xbd",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default=DEFAULT_BIN)
    ap.add_argument("--cases", type=int, default=250)
    ap.add_argument("--label", default="")
    args = ap.parse_args()
    if not os.path.exists(args.bin):
        print("sanitizer probe not built: %s" % args.bin)
        return 2

    def c11(b):
        return subprocess.run([args.bin], input=b, capture_output=True, timeout=120).stdout

    def cpython(b):
        return b.decode("utf-8", "replace").encode("utf-8")

    random.seed(20261201)
    cases = list(CRAFTED)
    cases += [bytes(random.randrange(256) for _ in range(random.randrange(0, 16))) for _ in range(args.cases)]
    cases += [bytes(random.randrange(0x80, 0x100) for _ in range(random.randrange(1, 10))) for _ in range(args.cases // 2)]

    bad = []
    for b in cases:
        got, want = c11(b), cpython(b)
        if got != want and len(bad) < 5:
            bad.append((b, got, want))
    label = (" [%s]" % args.label) if args.label else ""
    if bad:
        print("SANITIZER: FAIL%s (%d/%d disagree)" % (label, len(bad), len(cases)))
        for b, got, want in bad:
            print("  in=%r c11=%r cpython=%r" % (b, got, want))
        return 1
    print("SANITIZER: PASS%s (%d byte strings, identical to CPython errors=replace)" % (label, len(cases)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
