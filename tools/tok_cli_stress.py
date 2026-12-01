#!/usr/bin/env python3
"""Stress the one-shot CLI surface of wubumm_tok_encode: file/stdin input, --count, --strip-nl, --repeat, and every way a
caller can get a wrong answer out of it without noticing.

The --serve loop got its own harness (tok_serve_stress.py). This covers the path every ad-hoc tool and shell one-liner
uses, where the failure mode is worse: a flag that is silently ignored, or a nonzero exit masked by a pipe, still looks
like a clean run to whoever reads stdout.

Checked here:
  parity    : contents vs the Rust reference through BOTH input routes (file argument and '-' on stdin), including a
              1 MiB payload and raw NUL bytes
  count     : --count must equal the length of the id list, not a re-derived approximation
  strip-nl  : --strip-nl removes exactly ONE line terminator. A CRLF pair counts as one terminator (stripping only the LF
              would leave a CR the model tokenises as content); a lone CR is not a terminator and survives; "a\n\n" keeps
              its blank line, because eating all trailing newlines would silently drop intentional whitespace
  repeat    : N runs must yield the same ids as one run, and a nonsensical N must be REJECTED rather than skipped
  refusals  : unknown option, missing prompt, missing tokenizer all exit nonzero with a message
"""
import argparse
import os
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_BIN = os.path.join(REPO, "build", "wubumm_tok_encode.exe")
DEFAULT_JSON = "D:/code/Wan2GP/ckpts/Qwen3-VL-32B-Instruct/tokenizer.json"


def run(binary, tok_json, payload=None, args=(), timeout=180):
    r = subprocess.run([binary, tok_json] + list(args), input=payload, capture_output=True, timeout=timeout)
    return r.returncode, r.stdout.decode("utf-8", "replace"), r.stderr.decode("utf-8", "replace")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default=DEFAULT_BIN)
    ap.add_argument("--json", default=DEFAULT_JSON)
    ap.add_argument("--label", default="")
    ap.add_argument("--tmp", default=os.path.join(REPO, "build", "_cli_stress"))
    args = ap.parse_args()
    os.makedirs(args.tmp, exist_ok=True)

    from tokenizers import Tokenizer
    ref = Tokenizer.from_file(args.json)

    def want_ids(data):
        return ref.encode(data.decode("utf-8", "surrogateescape"), add_special_tokens=False).ids

    failures = []
    one_mib = (b"The quick brown fox jumps over the lazy dog. " * 24000)[: 1 << 20]
    cases = [
        ("ascii", b"A cowboy rides into the server room."),
        ("unicode", "grüße, 世界 — ñandú".encode("utf-8")),
        ("crlf", b"line one\r\nline two\r\n"),
        ("nul-bytes", b"before\x00after"),
        ("empty", b""),
        ("one-mib", one_mib),
    ]

    for name, data in cases:
        path = os.path.join(args.tmp, name + ".bin")
        with open(path, "wb") as f:
            f.write(data)
        want = want_ids(data)
        rc_f, out_f, err_f = run(args.bin, args.json, args=[path])
        rc_s, out_s, err_s = run(args.bin, args.json, payload=data, args=["-"])
        got_f = [int(x) for x in out_f.split()]
        got_s = [int(x) for x in out_s.split()]
        ok = rc_f == 0 and rc_s == 0 and got_f == want and got_s == want
        if ok:
            print("  %-10s %7d bytes -> %6d ids  file+stdin identical to reference" % (name, len(data), len(want)))
        else:
            detail = "rc file/stdin %d/%d, ids %d/%d vs %d expected" % (rc_f, rc_s, len(got_f), len(got_s), len(want))
            failures.append("%s: %s  %s%s" % (name, detail, err_f[:80], err_s[:80]))
            print("  %-10s FAIL  %s" % (name, detail))

    # --count must agree with the actual id list, for a payload that produces many thousands of ids.
    path = os.path.join(args.tmp, "one-mib.bin")
    rc_c, out_c, err_c = run(args.bin, args.json, args=[path, "--count"])
    listed = len(want_ids(one_mib))
    ok = rc_c == 0 and out_c.strip().isdigit() and int(out_c.strip()) == listed
    print("  %-10s %s (%s vs %d listed ids)" % ("count", "OK" if ok else "FAIL",
                                                out_c.strip() if out_c.strip() else "rc=%d" % rc_c, listed))
    if not ok:
        failures.append("count: rc=%d out=%r err=%r" % (rc_c, out_c[:60], err_c[:80]))

    # --strip-nl removes ONE line terminator: a CRLF pair counts as one, a lone CR is not a terminator, and "a\n\n" keeps
    # its blank line because stripping every trailing newline would silently eat intentional whitespace.
    strip_cases = [
        ("strip-lf", b"abc\n", b"abc"),
        ("strip-crlf", b"abc\r\n", b"abc"),
        ("strip-none", b"abc", b"abc"),
        ("strip-lone-cr", b"abc\r", b"abc\r"),
        ("strip-one-only", b"abc\n\n", b"abc\n"),
        ("strip-mid", b"a\r\nb\r\n", b"a\r\nb"),
    ]
    for name, payload, stripped in strip_cases:
        p = os.path.join(args.tmp, name + ".bin")
        with open(p, "wb") as f:
            f.write(payload)
        rc, out, err = run(args.bin, args.json, args=[p, "--strip-nl"])
        got = [int(x) for x in out.split()]
        ok = rc == 0 and got == want_ids(stripped)
        print("  %-10s %s (%d ids)" % (name, "OK" if ok else "FAIL", len(got)))
        if not ok:
            failures.append("%s: rc=%d ids=%s expected=%s" % (name, rc, got, want_ids(stripped)))

    # Control: on CRLF input the flag must actually change the answer. If stripping were a no-op this test would pass only
    # by accident, so compare straight against the unstripped encoding.
    p = os.path.join(args.tmp, "strip-crlf.bin")
    rc_plain, out_plain, _ = run(args.bin, args.json, args=[p])
    rc_strip, out_strip, _ = run(args.bin, args.json, args=[p, "--strip-nl"])
    plain, stripped_ids = out_plain.split(), out_strip.split()
    ok = rc_plain == 0 and rc_strip == 0 and plain != stripped_ids and stripped_ids == [str(i) for i in want_ids(b"abc")]
    print("  %-10s %s (bare encode %d ids vs stripped %d ids)"
          % ("strip-effect", "OK" if ok else "FAIL", len(plain), len(stripped_ids)))
    if not ok:
        failures.append("strip-effect: plain=%s stripped=%s" % (plain, stripped_ids))

    # --repeat: same ids as a single run; nonsense values rejected instead of silently doing nothing.
    p = os.path.join(args.tmp, "ascii.bin")
    rc1, out1, _ = run(args.bin, args.json, args=[p])
    rc3, out3, _ = run(args.bin, args.json, args=[p, "--repeat", "3"])
    ok = rc1 == 0 and rc3 == 0 and out1.split() == out3.split()
    print("  %-10s %s (repeat 3 reproduces the single-run ids)" % ("repeat", "OK" if ok else "FAIL"))
    if not ok:
        failures.append("repeat: %r vs %r" % (out1[:60], out3[:60]))

    for bad in ["0", "-1", "abc", "1.5", "2000000"]:
        rc, out, err = run(args.bin, args.json, args=[p, "--repeat", bad])
        ok = rc != 0 and "repeat" in err and not out.strip()
        print("  %-10s %-8s %s" % ("repeat-bad", bad, "rejected" if ok else "ACCEPTED (silent no-op risk)"))
        if not ok:
            failures.append("repeat %s: rc=%d out=%r err=%r" % (bad, rc, out[:40], err[:80]))

    rc, out, err = run(args.bin, args.json, args=[p, "--repeat"])
    ok = rc != 0 and "repeat" in err
    print("  %-10s %s" % ("repeat-noval", "rejected" if ok else "ACCEPTED"))
    if not ok:
        failures.append("repeat with no value: rc=%d err=%r" % (rc, err[:80]))

    # Refusals: a typo must be fatal, and a missing input must not look like a successful empty encode.
    for name, argv, needle in [
        ("unknown-opt", [p, "--stip-nl"], "unknown option"),
        ("missing-prompt", [os.path.join(args.tmp, "does-not-exist")], "cannot read"),
    ]:
        rc, out, err = run(args.bin, args.json, args=argv)
        ok = rc != 0 and needle in err
        print("  %-10s %s" % (name, "rejected" if ok else "ACCEPTED"))
        if not ok:
            failures.append("%s: rc=%d err=%r" % (name, rc, err[:80]))

    rc, out, err = run(args.bin, os.path.join(args.tmp, "no-such-tokenizer.json"), payload=b"x", args=["-"])
    ok = rc != 0
    print("  %-10s %s" % ("missing-json", "rejected" if ok else "ACCEPTED"))
    if not ok:
        failures.append("missing tokenizer: rc=%d out=%r" % (rc, out[:40]))

    label = (" [%s]" % args.label) if args.label else ""
    if failures:
        print("CLI STRESS: FAIL%s" % label)
        for f in failures:
            print("  - %s" % f)
        return 1
    print("CLI STRESS: PASS%s" % label)
    return 0


if __name__ == "__main__":
    sys.exit(main())
