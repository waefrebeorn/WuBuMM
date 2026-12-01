#!/usr/bin/env python3
"""Stress the production tokenizer seam: `wubumm_tok_encode --serve`, driven over pipes exactly as the engine drives it.

Why this exists: every parity corpus to date goes through one-shot mode, so the length-prefixed frame loop that the real
encoder uses was never exercised beyond a handful of short prompts. The loop owns a growable buffer, computes a capacity
from an attacker-controlled decimal, and decides what a failed encode looks like to the client -- three places where a bug
shows up as wrong ids or as heap corruption rather than as a test failure.

Cases:
  parity   : varied frames (ASCII, unicode, CRLF, NUL bytes, empty, 1 MiB) vs the Rust reference, all in ONE process, so
             the loop is reused across frames instead of being fresh per call
  framing  : zero-length frame between two real ones, to prove replies stay aligned 1:1
  hostile  : declared length 2^32-1 with a small payload -- must answer ERR and exit cleanly, never over-write the buffer
  truncated: declared length larger than the payload, then EOF -- must report a short frame, not hang
  garbage  : non-numeric length line -- must report malformed, not spin

Exit 0 only if every case behaves; prints a per-case line so a failure names itself.
"""
import argparse
import json
import os
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_BIN = os.path.join(REPO, "build", "wubumm_tok_encode.exe")
DEFAULT_JSON = "D:/code/Wan2GP/ckpts/Qwen3-VL-32B-Instruct/tokenizer.json"


def frame(data):
    return b"%d\n" % len(data) + data


class Server:
    """One long-lived --serve process, so frame-loop state is shared across cases like it is in production."""

    def __init__(self, binary, tok_json):
        self.p = subprocess.Popen([binary, tok_json, "--serve"],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    def roundtrip(self, data):
        self.p.stdin.write(frame(data))
        self.p.stdin.flush()
        line = self.p.stdout.readline()
        if not line:
            err = self.p.stderr.read() if self.p.stderr else b""
            raise RuntimeError("server died mid-session: %r" % (err[-300:],))
        line = line.decode("utf-8").rstrip("\r\n")
        if line == "EMPTY":
            return []
        if line.startswith("ERR"):
            raise RuntimeError("server refused frame: %s" % line)
        return [int(x) for x in line.split()]

    def close(self):
        try:
            self.p.stdin.close()
        except Exception:
            pass
        try:
            rc = self.p.wait(timeout=30)
        except subprocess.TimeoutExpired:
            self.p.kill()
            rc = -9
        err = self.p.stderr.read().decode("utf-8", "replace") if self.p.stderr else ""
        return rc, err


def one_shot(binary, tok_json, payload, timeout=120):
    """Adversarial cases must be separate processes: the server exits on a hostile length by design."""
    r = subprocess.run([binary, tok_json, "--serve"], input=payload, capture_output=True, timeout=timeout)
    return (r.returncode, r.stdout.decode("utf-8", "replace").strip(),
            r.stderr.decode("utf-8", "replace").strip())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default=DEFAULT_BIN)
    ap.add_argument("--json", default=DEFAULT_JSON)
    ap.add_argument("--label", default="", help="printed in the summary, e.g. 'efence over'")
    args = ap.parse_args()

    from tokenizers import Tokenizer
    ref = Tokenizer.from_file(args.json)
    cases = [
        ("ascii", b"A cowboy rides into the server room."),
        ("unicode", "grüße, 世界 — ñandú".encode("utf-8")),
        ("crlf", b"line one\r\nline two\r\n"),
        ("nul-bytes", b"before\x00after"),
        ("empty", b""),
        ("whitespace", b"   \t  \n\n  "),
        ("long-word", b"a" * 100000),
        ("one-mib", (b"The quick brown fox jumps over the lazy dog. " * 24000)[:1 << 20]),
    ]

    failures = []
    srv = Server(args.bin, args.json)
    try:
        for name, data in cases:
            got = srv.roundtrip(data)
            want = ref.encode(data.decode("utf-8", "surrogateescape"), add_special_tokens=False).ids
            if got == want:
                print("  %-12s %7d bytes -> %6d ids  identical" % (name, len(data), len(got)))
            else:
                first = next((i for i, (a, b) in enumerate(zip(got, want)) if a != b), min(len(got), len(want)))
                failures.append("%s: %d ids vs %d expected, first difference at %d" % (name, len(got), len(want), first))
                print("  %-12s MISMATCH at %d (%d vs %d ids)" % (name, first, len(got), len(want)))
        # Framing: a zero-length frame sandwiched between real ones must not shift the reply stream.
        srv.roundtrip(b"first")
        mid = srv.roundtrip(b"")
        after = srv.roundtrip(b"third")
        if mid == [] and after == ref.encode("third", add_special_tokens=False).ids:
            print("  %-12s ok (replies stayed aligned across an empty frame)" % "framing")
        else:
            failures.append("framing: empty frame desynchronised the reply stream")
            print("  %-12s DESYNC" % "framing")
    finally:
        rc, err = srv.close()
    if rc != 0:
        failures.append("session exit rc=%d (clean EOF should be 0)" % rc)
    if "efence:" in err:
        failures.append("efence reported: %s" % [l for l in err.splitlines() if l.startswith("efence:")])
    print("  %-12s rc=%d%s" % ("session", rc, "" if rc == 0 else "  <-- expected 0"))

    # hostile: a length line that would wrap want+2 into a tiny capacity
    rc, out, err = one_shot(args.bin, args.json, b"4294967295\n" + b"Z" * 200000)
    ok = rc != 0 and "ERR frame-too-large" in out
    print("  %-12s rc=%d reply=%r  %s" % ("hostile-len", rc, out[:40], "clean refusal" if ok else "UNEXPECTED"))
    if not ok:
        failures.append("hostile-len: rc=%d out=%r err=%r" % (rc, out[:80], err[:120]))

    # truncated: claims 100 bytes, supplies 3, then closes
    rc, out, err = one_shot(args.bin, args.json, b"100\nabc")
    ok = rc != 0 and "short frame" in err
    print("  %-12s rc=%d %s" % ("truncated", rc, "reported short frame" if ok else "UNEXPECTED"))
    if not ok:
        failures.append("truncated: rc=%d err=%r" % (rc, err[:120]))

    # garbage length line
    rc, out, err = one_shot(args.bin, args.json, b"not-a-number\nabc")
    ok = rc != 0 and "malformed" in err
    print("  %-12s rc=%d %s" % ("garbage", rc, "reported malformed" if ok else "UNEXPECTED"))
    if not ok:
        failures.append("garbage: rc=%d err=%r" % (rc, err[:120]))

    label = (" [%s]" % args.label) if args.label else ""
    if failures:
        print("SERVE STRESS: FAIL%s" % label)
        for f in failures:
            print("  - %s" % f)
        return 1
    print("SERVE STRESS: PASS%s" % label)
    return 0


if __name__ == "__main__":
    sys.exit(main())
