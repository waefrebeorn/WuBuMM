#!/usr/bin/env python3
"""Drives `--serve-decode` as a client would: one long-lived process, length-prefixed frames both ways.

Why a separate harness from the batch parity test: batch decode takes a file of ids and exits, so it cannot show that the
decoder survives a sequence of frames, that it answers one reply per attempt, or that a bad frame does not kill a server
with a generation in flight. Those are properties of the protocol, not of the arithmetic.

Streaming is checked against the property that matters rather than against chunk boundaries (which are an implementation
detail two correct decoders may disagree on): the concatenation of streamed chunks must equal the batch decode, and a
character split across frames must not turn into replacement characters.
"""
import argparse
import os
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_BIN = os.path.join(REPO, "build", "wubumm_tok_encode.exe")
DEFAULT_JSON = "D:/code/Wan2GP/ckpts/Qwen3-VL-32B-Instruct/tokenizer.json"


class Client:
    def __init__(self, binary, json_path, mode="--serve-decode", stream=False):
        argv = [binary, json_path, mode]
        if stream:
            argv.append("--stream")
        self.p = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    def ask(self, payload: bytes):
        """Sends one frame; returns ('ok', bytes) or ('err', text)."""
        self.p.stdin.write(b"%d\n" % len(payload) + payload)
        self.p.stdin.flush()
        line = self.p.stdout.readline()
        if not line:
            return ("err", "EOF (process died)")
        line = line.strip()
        if line.startswith(b"ERR"):
            return ("err", line.decode("utf-8", "replace"))
        n = int(line)
        data = self.p.stdout.read(n) if n else b""
        return ("ok", data)

    def ask_line(self, payload: bytes):
        """For encode frames: the reply is one line of ids (or EMPTY / ERR), not length-prefixed."""
        self.p.stdin.write(str(len(payload)).encode() + bytes([10]) + payload)
        self.p.stdin.flush()
        line = self.p.stdout.readline()
        if not line:
            return ("err", "EOF (process died)")
        line = line.strip()
        if line.startswith(b"ERR"):
            return ("err", line.decode("utf-8", "replace"))
        return ("ok", line)
    def ask_ids(self, ids):
        return self.ask(" ".join(str(i) for i in ids).encode())

    def close(self):
        try:
            self.p.stdin.close()
            self.p.wait(timeout=60)
        except Exception:
            self.p.kill()
        return self.p.returncode


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default=DEFAULT_BIN)
    ap.add_argument("--json", default=DEFAULT_JSON)
    ap.add_argument("--label", default="")
    args = ap.parse_args()
    failures = []

    from tokenizers import Tokenizer
    ref = Tokenizer.from_file(args.json)

    def bytes_to_unicode():
        bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
        cs = bs[:]
        n = 0
        for b in range(256):
            if b not in bs:
                bs.append(b)
                cs.append(256 + n)
                n += 1
        return dict(zip(bs, [chr(c) for c in cs]))

    vocab = ref.get_vocab()
    b2u = bytes_to_unicode()

    # --- batch frames -------------------------------------------------------------------------------------------
    c = Client(args.bin, args.json)
    texts = ["hello world", "line one\nline two", "nul\x00inside", "grüße, 世界", "crlf\r\ntrailing\r\n"]
    for t in texts:
        ids = ref.encode(t, add_special_tokens=False).ids
        st, got = c.ask_ids(ids)
        want = ref.decode(ids, skip_special_tokens=False).encode("utf-8")
        ok = st == "ok" and got == want
        print("  %-16s %6d ids -> %s" % ("frame:" + t.split()[0][:8], len(ids), "identical" if ok else "MISMATCH %r" % (got[:40],)))
        if not ok:
            failures.append("frame %r: %r != %r" % (t, got, want))

    # repeated frames: the id table is built once, so a later frame must not depend on an earlier one
    ids_a = ref.encode("first", add_special_tokens=False).ids
    for idx in range(4):
        st, got = c.ask_ids(ids_a)
        if st != "ok" or got != b"first":
            failures.append("repeat frame %d: %r" % (idx, got))
    print("  %-16s 4 frames -> %s" % ("repeat-frames", "stable" if not any("repeat" in f for f in failures) else "FAILED"))

    st, got = c.ask_ids([])
    ok = st == "ok" and got == b""
    print("  %-16s %s" % ("empty-ids", "zero-length reply" if ok else "MISMATCH %r" % (got,)))
    if not ok:
        failures.append("empty id list: %r" % (got,))

    # --- a bad frame must answer ERR and keep serving -----------------------------------------------------------
    st, err = c.ask_ids([10_000_000])
    ok = st == "err" and "vocab" in err
    print("  %-16s %s" % ("bad-id", "ERR, process alive" if ok else "wrong reply %r" % (err,)))
    if not ok:
        failures.append("bad id: %r" % (err,))
    st, err = c.ask(b"12 banana")
    ok = st == "err"
    print("  %-16s %s" % ("non-numeric", "ERR, process alive" if ok else "wrong reply %r" % (err,)))
    if not ok:
        failures.append("non-numeric frame: %r" % (err,))
    st, got = c.ask_ids(ref.encode("still here", add_special_tokens=False).ids)
    ok = st == "ok" and got == b"still here"
    print("  %-16s %s" % ("after-errors", "still decodes" if ok else "DEAD %r" % (got,)))
    if not ok:
        failures.append("server did not survive bad frames: %r" % (got,))
    rc = c.close()
    if rc != 0:
        failures.append("batch server exit code %r" % rc)

    # --- streaming ----------------------------------------------------------------------------------------------
    s = Client(args.bin, args.json, stream=True)
    # a character split across two frames: the first frame alone is not valid UTF-8
    c3, a9 = vocab[b2u[0xC3]], vocab[b2u[0xA9]]
    st1, out1 = s.ask_ids([c3])
    st2, out2 = s.ask_ids([a9])
    held = (st1 == "ok" and out1 == b"")
    whole = out2.decode("utf-8", "replace")
    ok = held and st2 == "ok" and whole == "é"
    print("  %-16s first frame %r, second %r -> %s" % ("split-e-acute", out1, out2,
                                                      "held then whole 'é'" if ok else "BROKEN"))
    if not ok:
        failures.append("split character: %r then %r" % (out1, out2))

    # A new generation must not inherit the previous one's half-character. 'R' is that signal: hold half of 'é', reset,
    # then feed 'A' -- a leftover 0xC3 would turn that into '�A', so b"A" proves the held id was dropped while the stream
    # stays usable. (Feeding the *other* half 0xA9 after a reset correctly yields '�A' later, which is HF's lossy rule, not
    # a bug -- so the assertion uses a clean character instead of an ambiguous one.)
    st_a, out_a = s.ask_ids([c3])
    st_r, out_r = s.ask_ids(["R"])
    st_c, out_c = s.ask_ids([vocab[b2u[0x41]]])          # 'A'
    cleared = (st_a == "ok" and out_a == b"" and st_r == "ok" and out_r == b"" and st_c == "ok" and out_c == b"A")
    print("  %-16s held %r, reset %r, then %r -> %s"
          % ("reset-clears-held", out_a, out_r, out_c, "cleared" if cleared else "BROKEN"))
    if not cleared:
        failures.append("reset did not clear held ids: %r %r %r" % (out_a, out_r, out_c))

    # a genuine U+FFFD in the text must not be mistaken for an incomplete sequence
    fffd_text = "a\ufffdb"
    ids = ref.encode(fffd_text, add_special_tokens=False).ids
    got = b""
    for one in ids:
        st, chunk = s.ask_ids([one])
        if st != "ok":
            failures.append("fffd stream error %r" % (chunk,))
            break
        got += chunk
    ok = got.decode("utf-8", "replace") == fffd_text
    print("  %-16s %s" % ("real-u+fffd", "streams intact" if ok else "MISMATCH %r" % (got.decode("utf-8", "replace"),)))
    if not ok:
        failures.append("genuine U+FFFD mangled: %r" % (got,))
    rc = s.close()
    if rc != 0:
        failures.append("stream server exit code %r" % rc)

    # per-id streaming of whole texts must concatenate to the batch decode
    for t in ["A cowboy rides in.", "grüße, 世界", "emoji \U0001F4A9 done", "mixed\nnul\x00é"]:
        ids = ref.encode(t, add_special_tokens=False).ids
        st = Client(args.bin, args.json, stream=True)
        got = b""
        for one in ids:
            r, chunk = st.ask_ids([one])
            if r != "ok":
                failures.append("stream frame error %r" % (chunk,))
                break
            got += chunk
        st.close()
        want = ref.decode(ids, skip_special_tokens=False).encode("utf-8")
        ok = got == want
        print("  %-16s %6d frames -> %s" % ("stream:" + t.split()[0][:8], len(ids),
                                            "matches batch decode" if ok else "MISMATCH"))
        if not ok:
            failures.append("stream concat %r: %r != %r" % (t, got, want))

    # --- combined server: both directions, one process -----------------------------------------------------------
    b = Client(args.bin, args.json, mode="--serve-both", stream=True)
    st, ids_reply = b.ask_line(b"E" + b"caballero")
    enc_ids = [int(x) for x in ids_reply.split()] if st == "ok" and ids_reply != b"EMPTY" else []
    st2, text = b.ask(b"d" + " ".join(str(i) for i in enc_ids).encode())  # lowercase d = whole-list decode
    st3, text2 = b.ask(b"D" + " ".join(str(i) for i in enc_ids).encode())  # uppercase D = streamed
    ok = st == "ok" and st2 == "ok" and text == b"caballero" and st3 == "ok" and text2 == b"caballero"
    print("  %-16s %s" % ("both-E-then-D", "encode then decode agree" if ok else "BROKEN %r %r" % (ids_reply, text)))
    if not ok:
        failures.append("serve-both E then D: %r %r" % (ids_reply, text))

    # a half character, then an unrelated encode, then the other half: the held bytes belong to the loop, not the frame
    st, out1 = b.ask(b"D" + str(c3).encode())
    st_e, ids_mid = b.ask_line(b"E" + b"hi")
    st, out2 = b.ask(b"D" + str(a9).encode())
    ok = st == "ok" and out1 == b"" and out2 == "\u00e9".encode("utf-8") and ids_mid.split() != []
    print("  %-16s first %r, encode between, then %r -> %s" % ("both-held-across-E", out1, out2,
                                                               "survived" if ok else "LOST"))
    if not ok:
        failures.append("serve-both dropped held bytes across an encode frame: %r %r" % (out1, out2))

    st, err = b.ask(b"X123")
    ok = st == "err" and "tag" in err
    print("  %-16s %s" % ("both-bad-tag", "ERR unknown-tag" if ok else "wrong reply %r" % (err,)))
    if not ok:
        failures.append("serve-both unknown tag: %r" % (err,))
    st, err = b.ask(b"")
    ok = st == "err" and "empty" in err
    print("  %-16s %s" % ("both-empty", "ERR empty-frame" if ok else "wrong reply %r" % (err,)))
    if not ok:
        failures.append("serve-both empty frame: %r" % (err,))
    st, got = b.ask_line(b"E" + b"still alive")
    ok = st == "ok" and got != b""
    print("  %-16s %s" % ("both-after-errors", "still encodes" if ok else "DEAD"))
    if not ok:
        failures.append("serve-both died after bad frames")
    rc = b.close()
    if rc != 0:
        failures.append("both server exit code %r" % rc)

    label = (" [%s]" % args.label) if args.label else ""
    if failures:
        print("SERVE DECODE: FAIL%s" % label)
        for f in failures:
            print("  - %s" % f)
        return 1
    print("SERVE DECODE: PASS%s" % label)
    return 0


if __name__ == "__main__":
    sys.exit(main())
