"""Per-step streaming-decode parity: C11 `--serve-decode --stream` vs HF DecodeStream.

The engine generates one token at a time and wants text as it goes, so the question is not "does the full
string come out right" (batch parity already answers that) but "does each step emit exactly what the
reference emits at that step". A tokenizer that holds back one byte too long, or emits a replacement
character early and never takes it back, still produces the correct final string while showing the user
a mangled character mid-generation -- invisible to every batch test.

HF's DecodeStream is the oracle: its step() returns None where it must hold bytes back (a multi-byte
character split across tokens), and a str chunk otherwise. Our --stream mode replies with an empty frame
where HF returns None, so the comparison is per-step bytes, with None mapped to b"".

Run:
  python tools/tok_stream_parity.py                       # exit 0 = parity
  python tools/tok_stream_parity.py --verbose
"""

import argparse
import subprocess
import sys

TEXTS = [
    "first caballero \u00e9",
    "h\u00e9llo w\u00f6rld \U0001f40d",                    # accents + 4-byte emoji
    "family \U0001f468\u200d\U0001f469\u200d\U0001f467\u200d\U0001f466",  # ZWJ sequence, many 4-byte points
    "na\u00efve caf\u00e9",
    "\u65e5\u672c\u8a9e\u306e\u30c6\u30ad\u30b9\u30c8",       # CJK
    "\u0645\u0631\u062d\u0628\u0627 \u0628\u0627\u0644\u0639\u0627\u0644\u0645",  # Arabic (RTL)
    "\u0928\u092e\u0938\u094d\u0924\u0947 \u0926\u0941\u0928\u093f\u092f\u093e",  # Devanagari
    "e\u0301 combining acute",
    "\u2139\ufe0f variation selector",
    "tabs\tand\nnewlines\r\nend",
    "   leading and trailing spaces   ",
    "\u2211\u222b math \u00bd \u20ac \u00a3 \u00a5",
    "lli\u00adgature \ufb00 \ufb01",
    "a" * 200,
    "Mixed \u4e2d\u6587 and english, \U0001f680\U0001f30d, done.",
]


class Client:
    def __init__(self, binary, json_path, skip_special=False):
        argv = [binary, json_path, "--serve-decode", "--stream"]
        if skip_special:
            argv.append("--skip-special")
        self.p = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0)

    def one(self, token_id):
        payload = str(token_id).encode()
        self.p.stdin.write(str(len(payload)).encode() + bytes([10]) + payload)
        self.p.stdin.flush()
        header = self.p.stdout.readline()
        if not header:
            raise RuntimeError("server closed the pipe (died?)")
        header = header.strip()
        if header.startswith(b"ERR"):
            raise RuntimeError("server: " + header.decode("utf-8", "replace"))
        n = int(header)
        chunk = b""
        while len(chunk) < n:
            part = self.p.stdout.read(n - len(chunk))
            if not part:
                raise RuntimeError("short read: wanted %d, got %d" % (n, len(chunk)))
            chunk += part
        return chunk

    def close(self):
        try:
            self.p.stdin.close()
        except OSError:
            pass
        try:
            return self.p.wait(timeout=20)
        except subprocess.TimeoutExpired:
            self.p.kill()
            return -9


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=r"D:/code/Wan2GP/ckpts/Qwen3-VL-32B-Instruct/tokenizer.json")
    ap.add_argument("--bin", default=r"C:/Users/eman5/WuBuMM/build/wubumm_tok_encode.exe")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    from tokenizers import Tokenizer
    from tokenizers.decoders import DecodeStream

    tok = Tokenizer.from_file(args.json)

    # Cases: the prose corpus, plus id lists that contain added/special tokens, because skip_special_tokens changes what a
    # step emits (a dropped token yields "" rather than a held chunk) and those are the ids a chat prompt is full of.
    # Special ids come from the tokenizer under test, not from this file: hardcoding Qwen's 151644 asked a GPT-2 vocab for
    # ids it does not have and the server correctly answered ERR id-not-in-vocabulary. A harness that only works on one
    # vocabulary cannot tell "the decoder is right" from "the decoder was fitted to this file".
    sp = sorted(tok.get_added_tokens_decoder().keys())
    if sp:
        a, b = sp[0], sp[-1]
        plain = [i for i in tok.encode("hello world").ids]
        specials = [plain[:1] + [a] + plain[1:], [a, b], [a, a], [a] + plain + [b] + plain]
    else:
        specials = []
    cases = [(t, tok.encode(t).ids) for t in TEXTS] + [("special ids %r" % s_, s_) for s_ in specials]

    steps = 0
    held = 0
    failures = []
    per_mode = []
    for skip in (False, True):
        cli = Client(args.bin, args.json, skip)
        mode_steps = 0
        try:
            for text, ids in cases:
                ds = DecodeStream(skip)
                want_chunks = [ds.step(tok, i) for i in ids]
                got_chunks = [cli.one(i) for i in ids]

                if args.verbose:
                    print("%r (skip_special=%s)" % (text, skip))
                    print("   hf ", want_chunks)
                    print("   c11", [c.decode("utf-8", "replace") for c in got_chunks])

                for k, (want, got) in enumerate(zip(want_chunks, got_chunks)):
                    steps += 1
                    mode_steps += 1
                    want_b = b"" if want is None else want.encode("utf-8")
                    if want is None:
                        held += 1
                    if want_b != got:
                        failures.append(
                            "skip=%s text %r step %d (id %d): hf %r c11 %r" % (skip, text, k, ids[k], want_b, got)
                        )
                cli.one("R")  # new generation: drop any held ids before the next case (the server is reused)
                joined = b"".join(got_chunks)
                batch = tok.decode(ids, skip_special_tokens=skip).encode("utf-8")
                if joined != batch:
                    failures.append("skip=%s text %r: streamed %r != batch %r" % (skip, text, joined, batch))
        finally:
            rc = cli.close()
            if rc != 0:
                failures.append("server exit code %r (skip=%s)" % (rc, skip))
        per_mode.append((skip, mode_steps))

    for f in failures[:6]:
        print("  FAIL", f)
    if len(failures) > 6:
        print("  ... %d more" % (len(failures) - 6))

    ge = all(any(ord(ch) > 127 for ch in t) for t in TEXTS[1:8])
    for skip, n in per_mode:
        print("  %-18s skip_special=%-5s %d steps" % ("stream-per-step", skip, n))
    print("  %-18s %d steps, %d cases x 2 modes, %d held-back steps, non-ascii coverage %s"
          % ("", steps, len(cases), held, "yes" if ge else "NO"))
    if steps < 100:
        print("  FAIL only %d steps compared" % steps)
        failures.append("step count too small")
    if held < 5:
        print("  FAIL only %d held-back steps -- the split-character path did not exercise" % held)
        failures.append("held-back coverage too small")

    print("STREAM PARITY: %s (%d steps)" % ("FAIL" if failures else "PASS", steps))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
