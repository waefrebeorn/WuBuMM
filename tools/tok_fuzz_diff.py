"""Randomised differential fuzz: C11 encoder vs the HF oracle, on strings nobody chose by hand.

Every corpus in this repo was written by the same person who wrote the encoder, which is the oldest weakness in
testing. This generates strings from categories that have historically broken tokenisers -- combining marks after
base characters, ZWJ sequences, CR/LF runs, tabs next to punctuation, digits attached to letters, RTL marks, fullwidth
forms, variation selectors, unpaired surrogates (rejected), control bytes -- and compares id-for-id against the Rust
tokenizers library.

One process, many frames: the server is started once and fed frames, so 20k strings cost seconds rather than 20k
process spawns, and a failure is reported with the exact bytes and the first index that diverges.

  python tools/tok_fuzz_diff.py --n 20000
  python tools/tok_fuzz_diff.py --n 2000 --seed 7 --verbose
"""

import argparse
import json
import os
import random
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_JSON = r"D:/code/Wan2GP/ckpts/Qwen3-VL-32B-Instruct/tokenizer.json"
DEFAULT_BIN = os.path.join(REPO, "build", "wubumm_tok_encode.exe")

# Each pool is a category a tokeniser can get wrong, kept separate so a failure names the shape that caused it.
POOLS = {
    "ascii_letters": "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ",
    "digits": "0123456789",
    "punct": "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~",
    "space": " \t\r\n",
    "latin_ext": "àáâãäåæçèéêëìíîïñòóôõöøùúûüýÿß",
    "combining": "\u0300\u0301\u0302\u0308\u0327\u030a\u034f",
    "cjk": "日本語中文漢字한국어",
    "rtl": "مرحباالعربيةעברית",
    "devanagari": "नमस्तेदुनिया",
    "emoji": "🐍🚀🌍🔥✨",
    "zwj_marks": "\u200d\ufe0f\u200b\u200e",
    "fullwidth": "ＡＢＣ１２３，。",
    "math": "∑∫√∞≈≠±×÷",
    "control": "\x00\x01\x1f\x7f",
    "contractions": "'s 't 're 've 'm 'll 'd 'S 'T",
}


def gen(rng, parts):
    n = rng.randint(0, 6)
    out = []
    for _ in range(n):
        pool = rng.choice(parts)
        s = POOLS[pool]
        k = rng.randint(1, min(8, len(s)))
        start = rng.randrange(0, max(1, len(s) - k + 1))
        out.append(s[start:start + k])
    return "".join(out)


class Server:
    def __init__(self, binary, json_path):
        self.p = subprocess.Popen([binary, json_path, "--serve"], stdin=subprocess.PIPE, stdout=subprocess.PIPE)

    def encode(self, text):
        payload = text.encode("utf-8", "surrogatepass")
        self.p.stdin.write(str(len(payload)).encode() + b"\n" + payload)
        self.p.stdin.flush()
        line = self.p.stdout.readline()
        if not line:
            raise RuntimeError("server died")
        line = line.strip()
        if line.startswith(b"ERR"):
            return line.decode("utf-8", "replace")
        if line == b"EMPTY":
            return []
        return [int(t) for t in line.split()]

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
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=20261201)
    ap.add_argument("--json", default=DEFAULT_JSON)
    ap.add_argument("--bin", default=DEFAULT_BIN)
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--out", default=os.path.join(REPO, "build", "tok_fuzz_failures.json"))
    args = ap.parse_args()

    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(args.json)
    srv = Server(args.bin, args.json)
    rng = random.Random(args.seed)
    parts = list(POOLS)

    failures = []
    empty = 0
    try:
        for i in range(args.n):
            text = gen(rng, parts)
            want = tok.encode(text).ids
            got = srv.encode(text)
            if got == []:
                empty += 1
            if isinstance(got, str):
                failures.append({"i": i, "text": text, "kind": "error", "got": got, "want": want[:12]})
            elif got != want:
                k = next((j for j in range(min(len(got), len(want))) if got[j] != want[j]),
                         min(len(got), len(want)))
                failures.append({"i": i, "text": text, "kind": "mismatch", "at": k,
                                 "want": want[max(0, k - 2):k + 4], "got": got[max(0, k - 2):k + 4],
                                 "want_len": len(want), "got_len": len(got)})
            if args.verbose and i % 1000 == 0:
                print("  %d/%d ... %d failures" % (i, args.n, len(failures)))
            if len(failures) >= 25:
                break
    finally:
        rc = srv.close()

    if failures:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump({"seed": args.seed, "n": args.n, "failures": failures}, f, indent=1, ensure_ascii=False)
        for f_ in failures[:5]:
            print("  FAIL #%d %s %r" % (f_["i"], f_["kind"], f_["text"]))
            if f_["kind"] == "mismatch":
                print("        at %d: want %s got %s" % (f_["at"], f_.get("want"), f_.get("got")))
        if len(failures) > 5:
            print("  ... %d more (all in %s)" % (len(failures) - 5, args.out))

    print("  %-18s %d strings, seed %d, %d empty, server exit %s"
          % ("fuzz-diff", args.n, args.seed, empty, rc))
    ok = not failures and rc == 0
    print("FUZZ DIFF: %s" % ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
