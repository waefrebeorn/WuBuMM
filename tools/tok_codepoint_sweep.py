"""Exhaustive code-point sweep: every Unicode scalar value, c11 vs HuggingFace.

Why: fuzzing samples; properties do not. The matcher decides segment boundaries from \\p{L}, \\p{N} and \\s, which come
from tables whose Unicode version must match the reference's `regex` crate exactly. A version skew shows up only on code
points added in the newer revision, so random strings essentially never hit it. This walks the whole code point space.

Contexts per code point (a bare char can agree by luck; adjacent letters force the class to matter):
    <cp>            bare
    <cp>a           class decides whether it joins the following letter
    a<cp>b          class decides whether a letter run breaks around it

Run:  python tools/tok_codepoint_sweep.py [--start 0] [--stop 0x110000] [--limit N]
Exit 0 only when every context matches.
"""
import argparse
import os
import sys
import unicodedata

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wubu_tokenizer import C11Tokenizer  # noqa: E402

TOK = os.environ.get(
    "WUBU_TOK_JSON", r"D:/code/Wan2GP/ckpts/Qwen3-VL-32B-Instruct/tokenizer.json"
)


class HF:
    def __init__(self, path):
        from tokenizers import Tokenizer
        self.tok = Tokenizer.from_file(path)

    def encode(self, text):
        return list(self.tok.encode(text).ids)


def name(cp):
    try:
        return unicodedata.name(chr(cp))
    except ValueError:
        return "<unnamed>"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=lambda s: int(s, 0), default=0)
    ap.add_argument("--stop", type=lambda s: int(s, 0), default=0x110000)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    c11 = C11Tokenizer(tokenizer_json=TOK)
    hf = HF(TOK)
    tested = mismatched = 0
    shown = 0
    try:
        for cp in range(args.start, args.stop):
            if 0xD800 <= cp <= 0xDFFF:  # not scalar values
                continue
            ch = chr(cp)
            for text in (ch, ch + "a", "a" + ch + "b"):
                tested += 1
                if c11.encode(text) != hf.encode(text):
                    mismatched += 1
                    if shown < 40:
                        shown += 1
                        print("MISMATCH U+%04X %-40s %r c11=%s hf=%s"
                              % (cp, name(cp)[:40], text, c11.encode(text), hf.encode(text)))
                    break  # one report per code point is enough to name the table gap
            if args.limit and tested >= args.limit:
                break
    finally:
        c11.close()
    print("CODEPOINT SWEEP: %d contexts over U+%04X..U+%04X, %d code points mismatched"
          % (tested, args.start, args.stop - 1, mismatched))
    return 0 if mismatched == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
