"""Apostrophe matrix: every ' + two-letter combination, plus every contraction followed by more text.

Why this exists: random fuzz found "'lef" only at seed 21 of 40,000 strings, after ~300,000 earlier strings missed it.
The bug was in one branch of the contraction rule, so the right test is the rule's whole input space, not a sample:
2 x 26 x 26 two-letter cases, the same in upper case, and each contraction with a tail appended ("'re" + "st", "'ll" +
"ama"), because a wrong match length only changes ids when the tail can merge with what came before.

Reference is HuggingFace on the same file. Run:  python tools/tok_apostrophe_matrix.py
"""
import argparse
import itertools
import os
import string
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wubu_tokenizer import C11Tokenizer  # noqa: E402


class HFTokenizer:
    """Reference, bound to the same tokenizer.json the C side loads (not a model directory)."""

    def __init__(self, path):
        from tokenizers import Tokenizer
        self.tok = Tokenizer.from_file(path)

    def encode(self, text):
        return list(self.tok.encode(text).ids)

TOK = os.environ.get(
    "WUBU_TOK_JSON", r"D:/code/Wan2GP/ckpts/Qwen3-VL-32B-Instruct/tokenizer.json"
)

CONTRACTIONS = ["'s", "'t", "'re", "'ve", "'m", "'ll", "'d"]


def cases():
    lower = string.ascii_lowercase
    for a, b in itertools.product(lower, lower):
        yield "'" + a + b
        yield "'" + a + b + "cdef"
        yield "'" + a + b + " "
        yield "word'" + a + b
    for a, b in itertools.product(string.ascii_uppercase, string.ascii_uppercase):
        yield "'" + a + b
        yield "'" + a + b + "CDEF"
    for c in CONTRACTIONS:
        yield c
        yield c + "st"
        yield c + "gh"
        yield c + "ama"
        yield c.upper()
        yield c.upper() + "ST"
        yield "we" + c + "x"
    # the specific shape that was wrong, and its neighbours
    for t in ["'lef", "'lefg", "'le", "'lefgh", "'re", "'ref", "'ll", "'llf", "'ve", "'vex",
              "'d", "'df", "'s", "'sf", "'t", "'tf", "'m", "'mf"]:
        yield t


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=TOK, help="tokenizer.json (same file both sides)")
    ap.add_argument("--bin", default=None, help="C11 encoder binary; defaults to the wrapper's own")
    args = ap.parse_args()
    c11 = C11Tokenizer(binary=args.bin, tokenizer_json=args.json)
    hf = HFTokenizer(args.json)
    n = 0
    bad = 0
    try:
        for s in cases():
            n += 1
            a, b = c11.encode(s), hf.encode(s)
            if a != b:
                bad += 1
                if bad <= 10:
                    print("MISMATCH %r\n  c11 %s\n  hf  %s" % (s, a, b))
    finally:
        c11.close()
    print("APOSTROPHE MATRIX: %d cases, %d mismatches" % (n, bad))
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
