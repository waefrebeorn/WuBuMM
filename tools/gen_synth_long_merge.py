#!/usr/bin/env python3
"""Build a synthetic BPE tokenizer whose longest merge key is longer than any real vocabulary has.

Why: the real Qwen3-VL tokenizer's longest merge key is 257 bytes, so no committed corpus ever exercises the code path
that grows the merge-key buffer past its stack capacity. A fix on an unexercised path is a guess. This generator makes the
path unavoidable -- progressive merges a+a=aa, aa+a=aaa ... up to `--n` characters, so the last merge key is n-1 bytes --
and writes the reference ids from the Rust `tokenizers` library, which shares no code with the C11 port.

Output:
  <out>/tokenizer.json   minimal but complete BPE tokenizer, ByteLevel pre-tokenizer, no regex splitting
  <out>/probe.tsv        kind <TAB> n_ids <TAB> ids <TAB> prompt  (the format tests/test_tok_golden.c reads)

Lengths are chosen around the old 512-byte buffer: 511/512/513 straddle it, 599/600/601 are well past it.
"""
import argparse
import json
import os
import sys

# The fixture has to declare the same rules the C11 encoder implements, or it tests a different tokenizer and passes for
# the wrong reason. It used to declare ByteLevel with use_regex=False ("no splitting at all"); the new loader reads the
# file, correctly refuses rules it cannot reproduce, and that refusal exposed the mismatch -- the probe strings simply
# happened to split identically under both rules. This is Qwen's pattern, verbatim from the real tokenizer.json.
QWEN_SPLIT_PATTERN = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}|"
                      r" ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+")

# GPT-2 byte -> unicode mapping (the alphabet ByteLevel BPE works on). Spelled out instead of importing transformers so
# the generator also runs where only `tokenizers` is installed.
def bytes_to_unicode():
    bs = (list(range(ord("!"), ord("~") + 1)) + list(range(ord("\u00a1"), ord("\u00ac") + 1))
          + list(range(ord("\u00ae"), ord("\u00ff") + 1)))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


def esc(s):
    BS = chr(92)
    return (s.replace(BS, BS + BS).replace(chr(10), BS + "n")
            .replace(chr(13), BS + "r").replace(chr(9), BS + "t"))


def build(n_max):
    b2u = bytes_to_unicode()
    vocab = {}
    for b in range(256):
        vocab[b2u[b]] = b
    # Doubling chain: a+a -> aa, aa+aa -> aaaa, ... Every step leaves exactly one mergeable pair, so BPE can actually reach
    # a single long token. A progressive chain (a+a, aa+a, aaa+a, ...) does NOT: once a+a has been applied everywhere the
    # word is all "aa" pairs with no lone 'a' left, so the higher ranks are unreachable -- correct BPE, useless as a stress
    # test, and it silently passed while testing nothing.
    merges = []
    nxt = 256
    k = 1
    while (1 << k) <= n_max:
        tok = "a" * (1 << k)
        if tok not in vocab:
            vocab[tok] = nxt
            nxt += 1
        merges.append(["a" * (1 << (k - 1)), "a" * (1 << (k - 1))])
        k += 1
    return {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": [],
        "normalizer": {"type": "NFC"},
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {"type": "Split", "pattern": {"Regex": QWEN_SPLIT_PATTERN}, "behavior": "Isolated", "invert": False},
                {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": True},
            ],
        },
        "post_processor": None,
        "decoder": {"type": "ByteLevel", "add_prefix_space": True, "trim_offsets": True, "use_regex": True},
        "model": {
            "type": "BPE",
            "dropout": None,
            "unk_token": None,
            "continuing_subword_prefix": None,
            "end_of_word_suffix": None,
            "fuse_unk": False,
            "byte_fallback": False,
            "vocab": vocab,
            "merges": merges,
        },
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1024, help="longest a-run the doubling merges can build (bytes in the final key = n+1)")
    ap.add_argument("--out", default="build/synth_long_merge")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    tok_json = build(args.n)
    jpath = os.path.join(args.out, "tokenizer.json")
    with open(jpath, "w", encoding="utf-8", newline="\n") as f:
        json.dump(tok_json, f)
    longest_key = max(len(a) + 1 + len(b) for a, b in tok_json["model"]["merges"])
    print("wrote %s: vocab=%d merges=%d longest merged key=%d bytes"
          % (jpath, len(tok_json["model"]["vocab"]), len(tok_json["model"]["merges"]), longest_key))

    # Same vocabulary in the legacy one-string form, so both shapes the loader must accept are exercised end to end.
    legacy = json.loads(json.dumps(tok_json))
    legacy["model"]["merges"] = ["%s %s" % (a, b) for a, b in tok_json["model"]["merges"]]
    lpath = os.path.join(args.out, "tokenizer_legacy.json")
    with open(lpath, "w", encoding="utf-8", newline="\n") as f:
        json.dump(legacy, f)
    print("wrote %s: merges as legacy 'left right' strings" % lpath)

    try:
        from tokenizers import Tokenizer  # Rust reference implementation
    except ImportError:
        print("FATAL: the `tokenizers` package is required to produce reference ids", file=sys.stderr)
        return 2
    ref = Tokenizer.from_str(open(jpath, encoding="utf-8").read())

    probes = [1, 2, 3, 4, 511, 512, 513, 767, 1023, 1024, 1025, 1536]
    tsv = os.path.join(args.out, "probe.tsv")
    with open(tsv, "w", encoding="utf-8", newline="\n") as f:
        for n in probes:
            prompt = "a" * n
            ids = ref.encode(prompt, add_special_tokens=False).ids
            f.write("synth_long_merge\t%d\t%s\t%s\n" % (len(ids), " ".join(map(str, ids)), esc(prompt)))
    print("wrote %s: %d probes (a^1 .. a^%d), reference ids from tokenizers %s"
          % (tsv, len(probes), max(probes), getattr(__import__("tokenizers"), "__version__", "?")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
