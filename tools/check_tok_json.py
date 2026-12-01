#!/usr/bin/env python3
"""Diff the C11 tokenizer.json parse against Python's json module, as sets — not counts.

usage: python tools/check_tok_json.py <tokenizer.json> [outdir]

Compares every vocab key -> id and every merge string -> rank in both directions and reports the first few of each kind of
disagreement. Exit 0 only when the two parses are identical.
"""
import json
import os
import sys


def main() -> int:
    if len(sys.argv) < 2:
        print("usage: check_tok_json.py <tokenizer.json> [outdir]")
        return 2
    path = sys.argv[1]
    outdir = sys.argv[2] if len(sys.argv) > 2 else "build"

    with open(path, "r", encoding="utf-8") as f:
        tj = json.load(f)
    ref_vocab = tj["model"]["vocab"]
    ref_merges = tj["model"]["merges"]

    c_vocab = {}
    with open(os.path.join(outdir, "vocab_dump.txt"), "r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            k, _, v = line.rpartition("\t")
            c_vocab[k] = int(v)

    c_merges = {}
    with open(os.path.join(outdir, "merges_dump.txt"), "r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            r, _, s = line.partition("\t")
            c_merges[s] = int(r)

    only_ref_v = [k for k in ref_vocab if k not in c_vocab]
    only_c_v = [k for k in c_vocab if k not in ref_vocab]
    val_bad = [k for k in ref_vocab if k in c_vocab and c_vocab[k] != ref_vocab[k]]

    only_ref_m = [m for m in ref_merges if m not in c_merges]
    only_c_m = [m for m in c_merges if m not in ref_merges]
    rank_bad = [m for m, i in enumerate(ref_merges) if m in c_merges and c_merges[m] != i]

    print("vocab:  ref %d  c11 %d  | missing %d  extra %d  wrong-id %d"
          % (len(ref_vocab), len(c_vocab), len(only_ref_v), len(only_c_v), len(val_bad)))
    print("merges: ref %d  c11 %d  | missing %d  extra %d  wrong-rank %d"
          % (len(ref_merges), len(c_merges), len(only_ref_m), len(only_c_m), len(rank_bad)))
    for label, items in (("vocab missing", only_ref_v), ("vocab extra", only_c_v),
                         ("wrong id", val_bad), ("merge missing", only_ref_m),
                         ("merge extra", only_c_m), ("wrong rank", rank_bad)):
        if items:
            print("  %s: %r" % (label, items[:5]))

    ok = not (only_ref_v or only_c_v or val_bad or only_ref_m or only_c_m or rank_bad)
    print("TOK JSON EXACT:", "OK" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
