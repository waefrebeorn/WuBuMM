#!/usr/bin/env python3
"""Flatten knowledge/wubumm/golden/qwen_tok_golden.json into the TSV the C test reads.

Line format (prompt escaped so newlines/tabs survive):
  kind <TAB> n_ids <TAB> ids(space separated) <TAB> prompt
"""
import json
import sys


BS = chr(92)  # backslash, spelled this way so no escaping layer can eat it


def esc(s):
    return (s.replace(BS, BS + BS)
             .replace(chr(10), BS + "n")
             .replace(chr(13), BS + "r")
             .replace(chr(9), BS + "t"))


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else "knowledge/wubumm/golden/qwen_tok_golden.json"
    dst = sys.argv[2] if len(sys.argv) > 2 else "build/tok_golden.tsv"
    d = json.load(open(src, encoding="utf-8"))
    with open(dst, "w", encoding="utf-8", newline="\n") as f:
        for c in d["cases"]:
            f.write("%s\t%d\t%s\t%s\n" % (c["kind"], len(c["ids"]), " ".join(map(str, c["ids"])), esc(c["prompt"])))
    print("wrote %s (%d cases)" % (dst, len(d["cases"])))


if __name__ == "__main__":
    main()
