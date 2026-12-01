#!/usr/bin/env python3
"""gen_decomp_golden.py — golden ids for the characters whose NFC expansion broke the encoder.

The Tibetan capacity bug got through every existing corpus because none of them contained a character with a canonical
decomposition. This pins the whole class: the ten Tibetan codepoints that failed, the worst-case decomposition in Unicode
(U+1F82, four code points), Hangul syllables (algorithmic decomposition), and combining sequences, each as both a bare
probe and wrapped in "a...b".

    python tools/gen_decomp_golden.py     # rewrites knowledge/wubumm/golden/qwen_tok_decomp_golden.json

The ids come from the reference tokenizer; this file is the oracle, so it must be regenerated only when the tokenizer
model itself changes.
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "knowledge", "wubumm", "golden", "qwen_tok_decomp_golden.json")
MODEL_DIR = os.environ.get("WUBUMM_MODEL_DIR", r"D:\code\Wan2GP\ckpts\Qwen3-VL-32B-Instruct")

# the ten that failed, plus the Unicode worst cases
CPS = [
    0x0F4D, 0x0F76, 0x0F78, 0x0F81, 0x0F93, 0x0F9D, 0x0FA2, 0x0FA7, 0x0FAC, 0x0FB9,  # Tibetan
    0x1F82,                                                                          # longest canonical decomposition (4)
    0xAC00, 0xAC01, 0xD7A3,                                                          # Hangul LV / LVT / last
    0x00C5, 0x212B, 0x1E0A, 0x0344, 0x1E33,                                          # A-ring, Angstrom, D-dot, ...
]


def main():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True)
    cases = []
    for cp in CPS:
        ch = chr(cp)
        for probe in (ch, "a" + ch + "b"):
            cases.append({"kind": "decomp", "prompt": probe,
                          "ids": tok.encode(probe, add_special_tokens=False)})
    # combining sequences: order matters, and NFC must recompose them
    for probe in ("e\u0301", "e\u0323\u0301", "a\u0300\u0316", "\u1100\u1161\u11a8"):
        cases.append({"kind": "decomp", "prompt": probe,
                      "ids": tok.encode(probe, add_special_tokens=False)})

    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        json.dump({"kind": "decomp", "model": os.path.basename(MODEL_DIR), "cases": cases}, f,
                  ensure_ascii=False, indent=1)
        f.write("\n")
    print(f"wrote {os.path.relpath(OUT, ROOT)} ({len(cases)} cases, "
          f"{sum(len(c['ids']) for c in cases)} ids)")


if __name__ == "__main__":
    sys.exit(main())
