#!/usr/bin/env python3
"""Reference ids for prompted text that contains added tokens (`<|im_start|>` and friends).

These ids live above model.vocab (151643+) and are matched on raw text before normalization, so they exercise a path the
byte-level corpus cannot reach. Generated, never hand-written:
  /d/code/Wan2GP/.venv_win/scripts/python.exe tools/gen_tok_added_golden.py

Writes knowledge/wubumm/golden/qwen_tok_added_golden.json in the same schema as qwen_tok_golden.json, so
tools/dump_tok_golden_tsv.py and tests/test_tok_golden.c read it unchanged.
"""
import json
import sys

from transformers import AutoTokenizer

MODEL_DIR = r"D:\code\Wan2GP\ckpts\Qwen3-VL-32B-Instruct"
OUT = "knowledge/wubumm/golden/qwen_tok_added_golden.json"

CASES = [
    ("special", "<|im_start|>system<|im_end|>hello"),
    ("special", "<|vision_start|><|vision_end|>"),
    ("special", "<|im_start|>"),
    ("special", "<|im_start|> <|im_end|>"),
    ("special", "a<|im_end|>b"),
    ("special", "<|im_start|>x"),
    ("special", "<|im_start|>e\u0301"),          # special kept verbatim, remainder NFC-normalized
    ("special", "<|object_ref_start|>the cat<|object_ref_end|>"),
    ("special", "<|box_start|>(1,2)<|box_end|>"),
    ("special", "<|endoftext|>plain text after eot"),
    ("special", "text before <tool_response>x</tool_response> text after"),
    ("special", "<|im_start|><|im_start|><|im_end|>"),
    ("special", "<|vision_pad|><|vision_pad|><|vision_pad|>"),
    ("special", "mixed <|quad_start|>多言語 test<|quad_end|> 123"),
    ("special", "<|im_start|>  leading spaces"),
    ("special", "trailing spaces  <|im_end|>"),
]


def main():
    tok = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True)
    spec = json.load(open(MODEL_DIR + r"\tokenizer.json", encoding="utf-8"))
    cases = []
    for kind, prompt in CASES:
        ids = tok.encode(prompt, add_special_tokens=False)
        cases.append({"kind": kind, "prompt": prompt, "ids": ids})
    doc = {
        "kind": "tokenizer_golden",
        "source": "transformers AutoTokenizer.encode(add_special_tokens=False)",
        "model_dir": MODEL_DIR,
        "spec": {
            "tokenizer_json": {
                "normalizer": spec.get("normalizer"),
                "pre_tokenizer": spec.get("pre_tokenizer"),
                "decoder": spec.get("decoder"),
                "added_tokens": len(spec.get("added_tokens", [])),
                "vocab_size": len(spec["model"]["vocab"]),
                "merges": len(spec["model"]["merges"]),
            }
        },
        "cases": cases,
    }
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        json.dump(doc, f, ensure_ascii=False, indent=1)
        f.write("\n")
    print("wrote %s: %d cases, id range %d..%d"
          % (OUT, len(cases), min(min(c["ids"]) for c in cases), max(max(c["ids"]) for c in cases)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
