#!/usr/bin/env python3
"""Reference ids for the real MV prompts this engine actually tokenizes.

Reads build/obama/prompts_struct/*.txt as raw bytes (no trimming, matching the C tool's default), encodes each with the
reference tokenizer, and writes knowledge/wubumm/golden/qwen_tok_mv_golden.json in the same schema as the other goldens.

  /d/code/Wan2GP/.venv_win/scripts/python.exe tools/gen_tok_mv_golden.py
"""
import glob
import json
import os
import sys

from transformers import AutoTokenizer

MODEL_DIR = r"D:\code\Wan2GP\ckpts\Qwen3-VL-32B-Instruct"
OUT = "knowledge/wubumm/golden/qwen_tok_mv_golden.json"
PROMPT_GLOB = "build/obama/prompts_struct/*.txt"


def main():
    paths = sorted(glob.glob(PROMPT_GLOB))
    if not paths:
        print("no prompts found at %s" % PROMPT_GLOB)
        return 2
    tok = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True)
    spec = json.load(open(MODEL_DIR + r"\tokenizer.json", encoding="utf-8"))

    cases = []
    for path in paths:
        raw = open(path, "rb").read()
        text = raw.decode("utf-8")
        ids = tok.encode(text, add_special_tokens=False)
        cases.append({"kind": "mv", "prompt": text, "ids": ids, "source": os.path.basename(path)})

    doc = {
        "kind": "tokenizer_golden",
        "source": "transformers AutoTokenizer.encode(add_special_tokens=False) over build/obama/prompts_struct/*.txt",
        "model_dir": MODEL_DIR,
        "spec": {
            "tokenizer_json": {
                "normalizer": spec.get("normalizer"),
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
    print("wrote %s: %d cases, %d ids total, %d..%d ids each"
          % (OUT, len(cases), sum(len(c["ids"]) for c in cases),
             min(len(c["ids"]) for c in cases), max(len(c["ids"]) for c in cases)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
