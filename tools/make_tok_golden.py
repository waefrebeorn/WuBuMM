#!/usr/bin/env python3
"""Build the golden tokenizer gate for the C11 port: reference token ids from the real Qwen3-VL tokenizer.

Writes build/qwen_tok_golden.json:
  { "spec": {vocab_size, merges, pre_tokenizer, decoder, byte_level, add_special_tokens},
    "cases": [ {"prompt": str, "ids": [...] , "kind": "ascii|unicode|emoji|mixed"} ... ] }

The C11 implementation must reproduce `ids` exactly for every case. Run with the Wan2GP venv:
  /d/code/Wan2GP/.venv_win/scripts/python.exe build/make_tok_golden.py
"""
import json
import os
import sys

from transformers import AutoTokenizer

MODEL_DIR = r"D:\code\Wan2GP\ckpts\Qwen3-VL-32B-Instruct"
OUT = "build/qwen_tok_golden.json"

CASES = [
    ("a cyberpunk city at night, neon signs reflecting in wet asphalt", "ascii"),
    ("close-up of a hummingbird hovering, 4k, shallow depth of field", "ascii"),
    ("The quick brown fox jumps over the lazy dog.", "ascii"),
    ("it's 3.5 seconds of silence, then a door slams!", "ascii"),
    ("café au lait on a rainy paris balcony", "unicode"),
    ("東京の夜景、ネオンが雨に濡れた路面に映る", "unicode"),
    ("música suave con guitarra acústica", "unicode"),
    ("a dragon 火 breathing 火 gold, emoji 🔥🐉 and numbers 12345", "mixed"),
    ("", "empty"),
    ("   leading and trailing   spaces   ", "ascii"),
    ("line one\nline two\ttabbed", "ascii"),
    ("UPPERCASE MiXeD 999 %% -- __", "ascii"),
]


def main() -> int:
    tok = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True)
    spec = {
        "vocab_size": len(tok),
        "add_special_tokens": False,
        "model_max_length": int(getattr(tok, "model_max_length", 0) or 0),
    }
    # The structural knobs the C11 implementation has to reproduce, straight from tokenizer.json.
    tj_path = os.path.join(MODEL_DIR, "tokenizer.json")
    with open(tj_path, "r", encoding="utf-8") as f:
        tj = json.load(f)
    spec["tokenizer_json"] = {
        "model.type": tj.get("model", {}).get("type"),
        "model.vocab_size": len(tj.get("model", {}).get("vocab", {})),
        "model.merges": len(tj.get("model", {}).get("merges", [])),
        "model.byte_fallback": tj.get("model", {}).get("byte_fallback"),
        "model.unk_token": tj.get("model", {}).get("unk_token"),
        "pre_tokenizer": tj.get("pre_tokenizer"),
        "normalizer": tj.get("normalizer"),
        "decoder": tj.get("decoder"),
        "post_processor.type": (tj.get("post_processor") or {}).get("type"),
        "added_tokens": len(tj.get("added_tokens", [])),
    }

    cases = []
    for prompt, kind in CASES:
        ids = tok.encode(prompt, add_special_tokens=False)
        cases.append({"prompt": prompt, "kind": kind, "ids": ids, "n": len(ids)})

    os.makedirs("build", exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump({"spec": spec, "cases": cases}, f, ensure_ascii=False, indent=1)

    print("wrote", OUT)
    print("vocab", spec["vocab_size"], "merges", spec["tokenizer_json"]["model.merges"],
          "pre", json.dumps(spec["tokenizer_json"]["pre_tokenizer"])[:120])
    for c in cases:
        print("  %-8s %3d ids  %s" % (c["kind"], c["n"], c["prompt"][:44]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
