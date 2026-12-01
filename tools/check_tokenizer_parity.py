#!/usr/bin/env python3
"""A/B the C11 tokenizer against the reference on every prompt the repo already has goldens for.

  python tools/check_tokenizer_parity.py                 # c11 vs hf, needs transformers
  python tools/check_tokenizer_parity.py --fast-only     # skip the golden corpora

Sources, all reference-generated and versioned:
  knowledge/wubumm/golden/qwen_tok_golden.json        (curated cases)
  knowledge/wubumm/golden/qwen_tok_added_golden.json  (added tokens)
  knowledge/wubumm/golden/qwen_tok_mv_golden.json     (the real MV prompts)
plus build/obama/prompts_struct/*.txt read raw, and a few prompts with newlines (one-shot path).

Exit code is 0 only if every prompt matches id for id.
"""
import glob
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wubu_tokenizer import C11Tokenizer, HFTokenizer  # noqa: E402

GOLDENS = [
    "knowledge/wubumm/golden/qwen_tok_golden.json",
    "knowledge/wubumm/golden/qwen_tok_added_golden.json",
    "knowledge/wubumm/golden/qwen_tok_mv_golden.json",
]

EXTRA = [
    "",
    " ",
    "a" * 5000,
    "line one\nline two\nline three",
    "tab\there and newline\nthere",
    "  \n  ",
    "<|im_start|>multi\nline<|im_end|>",
]


def collect():
    prompts = []
    for path in GOLDENS:
        if not os.path.exists(path):
            print("  (skipping %s: absent)" % path)
            continue
        doc = json.load(open(path, encoding="utf-8"))
        prompts += [(c.get("source", doc.get("kind", "golden")), c["prompt"]) for c in doc["cases"]]
    for path in sorted(glob.glob("build/obama/prompts_struct/*.txt")):
        prompts.append((os.path.basename(path), open(path, "rb").read().decode("utf-8")))
    prompts += [("edge", p) for p in EXTRA]
    return prompts


def main():
    prompts = collect()
    c11 = C11Tokenizer()
    hf = HFTokenizer()
    print("checking %d prompts (c11 %s)" % (len(prompts), c11.binary))

    bad = 0
    total_ids = 0
    t_c11 = t_hf = 0.0
    for tag, text in prompts:
        a0 = time.perf_counter()
        got = c11.encode(text)
        a1 = time.perf_counter()
        want = hf.encode(text)
        a2 = time.perf_counter()
        t_c11 += a1 - a0
        t_hf += a2 - a1
        total_ids += len(want)
        if got != want:
            bad += 1
            n = min(len(got), len(want))
            first = next((i for i in range(n) if got[i] != want[i]), n)
            print("  MISMATCH [%s] %r -> first diff at %d: c11 %s vs hf %s (len %d vs %d)"
                  % (tag, text[:60], first, got[max(0, first - 2):first + 3], want[max(0, first - 2):first + 3],
                     len(got), len(want)))
    c11.close()
    print("parity: %d/%d prompts, %d ids, c11 %.1f ms total, hf %.1f ms total"
          % (len(prompts) - bad, len(prompts), total_ids, t_c11 * 1000, t_hf * 1000))
    print("TOKENIZER PARITY: %s" % ("OK" if bad == 0 else "FAIL (%d prompts)" % bad))
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
