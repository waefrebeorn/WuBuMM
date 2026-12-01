#!/usr/bin/env python3
"""Generate a randomised tokenizer corpus with reference ids, in the TSV the C gate reads.

Run under the Wan2GP venv (needs transformers), because the whole point is that the ids come from the shipped tokenizer
and not from any C-side assumption:
  /d/code/Wan2GP/.venv_win/scripts/python.exe tools/gen_tok_fuzz.py [n_cases] [out.tsv]

Character pool is deliberately nasty: clitics in mixed case, digit runs, every flavour of whitespace including the
zero-width-adjacent ones, Latin-1 accents, CJK, Cyrillic, Arabic, Devanagari, emoji with ZWJ sequences, combining marks,
and punctuation soup. No NUL (C strings) and no lone surrogates (not encodable).
"""
import random
import sys

from transformers import AutoTokenizer

MODEL_DIR = r"D:\code\Wan2GP\ckpts\Qwen3-VL-32B-Instruct"
BS = chr(92)


def esc(s):
    return (s.replace(BS, BS + BS)
             .replace(chr(10), BS + "n")
             .replace(chr(13), BS + "r")
             .replace(chr(9), BS + "t"))


POOLS = [
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ",
    "0123456789",
    " .,;:!?'\"()[]{}<>-—–_/\\|@#$%^&*+=~`",
    " \t\n\r",
    " \u00a0\u3000\u2028\u2029\u2009\u200a\u205f",
    "áéíóúñçüßàèìòùâêîôûäëïö",
    "東京大阪京都日本語中文简体繁體한국어",
    "абвгдеёжзийклмнопрстуфхцчшщыэюя",
    "ابتثجحخدذرزسشصضطظعغفقكلمنهوي",
    "अआइईउऊएऐओऔकखगघङचछजझ",
    "🔥🐉🌊🎛️👁️‍🗨️✨🫠",
    "\u0301\u0308\u0327",  # combining marks
    "'s 't 're 've 'm 'll 'd 'S 'T 'RE 'VE 'M 'LL 'D",
]

WEIGHTS = [30, 12, 14, 10, 6, 6, 6, 5, 3, 3, 4, 2, 8]

# Whole tokens, inserted intact. Sampling single characters from a string of them never yields one: the first attempt at
# this corpus contained zero added tokens and passed vacuously.
SPECIALS = ["<|im_start|>", "<|im_end|>", "<|endoftext|>", "<|vision_start|>", "<|vision_end|>",
            "<|object_ref_start|>", "<|object_ref_end|>", "<|box_start|>", "<|box_end|>",
            "<|quad_start|>", "<|quad_end|>", "<|vision_pad|>", "<tool_response>", "</tool_response>"]


def make_case(rng):
    n = rng.randint(0, 60)
    parts = []
    for _ in range(n):
        if rng.random() < 0.22:
            parts.append(rng.choice(SPECIALS))
            continue
        pool = rng.choices(POOLS, weights=WEIGHTS, k=1)[0]
        if rng.random() < 0.25:
            parts.append(pool if len(pool) <= 4 else pool[rng.randrange(len(pool))])
        else:
            parts.append(pool[rng.randrange(len(pool))])
    s = "".join(parts)
    return s[:220]


def count_specials(s):
    return sum(s.count(t) for t in SPECIALS)


def main():
    n_cases = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
    out = sys.argv[2] if len(sys.argv) > 2 else "build/tok_fuzz.tsv"
    tok = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True)
    rng = random.Random(20261201)

    rows = []
    seen = set()
    while len(rows) < n_cases:
        s = make_case(rng)
        if not s or s in seen:
            continue
        seen.add(s)
        ids = tok.encode(s, add_special_tokens=False)
        rows.append((s, ids))

    with open(out, "w", encoding="utf-8", newline=chr(10)) as f:
        for s, ids in rows:
            p = esc(s)
            assert chr(10) not in p and chr(9) not in p
            line = "fuzz\t%d\t%s\t%s\n" % (len(ids), " ".join(map(str, ids)), p)
            f.write(line)
    total = sum(len(i) for _, i in rows)
    with_special = sum(1 for s, _ in rows if count_specials(s))
    print("wrote %s: %d strings, %d ids total, max len %d ids, %d strings contain added tokens"
          % (out, len(rows), total, max(len(i) for _, i in rows), with_special))
    if with_special == 0:
        print("FATAL: corpus does not exercise added tokens")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
