#!/usr/bin/env python3
"""ab_encoder_ids.py — run the real encoder through all 12 MV prompts on three tokenizer backends and compare ids.

The encoder's forward pass is 50 layers of a 32B model in numpy, i.e. hours; the tokenizer seam is fully exercised by the
ids alone, so `qwen3vl_encoder.py <prompt> --ids-only` is the affordable runtime artifact. This drives that entry point
(c11 | hf | check) over every real prompt and fails unless all three produce the same id list.

    python tools/ab_encoder_ids.py

Exit 0 only if every prompt matches on every backend.
"""
import glob
import hashlib
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = os.environ.get("PY", r"D:\code\Wan2GP\.venv_win\scripts\python.exe")
ENC = os.path.join(ROOT, "qwen3vl_encoder.py")
PROMPTS = os.path.join(ROOT, "build", "obama", "prompts_struct", "*.txt")


def ids_for(text, backend):
    env = dict(os.environ, WUBUMM_TOK_BACKEND=backend)
    r = subprocess.run([PY, ENC, text, "--ids-only"], capture_output=True, env=env, cwd=ROOT)
    line = next((l for l in r.stdout.decode("utf-8", "replace").splitlines() if l.startswith("IDS ")), None)
    if r.returncode != 0 or not line:
        tail = r.stderr.decode("utf-8", "replace").strip().splitlines()[-1:] or [""]
        raise RuntimeError(f"{backend}: rc={r.returncode} {tail[0]}")
    ids = line[4:]
    return hashlib.sha256(ids.encode()).hexdigest()[:12], len(ids.split())


def main():
    files = sorted(glob.glob(PROMPTS))
    if not files:
        print(f"ab_encoder_ids: no prompts at {PROMPTS}", file=sys.stderr)
        return 3
    bad = 0
    total = 0
    for f in files:
        # bytes, then decode: a text-mode read would rewrite CRLF and hide exactly the bug this compares against
        text = open(f, "rb").read().decode("utf-8")
        try:
            got = {be: ids_for(text, be) for be in ("c11", "hf", "check")}
        except RuntimeError as e:
            print(f"{os.path.basename(f):12s} FAILED {e}")
            bad += 1
            continue
        same = got["c11"][0] == got["hf"][0] == got["check"][0]
        total += got["c11"][1]
        print(f"{os.path.basename(f):12s} {got['c11'][1]:4d} ids  c11={got['c11'][0]} hf={got['hf'][0]}  "
              f"{'IDENTICAL' if same else 'DIVERGENT'}")
        bad += 0 if same else 1
    print(f"AB ENCODER IDS: {'PASS' if bad == 0 else f'FAIL ({bad})'}  {len(files)} prompts, {total} ids")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
