#!/usr/bin/env python3
"""ts_decode.py — what does the *singing-trained* model hear, window by window?

Whisper loops on this vocal (measured: "We need Obama back" x45 with condition_on_previous_text=False
and a 0.0-0.6 temperature ladder), because it is a language model guessing at heavily doubled vocals.
The Tune Studio aligner is a CTC acoustic model fine-tuned on sung lyrics and has no language prior to
fall into, so its greedy decode is a better witness for what is actually being sung.

Usage:
  python tools/ts_decode.py --audio build/obama/voc_tail.wav --window 8 [--offset 22]
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ts_emissions as em      # noqa: E402
import ts_ctc as ctc           # noqa: E402

ID2CH = {4: "a", 20: "b", 23: "c", 16: "d", 6: "e", 27: "f", 17: "g", 18: "h", 5: "i", 25: "j",
         14: "k", 15: "l", 13: "m", 7: "n", 8: "o", 21: "p", 29: "q", 12: "r", 11: "s", 10: "t",
         9: "u", 24: "v", 22: "w", 30: "x", 19: "y", 26: "z", 28: "'"}


def decode_window(lp: np.ndarray, blank: int = 0, gap_frames: int = 10) -> str:
    best = lp.argmax(axis=1)
    out, prev, gap = [], -1, 0
    for k in best:
        if k == blank:
            gap += 1
            if gap >= gap_frames:
                if out and out[-1] != " ":
                    out.append(" ")
            continue
        gap = 0
        if k != prev:
            out.append(ID2CH.get(int(k), "?"))
        prev = k
    return "".join(out).strip()


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio", required=True)
    ap.add_argument("--model-dir", default="D:/models/tunestudio")
    ap.add_argument("--window", type=float, default=8.0)
    ap.add_argument("--offset", type=float, default=0.0, help="time of this file's 0.0 in the full song")
    a = ap.parse_args(argv)

    x = em.load_audio_16k(a.audio)
    step = int(a.window * 16000)
    for s in range(0, len(x), step):
        seg = x[s:s + step]
        if len(seg) < 16000:
            break
        lg, _ = em.run_windows(a.model_dir, seg, window_s=a.window, context_s=0.0)
        # decode the RAW 31 logits: add_star_column sets the star column to log-prob 0 (=prob 1),
        # so an argmax over the augmented matrix returns star for every frame -- measured, all '?'.
        lp = ctc.log_softmax(np.asarray(lg[0], dtype=np.float32))
        t0 = a.offset + s / 16000
        print(f"[{t0:6.2f}-{t0 + len(seg)/16000:6.2f}] {decode_window(lp)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
