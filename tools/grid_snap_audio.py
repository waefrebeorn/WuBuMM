#!/usr/bin/env python3
"""grid_snap_audio.py — a word may not start while nothing is audible.

Measured on the phrase-windowed grid: 9 of 59 word starts (15%) landed where the vocal stem is below
-60 dB, i.e. a word appeared on screen during silence. CTC spreads tokens when the evidence is weak, and
it has no notion of "the singer is not making a sound here".

This post-pass moves any start that lands in a valley forward to the next frame whose level crosses the
audible threshold, keeps starts monotonic, and recomputes ends. It never moves a word backwards past the
previous word, and it reports how many words it touched so the change is auditable.

Usage:
  python tools/grid_snap_audio.py --grid build/obama/SONG_WORDS_PHRASED_CTC.json \
      --audio build/obama/analysis/vocals_16k.wav --out build/obama/SONG_WORDS_FINAL.json
"""
from __future__ import annotations

import argparse
import json
import wave

import numpy as np

HOP_S = 0.02


def levels(path: str) -> np.ndarray:
    w = wave.open(path)
    n = w.getnframes()
    sr = w.getframerate()
    x = np.frombuffer(w.readframes(n), dtype=np.int16).astype(np.float32) / 32768.0
    hop = max(1, int(HOP_S * sr))
    m = len(x) // hop
    return 20 * np.log10(np.sqrt((x[:m * hop].reshape(m, hop) ** 2).mean(1) + 1e-12) + 1e-9)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", required=True)
    ap.add_argument("--audio", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--threshold", type=float, default=-45.0, help="dB level that counts as audible")
    ap.add_argument("--reach", type=float, default=0.60, help="how far forward a start may be pushed")
    a = ap.parse_args()

    db = levels(a.audio)
    g = json.load(open(a.grid, encoding="utf-8"))
    words = g["words_out"]

    moved = 0
    prev = -1.0
    for o in words:
        s = o["start"]
        if s is None:
            continue
        i = min(len(db) - 1, max(0, int(round(s / HOP_S))))
        if db[i] < a.threshold:
            lim = int((s + a.reach) / HOP_S)
            j = i
            while j < min(lim, len(db) - 1) and db[j] < a.threshold:
                j += 1
            ns = j * HOP_S
            if ns > s and ns <= s + a.reach and ns > prev + 0.05:
                o["start"] = round(ns, 3)
                o["start_moved_s"] = round(ns - s, 3)
                moved += 1
        o["start"] = max(o["start"], round(prev + 0.05, 3))
        prev = o["start"]

    for i in range(len(words) - 1):
        words[i]["end"] = words[i + 1]["start"]
    words[-1]["end"] = round(max(words[-1]["start"] + 0.3, min(words[-1]["end"] or 0, words[-1]["start"] + 1.2)), 3)

    starts = [o["start"] for o in words if o["start"] is not None]
    lv = np.array([db[min(len(db) - 1, max(0, int(round(s / HOP_S))))] for s in starts])
    d = np.array([o["end"] - o["start"] for o in words if o["end"] is not None])
    print(f"moved {moved}/{len(starts)} starts onto audible frames")
    print(f"in-silence(<-60dB) {(lv < -60).mean() * 100:.0f}%   (<-45dB) {(lv < a.threshold).mean() * 100:.0f}%")
    print(f"dur mean {d.mean():.3f}s spread {d.std():.3f}s non-positive {(d <= 0).sum()}")

    g["snapped_audio"] = {"moved": moved, "threshold_db": a.threshold, "reach_s": a.reach,
                          "in_silence_pct": round(float((lv < -60).mean() * 100), 1)}
    g["words_out"] = words
    json.dump(g, open(a.out, "w", encoding="utf-8"), indent=1)
    print("wrote", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
