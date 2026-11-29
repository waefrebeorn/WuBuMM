#!/usr/bin/env python3
"""mv_shots.py — cut the picture on the words.

Six 10-second stills was the v1-v3 compromise. The song's timing authority is the word grid, so the
picture should change when a word lands: every word start becomes a cut, and consecutive shots alternate
through framings so the edit breathes instead of holding.

Emits a TSV (start_s, dur_s, image, crop, inset_h, zoom_expr) for mv_shots.sh to render. No ffmpeg here --
this module only decides the edit, which keeps the timing logic testable on its own.

Usage:
  python tools/mv_shots.py --grid build/obama/SONG_WORDS_PHRASED_CTC.json --out build/obama/shots.tsv
"""
from __future__ import annotations

import argparse
import json

# framing table: crop is x:y:w:h into the source still, chosen so no meme caption text is ever in frame
VARIANTS = [
    ("img_0b43e3d50348.jpg", "800:400:0:150", 1500, "in"),
    ("img_f4f6705cb2ad.jpg", "800:300:0:30", 1300, "in"),
    ("img_caa1b63171e3.jpg", "1280:300:0:60", 1300, "out"),
    ("img_0b43e3d50348.jpg", "700:350:0:170", 1500, "out"),
    ("img_f4f6705cb2ad.jpg", "700:260:0:60", 1300, "in"),
    ("img_92bd9e570ec8.jpg", "520:380:0:140", 1000, "out"),
    ("img_caa1b63171e3.jpg", "1100:260:90:70", 1200, "in"),
    ("img_0b43e3d50348.jpg", "600:300:100:200", 1400, "out"),
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--end", type=float, default=59.906)
    ap.add_argument("--min-shot", type=float, default=0.45)
    a = ap.parse_args()

    words = json.load(open(a.grid, encoding="utf-8"))["words_out"]
    cuts = [0.0]
    for o in words:
        st = o["start"]
        if st is not None and st - cuts[-1] >= a.min_shot:
            cuts.append(st)
    cuts.append(a.end)

    rows = []
    for i in range(len(cuts) - 1):
        st, en = cuts[i], cuts[i + 1]
        img, crop, inset, direction = VARIANTS[i % len(VARIANTS)]
        n = max(4, int(round((en - st) * a.fps)))
        frames = n
        if direction == "in":
            z = "min(zoom+%.6f,1.25)" % (0.25 / max(1, frames))
        else:
            z = "if(lte(zoom,1.0),1.2,max(1.001,zoom-%.6f))" % (0.2 / max(1, frames))
        rows.append(f"{st:.3f}\t{en - st:.3f}\t{img}\t{crop}\t{inset}\t{z}\t{frames}")

    open(a.out, "w", encoding="utf-8").write("\n".join(rows) + "\n")
    print(f"wrote {a.out}: {len(rows)} shots, shortest {min(float(r.split(chr(9))[1]) for r in rows):.2f}s "
          f"longest {max(float(r.split(chr(9))[1]) for r in rows):.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
