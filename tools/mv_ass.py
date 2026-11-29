#!/usr/bin/env python3
"""mv_ass.py — karaoke subtitle track from a measured word grid.

SlopCannon law: the song is the timing authority, so the words are cut to the grid, never the reverse.
Each lyric phrase becomes one Dialogue line whose words carry ASS karaoke tags (\\k, centiseconds), which
makes the highlight advance word-by-word on the singer's actual onsets.

Words are taken from the CTC grid (source == "ctc_phrase"); gaps between words become \\k on a space so
nothing drifts.

Usage:
  python tools/mv_ass.py --grid build/obama/SONG_WORDS_PHRASED_CTC.json --lyric build/obama/lyric.txt \
     --out build/obama/obama_maxxing.ass --end 59.906
"""
from __future__ import annotations

import argparse
import json
import re
import sys

HDR = """[Script Info]
ScriptType: v4.00+
PlayResX: 720
PlayResY: 1280
WrapStyle: 0
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Word,Impact,96,&H00FFFFFF,&H0000E6FF,&H00000000,&H80000000,-1,0,0,0,100,100,1,0,1,7,3,2,40,40,240,1
Style: Card,Impact,128,&H00FFFFFF,&H00FFFFFF,&H00000000,&H80000000,-1,0,0,0,100,100,2,0,1,9,4,5,30,30,30,1
Style: Sub,Impact,44,&H00D9FFFF,&H00D9FFFF,&H00000000,&H80000000,-1,0,0,0,100,100,1,0,1,4,2,2,40,40,120,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""


def ts(t: float) -> str:
    h = int(t // 3600)
    m = int((t % 3600) // 60)
    s = t % 60
    return f"{h}:{m:02d}:{s:05.2f}"


def cs(d: float) -> int:
    return max(0, int(round(d * 100)))


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", required=True)
    ap.add_argument("--lyric", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--end", type=float, default=59.906)
    a = ap.parse_args(argv)

    g = json.load(open(a.grid, encoding="utf-8"))
    words = g["words_out"]
    text = re.sub(r"\[[^\]]*\]", " ", open(a.lyric, encoding="utf-8").read())
    phrases = [p for p in re.split(r"(?<=[.!?])\s+", text.strip()) if p.strip()]

    lines = [HDR]
    lines.append(f"Dialogue: 0,{ts(0.35)},{ts(3.2)},Card,,0,0,0,,{{\\fad(200,250)}}OBAMA MAXXING")
    lines.append(f"Dialogue: 0,{ts(3.3)},{ts(6.6)},Sub,,0,0,0,,{{\\fad(200,250)}}the search begins")
    lines.append(f"Dialogue: 0,{ts(6.8)},{ts(13.2)},Sub,,0,0,0,,{{\\fad(300,300)}}where did he go")

    wi = 0
    for ph in phrases:
        n = len([w for w in re.findall(r"[A-Za-z']+", ph)])
        chunk = words[wi:wi + n]
        wi += n
        if not chunk:
            continue
        start = chunk[0]["start"]
        end = chunk[-1]["end"]
        parts, prev = [], start
        for k, o in enumerate(chunk):
            gap = o["start"] - prev
            if gap > 0.02:
                parts.append(f"{{\\k{cs(gap)}}} ")
            dur = chunk[k + 1]["start"] - o["start"] if k + 1 < len(chunk) else max(0.12, o["end"] - o["start"])
            parts.append(f"{{\\k{cs(dur)}}}{o['w']}")
            prev = o["start"] + dur
        body = "\\N".join([""]) if False else "".join(parts)
        lines.append(f"Dialogue: 1,{ts(start)},{ts(end + 0.25)},Word,,0,0,0,,{body}")

    lines.append(f"Dialogue: 0,{ts(a.end - 5.2)},{ts(a.end - 0.1)},Card,,0,0,0,,{{\\fad(400,600)\\fs110}}FOUND")
    open(a.out, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print(f"wrote {a.out}: {len(phrases)} phrase lines, {len(words)} words, karaoke from {words[0]['start']:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
