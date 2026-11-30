#!/usr/bin/env python3
"""mv_type.py — kinetic typography for the MV: one Dialogue event per word.

Supersedes the karaoke-per-phrase builder in mv_ass.py, for two measured reasons (seen on a rendered
frame sheet, not guessed):
  * a phrase line at 96 px overflows a 720 px frame and clips mid-word ("findObamaandbringO");
  * ASS \\k runs glued consecutive words together with no visible space ("gethimoutofhisObama").
One event per word cannot overflow and cannot lose a space. The full phrase rides underneath in a small
caption so meaning survives while the big word punches on the singer's onset.

Usage:
  python tools/mv_type.py --grid build/obama/SONG_WORDS_PHRASED_CTC.json --lyric build/obama/lyric.txt \
      --out build/obama/obama_maxxing.ass --end 59.906
"""
from __future__ import annotations

import argparse
import json
import re

HDR = """[Script Info]
ScriptType: v4.00+
PlayResX: 720
PlayResY: 1280
WrapStyle: 0
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Word,Impact,132,&H00FFFFFF,&H00D9FFFF,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,9,5,5,30,30,0,1
Style: Card,Impact,110,&H00FFFFFF,&H00FFFFFF,&H00000000,&H80000000,-1,0,0,0,100,100,2,0,1,9,5,5,30,30,0,1
Style: Sub,Impact,38,&H0055E6FF,&H0055E6FF,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,3,2,2,40,40,86,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""


def ts(t: float) -> str:
    t = max(0.0, t)
    return f"{int(t // 3600)}:{int((t % 3600) // 60):02d}:{t % 60:05.2f}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", required=True)
    ap.add_argument("--lyric", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--end", type=float, default=59.906)
    a = ap.parse_args()

    g = json.load(open(a.grid, encoding="utf-8"))
    words = g["words_out"]
    text = re.sub(r"\[[^\]]*\]", " ", open(a.lyric, encoding="utf-8").read())
    phrases = [p.strip() for p in re.split(r"(?<=[.!?])\s+", text) if p.strip()]

    out = [HDR]
    out.append(f"Dialogue: 0,{ts(0.30)},{ts(3.10)},Card,,0,0,0,,{{\\fad(180,220)}}OBAMA\\NMAXXING")
    out.append(f"Dialogue: 0,{ts(3.20)},{ts(6.40)},Sub,,0,0,0,,{{\\fad(200,250)}}THE SEARCH BEGINS")
    out.append(f"Dialogue: 0,{ts(6.60)},{ts(13.40)},Sub,,0,0,0,,{{\\fad(300,300)}}WHERE DID HE GO")

    wi = 0
    for ph in phrases:
        n = len(re.findall(r"[A-Za-z']+", ph))
        chunk = words[wi:wi + n]
        wi += n
        if not chunk:
            continue
        cap = re.sub(r"[^A-Za-z' ]", "", ph).strip().upper()
        # A caption may never run into the next phrase: two captions were on screen at once at 23.3 s
        # ("WHY DID OBAMA GO" under "WE NEED TO GET HIM OUT OF HIS OBAMA HIDING HOLE").
        nxt = words[wi]["start"] if wi < len(words) else a.end
        cap_end = min(chunk[-1]["end"] + 0.15, nxt - 0.02, a.end - 1.7)
        out.append(f"Dialogue: 0,{ts(chunk[0]['start'])},{ts(cap_end)},Sub,,0,0,0,,{cap}")
        for k, o in enumerate(chunk):
            st = o["start"]
            has_next = k + 1 < len(chunk)
            # A word may never overlap the next one. The old line forced a 0.12 s minimum
            # duration and then extended past the next word's onset, which is exactly how two
            # big words ended up on screen at once (measured 50.14/50.24 and 55.62/55.72).
            if has_next:
                en = min(chunk[k + 1]["start"], max(o["end"], st + 0.12))
                en = max(en, st + 0.02)
                en = min(en, chunk[k + 1]["start"] - 0.001)
            else:
                en = max(o["end"], st + 0.12)
            out.append(f"Dialogue: 1,{ts(st)},{ts(en)},Word,,0,0,0,,{{\\fscx112\\fscy112\\t(0,80,\\fscx100\\fscy100)}}{o['w'].upper()}")

    # the end card used to start at end-5.0 and collided with the final word event (measured: "FOUND"
    # and the last word on screen together at 55 s). Start it after the last word has finished.
    last_end = max((o["end"] or 0) for o in words)
    out.append(f"Dialogue: 0,{ts(min(last_end + 0.05, a.end - 1.2))},{ts(a.end - 0.10)},Card,,0,0,0,,{{\\fad(250,400)\\fs150}}FOUND")
    open(a.out, "w", encoding="utf-8", newline="\r\n").write("\n".join(out) + "\n")
    print(f"wrote {a.out}: {len(words)} word events, {len(phrases)} phrase captions")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
