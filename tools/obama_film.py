#!/usr/bin/env python3
"""obama_film.py -- takes + song + word grid -> delivered music video, with a gate table.

    python tools/obama_film.py --plan build/obama/SCENES_LOCAL.json \
        --takes build/obama/takes_eng --song build/obama/track_master.m4a \
        --grid build/obama/SONG_WORDS_FINAL.json --lyric build/obama/lyric.txt \
        --out build/obama/obama_engine_v1.mp4

Three stages, each owned by the tool that already does it:
  1. tools/slopcannon_assemble.py  -- takes -> slot-warped bed -> song master muxed (no captions)
  2. tools/mv_type.py              -- the word grid -> ASS (one event per word + phrase caption)
  3. ffmpeg subtitles burn         -- captions into the picture, then a re-read of the delivery

The gate is read off the FILE, not off the intent: duration against the song, frame rate, stream
layout, and a caption-collision check (two big-word events overlapping in time is the defect that
put garbled text on screen in v8).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
PY = sys.executable


def run(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, **kw)


def probe(path):
    r = run(["ffprobe", "-v", "error", "-show_entries",
             "format=duration,size:stream=codec_type,codec_name,width,height,"
             "avg_frame_rate,sample_rate,channels", "-of", "json", path])
    return json.loads(r.stdout or "{}")


def caption_collisions(ass_path):
    """Two Word-style events overlapping in time is a bug, not a style."""
    ev = []
    for line in open(ass_path, encoding="utf-8"):
        m = re.match(r"Dialogue:\s*\d+,(\d+):(\d+):(\d+(?:\.\d+)?),"
                     r"(\d+):(\d+):(\d+(?:\.\d+)?),(\w+),", line)
        if m:
            g = m.groups()
            st = int(g[0]) * 3600 + int(g[1]) * 60 + float(g[2])
            en = int(g[3]) * 3600 + int(g[4]) * 60 + float(g[5])
            ev.append((st, en, g[6]))
    ev.sort()
    words = [e for e in ev if e[2] == "Word"]
    clash = [(a, b) for a, b in zip(words, words[1:]) if b[0] < a[1] - 1e-6]
    return len(ev), len(words), clash


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    ap.add_argument("--takes", required=True)
    ap.add_argument("--song", required=True)
    ap.add_argument("--grid", required=True)
    ap.add_argument("--lyric", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--w", type=int, default=720)
    ap.add_argument("--h", type=int, default=1280)
    ap.add_argument("--crf", type=int, default=18)
    ap.add_argument("--no-captions", action="store_true")
    ap.add_argument("--trim", type=float, default=0.0,
                    help="use only the first N seconds of each take before the slot warp")
    a = ap.parse_args()

    base = os.path.splitext(a.out)[0]
    silent = base + "_nocap.mp4"
    ass = base + ".ass"
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)

    r = run([PY, os.path.join(HERE, "slopcannon_assemble.py"), "--plan", a.plan,
             "--takes", a.takes, "--song", a.song, "--out", silent,
             "--w", str(a.w), "--h", str(a.h), "--crf", str(a.crf),
             "--trim", str(a.trim)], cwd=REPO)
    print(r.stdout.strip()[-2500:])
    if r.returncode != 0:
        print("ASSEMBLE FAILED\n" + r.stderr[-1500:])
        return r.returncode

    song_dur = float(probe(a.song)["format"]["duration"])
    if a.no_captions:
        os.replace(silent, a.out)
    else:
        r = run([PY, os.path.join(HERE, "mv_type.py"), "--grid", a.grid,
                 "--lyric", a.lyric, "--out", ass, "--end", f"{song_dur:.3f}"], cwd=REPO)
        print(r.stdout.strip())
        if r.returncode != 0:
            print("TYPING FAILED\n" + r.stderr[-1200:])
            return r.returncode
        # libass filter options are colon-separated: a Windows drive colon inside fontsdir parses
        # as a new option ("No option name near '/Windows/Fonts'"), and escaping it does not
        # survive argv. Omitting fontsdir is correct here -- libass resolves system fonts, and the
        # burn was verified to render the Impact style without it.
        ass_arg = os.path.relpath(ass, REPO).replace("\\", "/")
        vf = f"subtitles={ass_arg}"
        r = run(["ffmpeg", "-y", "-v", "error", "-i", silent, "-vf", vf,
                 "-c:v", "libx264", "-preset", "medium", "-crf", str(a.crf),
                 "-pix_fmt", "yuv420p", "-c:a", "copy", "-movflags", "+faststart", a.out])
        if r.returncode != 0:
            print("BURN FAILED\n" + r.stderr[-1500:])
            return r.returncode
        os.remove(silent)

    p = probe(a.out)
    v = next((s for s in p["streams"] if s["codec_type"] == "video"), {})
    au = next((s for s in p["streams"] if s["codec_type"] == "audio"), {})
    dur = float(p["format"]["duration"])

    print("\n== DELIVERED")
    print(f"  file      {a.out}  {os.path.getsize(a.out) / 1e6:.1f} MB")
    print(f"  duration  {dur:.3f}s   song {song_dur:.3f}s   delta {dur - song_dur:+.3f}s")
    print(f"  video     {v.get('width')}x{v.get('height')} {v.get('codec_name')} {v.get('avg_frame_rate')}")
    print(f"  audio     {au.get('codec_name')} {au.get('sample_rate')} Hz {au.get('channels')} ch")
    if not a.no_captions and os.path.exists(ass):
        n_ev, n_words, clash = caption_collisions(ass)
        print(f"  captions  {n_words} word events / {n_ev} total   collisions {len(clash)}")
        if clash:
            print("  CAPTION COLLISIONS (fix before delivery):", clash[:5])
    print("\n  gate: duration must match the song to within one frame (0.042 s), "
          "and caption collisions must be 0.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
