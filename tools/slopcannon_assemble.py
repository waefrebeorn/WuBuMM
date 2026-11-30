#!/usr/bin/env python3
"""slopcannon_assemble.py — takes -> master. The song is the only audio that ships.

Per the engine doctrine: the picture is warped to the song, never the other way round, and
generated take audio is dropped (it is a by-product of H3 generating picture and sound
together, not a soundtrack).

What this stage does
  1. probes every take (duration, frames, motion) so a still can never pass as a take
  2. time-warps each take onto its slot: uniform per-slot factor, cap 0.5x playback
     (never slower than 2x slow), trims the head if the slot is shorter than the take
  3. concats to a bed at 24 fps, upscales to the delivery size
  4. muxes the untouched song as AAC 48k stereo, faststart
  5. re-reads the delivered file and prints the gate table (codec, crf SEI, fps, duration)

Usage:
  python tools/slopcannon_assemble.py --plan build/obama/SCENES_LOCAL.json \
      --takes build/obama/takes --song build/obama/track_master.m4a --out build/obama/obama_local_v1.mp4
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile

FPS = 24
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, **kw)


def probe(path):
    r = run(["ffprobe", "-v", "error", "-show_entries",
             "format=duration:stream=codec_type,codec_name,width,height,nb_frames,"
             "avg_frame_rate,sample_rate,channels",
             "-of", "json", path])
    return json.loads(r.stdout or "{}")


def motion(path):
    """Mean absolute frame difference at 6 fps: a still take scores ~0, a moving one does not."""
    r = run(["ffmpeg", "-v", "error", "-i", path, "-vf",
             "fps=6,scale=160:-2,tblend=all_mode=difference,signalstats,"
             "metadata=print:key=lavfi.signalstats.YAVG:file=-", "-f", "null", "-"])
    vals = [float(m) for m in re.findall(r"YAVG=([0-9.]+)", r.stdout)]
    if not vals:
        return 0.0, 0.0
    return sum(vals) / len(vals), max(vals)


def take_len(path):
    p = probe(path)
    for s in p.get("streams", []):
        if s.get("codec_type") == "video" and s.get("nb_frames"):
            return int(s["nb_frames"]) / FPS
    return float(p.get("format", {}).get("duration", 0.0))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    ap.add_argument("--takes", required=True)
    ap.add_argument("--song", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--w", type=int, default=1080)
    ap.add_argument("--h", type=int, default=1920)
    ap.add_argument("--crf", type=int, default=18)
    ap.add_argument("--max-slow", type=float, default=2.0, help="never slow past this factor")
    ap.add_argument("--trim", type=float, default=0.0,
                    help="use only the first N seconds of every take. Measured 2026-11-29: "
                         "anchored T=37 takes hold for 70-85%% then break, so 4.2 s of a 5.17 s "
                         "take is the honest usable length and the slot warp then fills the slot.")
    a = ap.parse_args()

    plan = json.load(open(a.plan, encoding="utf-8"))
    tmp = tempfile.mkdtemp(prefix="scasm_")
    rows, missing, stills = [], [], []
    still_fills = []

    def still_segment(sc, slot, dst):
        """Fallback when a scene has no usable take: hold the scene's own reference still for the
        slot, with a slow push so it is not a dead card on screen.

        Why: the song is a fixed 59.906 s. Before this, a missing take simply shortened the film
        (7 of 12 scenes delivered 35 s), so a partial batch produced a film that could not be
        delivered at all. Now the timeline is always the song and the report says exactly which
        slots are stills instead of motion."""
        ref = sc.get("ref")
        if not ref:
            return None
        png = os.path.join(REPO, "build", "obama", "refs", ref + ".png")
        if not os.path.exists(png):
            return None
        frames = max(2, round(slot * FPS))
        vf = (f"zoompan=z='min(1+{0.12/frames:.6f}*on,1.12)'"
              f":x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d={frames}:s={a.w}x{a.h}:fps={FPS},"
              f"setsar=1")
        r = run(["ffmpeg", "-y", "-v", "error", "-loop", "1", "-i", png,
                 "-vf", vf, "-frames:v", str(frames), "-t", f"{slot:.3f}",
                 "-c:v", "libx264", "-preset", "veryfast", "-crf", str(a.crf),
                 "-pix_fmt", "yuv420p", dst])
        return dst if r.returncode == 0 and os.path.exists(dst) else None

    for sc in plan["scenes"]:
        src = os.path.join(a.takes, sc["id"] + ".mp4")
        slot = sc["t_out"] - sc["t_in"]
        if not os.path.exists(src):
            seg = still_segment(sc, slot, os.path.join(tmp, sc["id"] + ".mp4"))
            if seg:
                still_fills.append(sc["id"])
                rows.append((sc["id"], seg, 0.0, round(slot, 3), 0.0, 0.0, 0.0))
            else:
                missing.append(sc["id"])
            continue
        tl = take_len(src)
        usable = min(tl, a.trim) if a.trim > 0 else tl
        mean_d, max_d = motion(src)
        if mean_d < 0.6:
            stills.append((sc["id"], round(mean_d, 3)))
        # warp: fit the take's usable length onto the slot, capped at max_slow
        speed = max(usable / slot, 1.0 / a.max_slow) if slot > 0 else 1.0
        want = round(slot * FPS)
        seg = os.path.join(tmp, sc["id"] + ".mp4")
        vf = (f"setpts={1.0/speed:.6f}*PTS,fps={FPS},"
              f"scale={a.w}:{a.h}:force_original_aspect_ratio=increase,crop={a.w}:{a.h},setsar=1")
        cmd = ["ffmpeg", "-y", "-v", "error"]
        if a.trim > 0:
            cmd += ["-t", f"{usable:.3f}"]
        cmd += ["-i", src, "-an", "-vf", vf,
                "-frames:v", str(want), "-c:v", "libx264", "-preset", "veryfast",
                "-crf", str(a.crf), "-pix_fmt", "yuv420p", seg]
        r = run(cmd)
        if r.returncode != 0 or not os.path.exists(seg):
            print(f"SEG FAIL {sc['id']}: {r.stderr[:300]}")
            missing.append(sc["id"])
            continue
        rows.append((sc["id"], seg, round(tl, 3), round(slot, 3), round(speed, 3),
                     round(mean_d, 2), round(max_d, 2)))

    if not rows:
        print("nothing to assemble")
        return 2

    lst = os.path.join(tmp, "list.txt")
    with open(lst, "w", encoding="utf-8") as f:
        for _, seg, *_ in rows:
            f.write(f"file '{seg}'\n")
    bed = os.path.join(tmp, "bed.mp4")
    r = run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", lst,
             "-c", "copy", bed])
    if r.returncode != 0:
        print("CONCAT FAIL", r.stderr[:400])
        return 3

    r = run(["ffmpeg", "-y", "-v", "error", "-i", bed, "-i", a.song,
             "-map", "0:v:0", "-map", "1:a:0", "-c:v", "libx264", "-preset", "medium",
             "-crf", str(a.crf), "-pix_fmt", "yuv420p", "-r", str(FPS),
             "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2",
             "-movflags", "+faststart", "-shortest", a.out])
    if r.returncode != 0:
        print("MUX FAIL", r.stderr[:600])
        return 4

    # ---- gate table, read off the delivered file ----
    p = probe(a.out)
    v = next((s for s in p["streams"] if s["codec_type"] == "video"), {})
    au = next((s for s in p["streams"] if s["codec_type"] == "audio"), {})
    # The x264 SEI line only appears at -v verbose on some builds; when it is absent, say what we
    # actually asked the encoder for instead of printing NOT FOUND, which reads like a failed encode.
    sei = run(["ffmpeg", "-v", "verbose", "-i", a.out, "-f", "null", "-"]).stderr
    m = re.search(r"crf=([0-9.]+)", sei)
    crf_txt = m.group(1) if m else f"{a.crf} (requested; SEI header not present)"
    print("\n== TAKE TABLE")
    for sid, _, tl, slot, speed, md, xd in rows:
        kind = "STILL-FILL" if sid in still_fills else "take"
        print(f"  {sid}  {kind:10s} take {tl:5.3f}s -> slot {slot:5.3f}s  speed {speed:4.2f}x  motion mean {md:5.2f} max {xd:5.2f}")
    if stills:
        print(f"  STILL-LOOKING TAKES (fail G-motion): {stills}")
    if still_fills:
        print(f"  STILL-FILLED SLOTS (no usable take, timeline held): {still_fills}")
    if missing:
        print(f"  MISSING TAKES (no take and no reference still): {missing}")
    print("\n== DELIVERED")
    print(f"  file      {a.out}  {os.path.getsize(a.out)/1e6:.1f} MB")
    print(f"  duration  {float(p['format']['duration']):.3f}s")
    print(f"  video     {v.get('width')}x{v.get('height')} {v.get('codec_name', v.get('codec_tag_string',''))} {v.get('avg_frame_rate')}")
    print(f"  audio     {au.get('codec_name')} {au.get('sample_rate')} Hz {au.get('channels')} ch")
    print(f"  x264      crf={crf_txt}")
    print(f"  segments  {len(rows)}/{len(plan['scenes'])}")
    print(f"\n  tmp: {tmp}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
