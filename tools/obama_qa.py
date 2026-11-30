#!/usr/bin/env python3
"""obama_qa.py -- grade a directory of takes before any of them reach the edit.

    python tools/obama_qa.py --takes build/obama/takes_eng --plan build/obama/SCENES_LOCAL.json

For every take it writes <takes>/qa/<id>_sheet.png (six evenly spaced frames) and a JSON line
with the numbers the numbers can catch: duration against the slot, real motion (mean absolute
frame difference at 6 fps -- a still scores ~0), and the per-take colour spread.

What numbers cannot catch is a take that is *moving and bright and complete nonsense* -- the
2026-11-29 kaleidoscope failure passed every statistic (latent rms healthy, motion present).
That is why the sheets exist: they get looked at, per take, before assembly.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys


def run(cmd):
    return subprocess.run(cmd, capture_output=True, text=True)


def detect_break(path, tail_from=0.5, k=3.0):
    """Find where a take stops being a shot.

    Measured 2026-11-29: anchored T=37 takes hold identity and motion for 70-85% then break into
    banded slabs / kaleidoscope for the last frames, at every seed. The break is a *content* event,
    so it shows up as a large frame-to-frame difference spike, far above the take's own median.
    Returns (frame_index or None, jump, median).
    """
    r = run(["ffmpeg", "-v", "error", "-i", path, "-vf",
             "scale=96:-2,tblend=all_mode=difference,signalstats,"
             "metadata=print:key=lavfi.signalstats.YAVG:file=-", "-f", "null", "-"])
    vals = [float(m) for m in re.findall(r"YAVG=([0-9.]+)", r.stdout)]
    if len(vals) < 8:
        return None, 0.0, 0.0
    n = len(vals)
    med = sorted(vals)[n // 2]
    start = int(n * (1.0 - tail_from))
    best_i, best_v = None, 0.0
    for i in range(start, n):
        if vals[i] > best_v:
            best_i, best_v = i, vals[i]
    if best_v > max(k * med, med + 1.0):
        # the frame after the jump is the first bad one; keep one frame of margin
        return max(1, best_i - 1), best_v, med
    return None, best_v, med


def probe(path):
    r = run(["ffprobe", "-v", "error", "-show_entries",
             "format=duration:stream=codec_type,codec_name,width,height,nb_frames,avg_frame_rate",
             "-of", "json", path])
    return json.loads(r.stdout or "{}")


def motion_and_colour(path):
    """mean/max frame-difference and mean saturation, at 6 fps, downscaled."""
    r = run(["ffmpeg", "-v", "error", "-i", path, "-vf",
             "fps=6,scale=160:-2,tblend=all_mode=difference,signalstats,"
             "metadata=print:key=lavfi.signalstats.YAVG:file=-", "-f", "null", "-"])
    vals = [float(m) for m in re.findall(r"YAVG=([0-9.]+)", r.stdout)]
    diff = (sum(vals) / len(vals), max(vals)) if vals else (0.0, 0.0)
    r2 = run(["ffmpeg", "-v", "error", "-i", path, "-vf",
              "fps=1,scale=160:-2,signalstats,"
              "metadata=print:key=lavfi.signalstats.SATAVG:file=-", "-f", "null", "-"])
    sat = [float(m) for m in re.findall(r"SATAVG=([0-9.]+)", r2.stdout)]
    return diff, (sum(sat) / len(sat) if sat else 0.0)


def sheet(path, out, n=6):
    p = probe(path)
    v = next((s for s in p.get("streams", []) if s["codec_type"] == "video"), {})
    frames = int(v.get("nb_frames") or 0)
    w, h = int(v.get("width") or 256), int(v.get("height") or 448)
    tw = 200
    th = max(1, int(round(h * tw / max(1, w))))
    if frames <= 0:
        return None
    picks = [round(i * (frames - 1) / max(1, n - 1)) for i in range(n)]
    sel = "+".join(f"eq(n\\,{i})" for i in picks)
    r = run(["ffmpeg", "-y", "-v", "error", "-i", path, "-vf",
             f"select='{sel}',scale={tw}:{th},tile={n}x1", "-frames:v", "1", out])
    return out if r.returncode == 0 and os.path.exists(out) else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--takes", required=True)
    ap.add_argument("--plan", default=None)
    ap.add_argument("--min-motion", type=float, default=0.6)
    a = ap.parse_args()

    slots = {}
    if a.plan:
        plan = json.load(open(a.plan, encoding="utf-8"))
        slots = {s["id"]: s["t_out"] - s["t_in"] for s in plan["scenes"]}

    qa_dir = os.path.join(a.takes, "qa")
    os.makedirs(qa_dir, exist_ok=True)
    rows, bad = [], []
    for f in sorted(os.listdir(a.takes)):
        if not f.endswith(".mp4") or "_video" in f or "burn" in f:
            continue
        sid = os.path.splitext(f)[0]
        path = os.path.join(a.takes, f)
        p = probe(path)
        v = next((s for s in p.get("streams", []) if s["codec_type"] == "video"), {})
        au = next((s for s in p.get("streams", []) if s["codec_type"] == "audio"), None)
        (mean_d, max_d), sat = motion_and_colour(path)
        brk, jump, med = detect_break(path)
        sh = sheet(path, os.path.join(qa_dir, sid + "_sheet.png"))
        dur = float(p.get("format", {}).get("duration", 0.0))
        row = {"id": sid, "duration": round(dur, 3), "frames": v.get("nb_frames"),
               "size": f"{v.get('width')}x{v.get('height')}", "fps": v.get("avg_frame_rate"),
               "audio": bool(au), "motion_mean": round(mean_d, 2), "motion_max": round(max_d, 2),
               "sat_mean": round(sat, 1), "break_frame": brk,
               "break_jump": round(jump, 2), "diff_median": round(med, 2), "sheet": sh}
        if brk is not None:
            row["safe_frames"] = brk
            row["safe_seconds"] = round(brk / 24.0, 3)
            row["flag"] = f"breaks at frame {brk} ({brk / 24.0:.2f}s)"
        if slots.get(sid):
            row["slot"] = round(slots[sid], 3)
            if abs(dur - slots[sid]) > 0.25:
                row["flag"] = f"duration {dur:.2f}s vs slot {slots[sid]:.2f}s"
        if mean_d < a.min_motion:
            row["flag"] = (row.get("flag", "") + f" low motion {mean_d:.2f}").strip()
        if not au:
            row["flag"] = (row.get("flag", "") + " no audio").strip()
        rows.append(row)
        if row.get("flag"):
            bad.append(sid)

    with open(os.path.join(qa_dir, "QA.json"), "w", encoding="utf-8") as fh:
        json.dump(rows, fh, indent=1)
    print(f"{'id':6} {'dur':>7} {'frames':>7} {'size':>10} {'motion':>8} {'sat':>6}  flag")
    for r in rows:
        print(f"{r['id']:6} {r['duration']:7.3f} {str(r['frames']):>7} {r['size']:>10} "
              f"{r['motion_mean']:8.2f} {r['sat_mean']:6.1f}  {r.get('flag', '')}")
    print(f"\n{len(rows)} takes, {len(bad)} flagged: {bad}")
    print(f"sheets -> {qa_dir}")
    print("NEXT: look at every sheet. Numbers pass kaleidoscopes.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
