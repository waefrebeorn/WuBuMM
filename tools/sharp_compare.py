"""sharp_compare.py — measure delivered-frame quality of two takes side by side.

usage: sharp_compare.py <a.mp4> <b.mp4> [outdir]

Deliberately dumb, deterministic metrics so "sharper" is a number and not an impression:
  sharp = mean |gradient| of luminance (per-pixel detail; soft/painterly output scores low)
  sat   = mean (max-min) per pixel (a washed-out decode loses saturation as well)
  p99   = 99th percentile of |gradient| (highlights the few crisp edges: eyes, strings, neon)
Frames are sampled evenly (12 per clip) and written as PNGs for visual inspection.
"""
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np


def probe(path):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=width,height,nb_frames", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True).stdout.strip()
    w, h, n = (int(v) for v in out.split(",")[:3])
    return w, h, n


def frames(path, count, outdir):
    x, y, n = probe(path)
    idx = [int(i * (n - 1) / max(count - 1, 1)) for i in range(count)]
    expr = "+".join(f"eq(n\\,{i})" for i in idx)
    outdir.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(path), "-vf",
                    f"select='{expr}'", "-vsync", "0", str(outdir / "f%02d.png")],
                   check=True)
    return x, y, sorted(outdir.glob("f*.png"))


def metrics(pngs):
    sharp, p99, sat, contrast = [], [], [], []
    for p in pngs:
        from PIL import Image
        im = np.asarray(Image.open(p).convert("RGB")).astype(np.float32)
        g = im.mean(2)
        gx = np.abs(np.diff(g, axis=1))
        gy = np.abs(np.diff(g, axis=0))
        grad = np.concatenate([gx.ravel(), gy.ravel()])
        sharp.append(grad.mean())
        p99.append(np.percentile(grad, 99))
        sat.append((im.max(2) - im.min(2)).mean())
        contrast.append(g.std())
    return (float(np.mean(sharp)), float(np.mean(p99)), float(np.mean(sat)),
            float(np.mean(contrast)))


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    base = Path(sys.argv[3]) if len(sys.argv) > 3 else Path("build/_look/cmp")
    for tag, path in (("A", sys.argv[1]), ("B", sys.argv[2])):
        w, h, n = probe(path)
        pngs = frames(path, 12, base / tag)[2]
        s, p, sa, c = metrics(pngs)
        print(f"{tag} {path}  {w}x{h} {n}f")
        print(f"   sharp {s:6.2f}   p99 {p:7.2f}   sat {sa:5.1f}   contrast {c:5.1f}")
    a = metrics(sorted((base / "A").glob("f*.png")))
    b = metrics(sorted((base / "B").glob("f*.png")))
    print(f"\nB/A  sharp x{b[0]/max(a[0],1e-9):.2f}   p99 x{b[1]/max(a[1],1e-9):.2f}   sat x{b[2]/max(a[2],1e-9):.2f}")
    print(f"frames: {base/'A'}  vs  {base/'B'}")


if __name__ == "__main__":
    main()
