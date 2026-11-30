"""validation_sheet.py — one image a human can judge a take by, with the measurements burned in.

Numbers alone pass kaleidoscopes; a contact sheet alone hides clipping. This builds both at once:
the reference still the scene is anchored to, then frames from the take, each labelled with its
timestamp and the share of pixels pinned at black or white.

usage:
  python tools/validation_sheet.py --ref build/obama/refs/R09_face_band.png \
      --take build/obama/takes_eng/S07.mp4 --frames 0,20,60,100,120 \
      --out build/obama/qa/VALIDATION_S07.png --title "S07 plain prompt + anchor"
"""
import argparse
import subprocess
import tempfile
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def frame(path, idx, dst):
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", path,
                    "-vf", f"select=eq(n\\,{idx})", "-frames:v", "1", dst], check=True)
    return dst


def stats(path):
    im = np.asarray(Image.open(path).convert("RGB")).astype(np.int32)
    hi = float((im >= 250).mean() * 100)
    lo = float((im <= 5).mean() * 100)
    lum = 0.299 * im[:, :, 0] + 0.587 * im[:, :, 1] + 0.114 * im[:, :, 2]
    return hi, lo, float(lum.std())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default=None)
    ap.add_argument("--take", required=True)
    ap.add_argument("--frames", default="0,20,60,100,120")
    ap.add_argument("--out", required=True)
    ap.add_argument("--title", default="")
    ap.add_argument("--thumb-h", type=int, default=320)
    a = ap.parse_args()

    idxs = [int(x) for x in a.frames.split(",")]
    tmp = tempfile.mkdtemp(prefix="valsheet_")
    items = []
    if a.ref and os.path.exists(a.ref):
        items.append((a.ref, "reference still (anchor source)"))
    for i in idxs:
        p = frame(a.take, i, os.path.join(tmp, f"f{i}.png"))
        hi, lo, sd = stats(p)
        items.append((p, f"frame {i}  ({i/24.0:.1f}s)\nclip>=250 {hi:.1f}%  clip<=5 {lo:.1f}%  luma sd {sd:.0f}"))

    thumbs = []
    for p, label in items:
        im = Image.open(p).convert("RGB")
        w = int(im.width * a.thumb_h / im.height)
        thumbs.append((im.resize((w, a.thumb_h), Image.LANCZOS), label))

    pad, lab_h = 8, 54
    W = sum(t.width + pad for t, _ in thumbs) + pad
    H = a.thumb_h + lab_h + 46
    sheet = Image.new("RGB", (W, H), (18, 18, 20))
    d = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.truetype("C:/Windows/Fonts/consola.ttf", 15)
        big = ImageFont.truetype("C:/Windows/Fonts/consolab.ttf", 20)
    except Exception:
        font = big = ImageFont.load_default()

    d.text((pad, 12), a.title, fill=(255, 240, 160), font=big)
    x = pad
    for im, label in thumbs:
        sheet.paste(im, (x, 46))
        d.multiline_text((x + 2, 46 + a.thumb_h + 4), label, fill=(210, 210, 210), font=font,
                         spacing=2)
        x += im.width + pad
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    sheet.save(a.out)
    print(f"wrote {a.out}  ({sheet.width}x{sheet.height})")


if __name__ == "__main__":
    main()
