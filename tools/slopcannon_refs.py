#!/usr/bin/env python3
"""slopcannon_refs.py — build the 9:16 reference bank for a SlopCannon project.

The ref stills are anchors: the local H3 engine takes each one as frame 0 AND as a
Qwen3-VL identity reference, so whatever is in the crop is what the take starts on.
Baked meme captions are excluded by cropping to the text-free band -- not to hide a
word, but because the master's text layer is word-synced type and a baked caption
collides with it (G2: no unwanted on-screen text).

Usage: python tools/slopcannon_refs.py --src <img dir> --out <refs dir>
"""
from __future__ import annotations

import argparse
import json
import os

from PIL import Image, ImageFilter, ImageOps

# name, source, text-free crop box (x, y, w, h) in source pixels, note
REFS = [
    ("R01_face", "img_0b43e3d50348.jpg", (195, 150, 270, 480), "tight face, smiling, teeth"),
    ("R02_face_alt", "img_92bd9e570ec8.jpg", (190, 125, 219, 390), "tight face, softer light"),
    ("R03_crown", "img_f4f6705cb2ad.jpg", (373, 0, 254, 452), "crown of thorns look"),
    ("R04_wide", "img_0b43e3d50348.jpg", (100, 150, 640, 480), "wide, shoulders out of frame bottom"),
    ("R05_wide_alt", "img_caa1b63171e3.jpg", (690, 0, 236, 419), "wide 3/4, dark shirt"),
    ("R06_crown_wide", "img_f4f6705cb2ad.jpg", (300, 0, 400, 452), "wide crown, white void"),
    ("R07_plate_glitch", "img_061d8d9c53a7.jpg", None, "signal-break plate (full frame)"),
    ("R09_face_band", "img_92bd9e570ec8.jpg", (0, 125, 800, 390), "wide band, eyes line high"),
]
W, H = 480, 864


def cover(im, w, h):
    """Scale-to-cover then centre-crop (no letterbox: a letterbox would be baked into frame 0)."""
    s = max(w / im.width, h / im.height)
    im2 = im.resize((max(w, int(round(im.width * s))), max(h, int(round(im.height * s)))), Image.LANCZOS)
    x = (im2.width - w) // 2
    y = (im2.height - h) // 2
    return im2.crop((x, y, x + w, y + h))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rows = []
    for name, src, box, note in REFS:
        p = os.path.join(a.src, src)
        if not os.path.exists(p):
            print(f"MISS {name} {src}")
            continue
        im = Image.open(p).convert("RGB")
        im = ImageOps.exif_transpose(im)
        if box:
            x, y, w, h = box
            im = im.crop((x, y, x + w, y + h))
        if im.width < W // 2 or im.height < H // 2:
            # tiny source: upscale first, then soften so the VAE is not fed jpeg blocks
            im = im.resize((W, H), Image.LANCZOS).filter(ImageFilter.GaussianBlur(0.6))
            out = im
        else:
            out = cover(im, W, H)
        dst = os.path.join(a.out, name + ".png")
        out.save(dst)
        rows.append({"ref": name, "source": src, "crop": box, "out": dst, "w": W, "h": H, "note": note})
        print(f"{name:16s} {im.width}x{im.height} -> {W}x{H}")
    json.dump(rows, open(os.path.join(a.out, "REFS.json"), "w", encoding="utf-8"), indent=2)
    print(f"wrote {len(rows)} refs to {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
