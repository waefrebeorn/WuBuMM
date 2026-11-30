#!/usr/bin/env python3
"""h3_first_frame.py -- turn a reference still into an H3 first-frame anchor.

The engine has been text-to-video only, which is why every take it produced was a stranger:
there was nothing to hold an identity to. fl2va conditions on the first frame; the piece the
engine was missing is the *latent* for that frame, in its own patch layout.

    python tools/h3_first_frame.py --ref build/obama/refs/R03_crown.png \
        --out build/obama/anchors/S01.bin --h 28 --w 16

Output format (read by H3_ANCHOR=... in h3vk2_safetensors_v2.c):
    int32 n_patches, int32 VIDEO_CH, then n_patches*VIDEO_CH float32
    patch index = ph*(W/2) + pw, channel = c*4 + dh*2 + dw
    values are NORMALISED latent space (what the sampler works in), i.e. VAE encode() output.

The encode is the reference VAE's own encoder, run once per still -- this is data preparation,
not inference, exactly like decoding with the reference VAE. The sampling stays in our engine.
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--h", type=int, default=28, help="latent height (pixels = h*16)")
    ap.add_argument("--w", type=int, default=16, help="latent width  (pixels = w*16)")
    ap.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    ap.add_argument("--zoom", type=float, default=1.0,
                    help=">1 crops tighter into the still before encoding")
    ap.add_argument("--check", action="store_true",
                    help="decode the packed anchor back through the VAE and report cos/PSNR")
    ap.add_argument("--check-png", default=None, help="with --check: write source|round-trip PNG")
    args = ap.parse_args()

    from PIL import Image
    from make_take import load_vae          # the same VAE loader the decoder uses

    px_w, px_h = args.w * 16, args.h * 16
    img = Image.open(args.ref).convert("RGB")
    sw, sh = img.size

    # cover-fit into the take's aspect, then centre-crop: never letterbox a conditioning frame
    scale = max(px_w / sw, px_h / sh) * args.zoom
    nw, nh = max(px_w, int(round(sw * scale))), max(px_h, int(round(sh * scale)))
    img = img.resize((nw, nh), Image.LANCZOS)
    left, top = (nw - px_w) // 2, (nh - px_h) // 2
    img = img.crop((left, top, left + px_w, top + px_h))

    x = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0)
    x = x.permute(2, 0, 1).unsqueeze(0).unsqueeze(2)      # [1,3,1,H,W]
    x = (x * 2.0 - 1.0).to(args.device)                    # the reference's [-1,1] convention

    dtype = torch.float16 if args.device == "cuda" else torch.float32
    vae = load_vae(dtype).to(args.device)
    with torch.no_grad():
        z = vae.encode(x.to(dtype))                        # [1,24,1,h,w] normalised
    z = z.float().cpu().numpy()[0, :, 0]                   # [24,h,w]
    print(f"  encoded {args.ref} ({sw}x{sh}) -> latent {z.shape} "
          f"rms {float(np.sqrt((z ** 2).mean())):.4f}")

    hh, ww = args.h // 2, args.w // 2
    img_c = 24
    out = np.zeros((hh * ww, img_c * 4), dtype=np.float32)
    pidx = 0
    for ph in range(hh):
        for pw in range(ww):
            for c in range(img_c):
                for dh in range(2):
                    for dw in range(2):
                        out[pidx, c * 4 + dh * 2 + dw] = z[c, ph * 2 + dh, pw * 2 + dw]
            pidx += 1

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "wb") as f:
        f.write(np.asarray([hh * ww, img_c * 4], dtype=np.int32).tobytes())
        f.write(out.astype(np.float32).tobytes())
    print(f"  wrote {args.out}: {hh * ww} patches x {img_c * 4} ch "
          f"({os.path.getsize(args.out)} bytes) for a {args.w * 16}x{args.h * 16} take")

    # Round-trip gate: the anchor is only meaningful if the reference VAE can put the picture
    # back. This checks the PACKING (patch order, channel order, normalisation), not our code's
    # good intentions: a wrong channel order still produces a plausible rms and a garbage frame.
    if args.check:
        zz = np.zeros((img_c, 1, args.h, args.w), dtype=np.float32)
        pidx = 0
        for ph in range(hh):
            for pw in range(ww):
                for c in range(img_c):
                    for dh in range(2):
                        for dw in range(2):
                            zz[c, 0, ph * 2 + dh, pw * 2 + dw] = out[pidx, c * 4 + dh * 2 + dw]
                pidx += 1
        zt = torch.from_numpy(zz)[None].to(args.device).to(dtype)
        with torch.no_grad():
            rec = vae.decode(zt).float()[0, :, 0].cpu().numpy()      # [3,H,W] in [0,1]
        src = (x[0, :, 0].float().cpu().numpy() + 1.0) / 2.0
        a, b = src.ravel(), rec.ravel()
        cos = float((a * b).sum() / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))
        mse = float(((a - b) ** 2).mean())
        psnr = 10 * np.log10(1.0 / max(mse, 1e-12))
        print(f"  round-trip: cos {cos:.6f}  psnr {psnr:.2f} dB  mean|d| {np.abs(a - b).mean():.4f}")
        if args.check_png:
            side = np.concatenate([np.transpose(src, (1, 2, 0)), np.transpose(rec, (1, 2, 0))], axis=1)
            Image.fromarray(np.clip(side * 255, 0, 255).astype(np.uint8)).save(args.check_png)
            print(f"  wrote {args.check_png} (source | round-trip)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
