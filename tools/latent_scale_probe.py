"""latent_scale_probe.py — is the take clipped because the latent is out of distribution?

The takes decode to a range that pins at exactly [0.000, 1.000] with 19 % of pixels blown to 255 and
one frame 85 % crushed to black. Either

  (a) the sampled latent carries ~40 % too much energy (normalisation / under-denoising), in which
      case scaling it down before decode will visibly clean the picture and drop the clip rates, or
  (b) the picture is genuinely what this sampler produces, in which case no scale helps and the
      answer is in sampling, not in the decode.

This probe decodes the same latent at several scales and reports clip rates, contrast and the frame
PNG, so the two cases are separated by measurement instead of by opinion.

usage:
  python tools/latent_scale_probe.py build/obama/takes_eng/S06_latent.bin --scales 0.7 1.0 1.4 \
      --frame 100 --outdir build/obama/qa/scale_probe
"""
import argparse
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)

LATENT_C = 24   # must match tools/make_take.py; 96 was wrong and reshaped 4x too eagerly


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("latent")
    ap.add_argument("--scales", type=float, nargs="+", default=[0.7, 1.0, 1.4])
    ap.add_argument("--h", type=int, default=28)
    ap.add_argument("--w", type=int, default=16)
    ap.add_argument("--frame", type=int, default=100)
    ap.add_argument("--outdir", default=os.path.join(REPO, "build", "obama", "qa", "scale_probe"))
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)

    from make_take import vae_stats, load_vae  # reuse the verified decode path
    import torch

    mean, std = vae_stats()
    raw = np.fromfile(a.latent, dtype=np.float32)
    rows = raw.size - 2
    t_lat = rows // (a.h * a.w * LATENT_C)
    body = raw[2:].reshape(t_lat, a.h, a.w, LATENT_C)
    norm = (body - mean.reshape(1, 1, 1, -1)) / std.reshape(1, 1, 1, -1)
    print(f"latent {os.path.basename(a.latent)}: {t_lat} latent frames, normalised rms "
          f"{np.sqrt((norm ** 2).mean()):.4f}")

    dev = torch.device("cuda")
    vae = load_vae(torch.float16).to(dev)

    for k in a.scales:
        z = torch.from_numpy(np.ascontiguousarray((norm * k).transpose(3, 0, 1, 2)))
        z = z.unsqueeze(0).to(dev).to(torch.float16)
        with torch.no_grad():
            out = vae.decode(z).float()[0].cpu().numpy()
        fr = out[:, a.frame]                       # [3, H, W] in [0,1]
        px = np.transpose(np.clip(fr, 0, 1) * 255, (1, 2, 0)).astype(np.uint8)
        hi = float((px >= 250).mean() * 100)
        lo = float((px <= 5).mean() * 100)
        lum = (0.299 * px[:, :, 0] + 0.587 * px[:, :, 1] + 0.114 * px[:, :, 2])
        png = os.path.join(a.outdir, f"scale_{k:.2f}_f{a.frame}.png")
        from PIL import Image
        Image.fromarray(px).save(png)
        print(f"  scale {k:.2f}: raw range [{out.min():.3f},{out.max():.3f}]  "
              f"clipped>=250 {hi:5.1f}%  <=5 {lo:5.1f}%  luma std {lum.std():5.1f}  -> {png}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
