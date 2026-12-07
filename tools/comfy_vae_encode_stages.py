"""Stage-by-stage Comfy encode oracle dumps (localize our Vulkan FCN encoder).

Usage: comfy_vae_encode_stages.py <frame.png> <outdir> [--vae path]
Runs fsm.encoder level by level through the real modules, dumping f32 after
conv_in, each res block, each downsample, norm_out+silu, conv_out, quant_conv.
"""
import argparse
import os
import sys

COMFY = "D:/engines/ComfyUI"
if COMFY not in sys.path:
    sys.path.insert(0, COMFY)

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


def dump(outdir, n, name, t):
    p = os.path.join(outdir, f"stage_{n:02d}_{name}.f32")
    t.detach().float().cpu().numpy().astype(np.float32).tofile(p)
    print(p, tuple(t.shape))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('frame')
    ap.add_argument('outdir')
    ap.add_argument('--vae', default='D:/models/h3_refs/MiniMax-H3-video_vae_fp16.safetensors')
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)

    im = np.asarray(Image.open(a.frame).convert('RGB'), dtype=np.float32) / 255.0
    x = torch.from_numpy(im.transpose(2, 0, 1))[None, :, None]  # [1,3,1,H,W] in [0,1]

    import comfy.utils
    import comfy.sd
    sd = comfy.utils.load_torch_file(a.vae, safe_load=True)
    vae = comfy.sd.VAE(sd=sd)
    fsm = vae.first_stage_model
    mdt = next(fsm.parameters()).dtype
    xin = (x * 2.0 - 1.0).to(mdt)
    xn = fsm._normalize_pixels(xin)

    enc = fsm.encoder
    n = 0
    with torch.no_grad():
        h = enc.conv_in(xn); dump(a.outdir, n, "conv_in", h); n += 1
        for li, lvl in enumerate(enc.down):
            for bi, blk in enumerate(lvl.block):
                h = blk(h); dump(a.outdir, n, f"L{li}B{bi}", h); n += 1
            if hasattr(lvl, "downsample"):
                h = lvl.downsample(h); dump(a.outdir, n, f"L{li}down", h); n += 1
        h = F.silu(enc.norm_out(h)); dump(a.outdir, n, "norm_out", h); n += 1
        mo = enc.conv_out(h); dump(a.outdir, n, "conv_out", mo); n += 1
        mq = fsm.quant_conv(mo); dump(a.outdir, n, "moments", mq); n += 1
        z = fsm.encode(xin)
        print('latent', tuple(z.shape))
    return 0


if __name__ == '__main__':
    sys.exit(main())
