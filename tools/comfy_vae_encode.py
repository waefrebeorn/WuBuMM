"""ComfyUI reference ENCODE oracle for the H3 video VAE (G4 gate).

Usage: comfy_vae_encode.py <frame.png> <out_latent.f32> [--vae path] [--frames n]
Reads one PNG (or --frames consecutive frame_%03d.png from the same dir pattern
frame_000.png..), encodes via comfy.sd.VAE first_stage_model.encode() directly
(single-pass _encode_moments path forced by tiling=False on the wrapper attr),
writes normalized latents f32 [C,T,H/16,W/16] (C-major) to out.
"""
import argparse
import sys

COMFY = "D:/engines/ComfyUI"
if COMFY not in sys.path:
    sys.path.insert(0, COMFY)

import numpy as np
import torch
from PIL import Image


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('frame')
    ap.add_argument('out')
    ap.add_argument('--vae', default='D:/models/h3_refs/MiniMax-H3-video_vae_fp16.safetensors')
    ap.add_argument('--frames', type=int, default=1)
    a = ap.parse_args()

    frames = []
    for i in range(a.frames):
        path = a.frame if i == 0 else a.frame.replace('000', f'{i:03d}')
        im = np.asarray(Image.open(path).convert('RGB'), dtype=np.float32) / 255.0
        frames.append(im)
        print('frame', i, path, im.shape)
    x = np.stack(frames, axis=1)                    # [H, T, W, 3]
    x = x.transpose(3, 1, 0, 2)                     # [3, T, H, W]
    x = torch.from_numpy(np.ascontiguousarray(x))[None]  # [1,3,T,H,W] in [0,1]

    import comfy.utils
    import comfy.sd
    sd = comfy.utils.load_torch_file(a.vae, safe_load=True)
    vae = comfy.sd.VAE(sd=sd)
    fsm = vae.first_stage_model
    fsm.tiling = False  # single-pass _encode_moments (matches our v1 global encode)

    mdt = next(fsm.parameters()).dtype
    xin = (x * 2.0 - 1.0).to(mdt)                   # encode() expects [-1, 1]
    with torch.no_grad():
        z = fsm.encode(xin)
    print('latent', tuple(z.shape), 'rms', float(z.float().pow(2).mean().sqrt()))
    z.float().numpy().astype(np.float32).tofile(a.out)
    print('wrote', a.out)
    return 0


if __name__ == '__main__':
    sys.exit(main())
