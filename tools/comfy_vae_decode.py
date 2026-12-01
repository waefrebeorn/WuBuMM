"""comfy_vae_decode.py — decode an H3 latent with ComfyUI's own H3 VAE.

Our C decoder (and tools/vae_ref_decode.py) expand T latent frames to 4*T video
frames, but H3's VAE is a *chunked* decoder: clip_length 17, token_drop 3,
vae_ratio_t 4 -> 5 tokens per chunk, 2-token overlap, 3-frame pre-padding, so
T=7 yields 22 frames (the 17n+5 lattice), not 28. Assembling 28 frames from the
22-frame output scatters temporal slices across the image and adds the vertical
striations visible in those decodes. This tool uses the reference implementation
so the frame count and the temporal assembly are correct by construction.

Usage:
  python tools/comfy_vae_decode.py <latent.bin> <out_prefix> [--frames N]

Writes <out_prefix>_raw.f32  [F,256,448,3] float32 in 0..1
       <out_prefix>_fNN.png  one PNG per frame
       <out_prefix>.mp4      24 fps H.264
"""
import argparse
import os
import struct
import sys

import numpy as np

COMFY = 'C:/AI_NVMe/pi3/ComfyUI_core'
sys.path.insert(0, COMFY)

VAE_DEFAULT = 'C:/AI_NVMe/pi3/models/vae/minimax_h3_video_vae_int8_convrot.safetensors'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('latent')
    ap.add_argument('out_prefix')
    ap.add_argument('--vae', default=VAE_DEFAULT)
    ap.add_argument('--grid', default='7,16,28')
    ap.add_argument('--fps', type=int, default=24)
    args = ap.parse_args()

    import torch
    import comfy.utils
    import comfy.sd

    lt, lh, lw = (int(v) for v in args.grid.split(','))
    with open(args.latent, 'rb') as f:
        r, c = struct.unpack('ii', f.read(8))
        z = np.frombuffer(f.read(), np.float32).reshape(r, c)[:lt * lh * lw]
    z = torch.from_numpy(z).reshape(lt, lh, lw, -1).permute(3, 0, 1, 2)[None].contiguous()
    print('latent %s -> %s rms %.4f' % (args.latent, tuple(z.shape), float(z.pow(2).mean().sqrt())))

    sd = comfy.utils.load_torch_file(args.vae, safe_load=True)
    vae = comfy.sd.VAE(sd=sd)
    with torch.no_grad():
        out = vae.decode(z)
    a = out[0].float().cpu().numpy()
    if a.ndim == 4 and a.shape[-1] == 3:
        frames = a                      # [F,H,W,3]
    else:
        frames = a.transpose(1, 2, 3, 0)
    print('decoded %s mean %.3f sd %.3f' % (frames.shape, frames.mean(), frames.std()))

    frames.astype(np.float32).tofile(args.out_prefix + '_raw.f32')
    from PIL import Image
    for i in range(frames.shape[0]):
        Image.fromarray((np.clip(frames[i], 0, 1) * 255).astype(np.uint8)).save(
            '%s_f%02d.png' % (args.out_prefix, i))
    # ffmpeg from the PNG sequence (moviepy is not installed here)
    import subprocess
    import shutil
    ff = shutil.which('ffmpeg') or 'ffmpeg'
    cmd = [ff, '-y', '-loglevel', 'error', '-framerate', str(args.fps),
           '-i', '%s_f%%02d.png' % args.out_prefix,
           '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '16',
           args.out_prefix + '.mp4']
    try:
        subprocess.run(cmd, check=True)
    except Exception as exc:            # noqa: BLE001
        print('mp4 failed: %s' % exc)
    print('wrote %s_raw.f32, %d frames, %s.mp4' % (args.out_prefix, frames.shape[0], args.out_prefix))


if __name__ == '__main__':
    main()
