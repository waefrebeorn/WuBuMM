#!/usr/bin/env python3
"""compare_vae_out.py — perceptual + numeric A/B of two VAE-decoded latents.

Both inputs are the [3136, 3072] patchified decoder outputs (8-byte header), so the same
decoder and the same unpatchify path are applied to both — any difference is attributable
to the latent, not the decode.

Prints cos / PSNR in decoder-output space and per-frame PSNR after unpatchify, then writes
the worst frame and the first frame as PNG pairs for a visual check.

Usage: python compare_vae_out.py <a.bin> <b.bin> <out_prefix>
"""
import subprocess
import sys

import numpy as np

T, H, W = 7, 16, 28
C, pt, ph, pw = 3, 4, 16, 16


def load(path):
    with open(path, 'rb') as f:
        dims = np.frombuffer(f.read(8), dtype=np.int32)
        raw = np.frombuffer(f.read(), dtype=np.float32)
    return raw.reshape(int(dims[0]), int(dims[1]))


def unpatchify(patches):
    """Same 3D overlap blending as tools/unpatchify_3d_blend.py."""
    p = patches.reshape(T, H, W, C, pt, ph, pw)
    oT, oH, oW = T * pt, H * ph, W * pw
    video = np.zeros((C, oT, oH, oW), dtype=np.float64)
    wt = np.zeros((oT, oH, oW), dtype=np.float64)
    # temporal blend window: each patch contributes over pt output frames with a tent weight
    for t in range(T):
        for i in range(H):
            for j in range(W):
                tile = p[t, i, j]                       # [C,pt,ph,pw]
                ts = t * pt
                hs, ws = i * ph, j * pw
                tw = np.ones(pt)
                video[:, ts:ts+pt, hs:hs+ph, ws:ws+pw] += tile
                wt[ts:ts+pt, hs:hs+ph, ws:ws+pw] += tw[:, None, None]
    nz = wt > 0
    video[:, nz] /= wt[nz]
    return video


def psnr(a, b):
    mse = float(np.mean((a - b) ** 2))
    if mse == 0:
        return float('inf')
    rng = float(max(a.max(), b.max()) - min(a.min(), b.min())) or 1.0
    return 10.0 * np.log10(rng * rng / mse)


def dump_png(frames, idx, path):
    """frames: [T,H,W,C] float 0..1"""
    f = np.clip(frames[idx], 0.0, 1.0)
    rgb = (f * 255.0).astype(np.uint8)
    h, w = rgb.shape[0], rgb.shape[1]
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo',
                    '-vcodec', 'rawvideo', '-s', f'{w}x{h}', '-pix_fmt', 'rgb24',
                    '-i', 'pipe:0', path],
                   input=rgb.tobytes(), check=True)


def main():
    fa, fb, pre = sys.argv[1], sys.argv[2], sys.argv[3]
    a, b = load(fa), load(fb)
    print(f'decoder output shape {a.shape} vs {b.shape}')
    dot = float((a.ravel() @ b.ravel()))
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    print(f'cos        = {dot/(na*nb):.9f}')
    print(f'PSNR       = {psnr(a, b):.2f} dB')
    d = np.abs(a - b)
    print(f'max|diff|  = {d.max():.6e}   mean|diff| = {d.mean():.6e}')

    va, vb = unpatchify(a), unpatchify(b)
    ta = va.transpose(1, 2, 3, 0)     # [T,H,W,C]
    tb = vb.transpose(1, 2, 3, 0)
    per = [psnr(ta[t], tb[t]) for t in range(ta.shape[0])]
    worst = int(np.argmin(per))
    print(f'frames     = {len(per)}   per-frame PSNR min={min(per):.2f} dB (frame {worst}) '
          f'median={sorted(per)[len(per)//2]:.2f} dB max={max(per):.2f} dB')
    for idx in (0, worst):
        dump_png(ta, idx, f'{pre}_a_f{idx:02d}.png')
        dump_png(tb, idx, f'{pre}_b_f{idx:02d}.png')
    print(f'wrote {pre}_a_*.png / {pre}_b_*.png for frames 0 and {worst}')


if __name__ == '__main__':
    main()
