"""h3_gate.py — one-shot quality report for an H3 latent (and its decode).

Prints the numbers we judge renders by, including the two coherence detectors the
vllm.cpp H3 lane publishes its own calibrations for:
  * latent adjacent-token cosine      0.06 white | 0.789 real encode | 0.89+ coherent
  * period-16 seam ratio on a frame   2.28 broken lattice | 1.15-1.19 clean
plus the pixel statistics of a coherent render (luma mean ~119.7, sd ~66.0).

Usage:
  h3_gate.py <latent.bin> [--decoded <raw.f32>] [--frames DIR] [--vae <safetensors>]
"""
import argparse
import json
import os
import struct

import numpy as np

H, W, T, C = 16, 28, 7, 24


def load_latent(p):
    with open(p, 'rb') as f:
        r, c = struct.unpack('ii', f.read(8))
        a = np.frombuffer(f.read(), np.float32).reshape(r, c).astype(np.float64)
    return a


def cos(p, q):
    P, Q = p.ravel(), q.ravel()
    return float((P * Q).sum() / np.sqrt((P * P).sum() * (Q * Q).sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('latent')
    ap.add_argument('--decoded', default=None, help='raw f32 [3,28,256,448] pixels')
    ap.add_argument('--frames', default=None, help='directory of fNN.png frames')
    ap.add_argument('--vae', default=None, help='video VAE checkpoint (for latents_mean/std)')
    args = ap.parse_args()

    a = load_latent(args.latent)
    x = a[:T * H * W].reshape(T, H, W, C)
    print('== %s' % os.path.basename(args.latent))
    print('latent tokens %d  rms %.3f  range [%.2f, %.2f]' % (len(a), np.sqrt((a ** 2).mean()), a.min(), a.max()))

    dw = np.mean([cos(x[t, h, w], x[t, h, w + 1]) for t in range(T) for h in range(H) for w in range(W - 1)])
    dh = np.mean([cos(x[t, h, w], x[t, h + 1, w]) for t in range(T) for h in range(H - 1) for w in range(W)])
    dt = np.mean([cos(x[t, h, w], x[t + 1, h, w]) for t in range(T - 1) for h in range(H) for w in range(W)])
    print('adjacent-token cosine  dw %.3f  dh %.3f  dt %.3f   (0.06 white | 0.789 real encode | 0.89+ coherent)'
          % (dw, dh, dt))

    mu = x.reshape(-1, C).mean(0)
    sd = x.reshape(-1, C).std(0)
    print('per-channel mean rms %.3f | spatial std mean %.3f' % (np.sqrt((mu ** 2).mean()), sd.mean()))
    if args.vae:
        with open(args.vae, 'rb') as f:
            n = struct.unpack('<Q', f.read(8))[0]
            hdr = json.loads(f.read(n))
        meta = json.loads(hdr['__metadata__']['minimax_h3_video_vae'])
        lm = np.array(meta['latents_mean'])
        ls = np.array(meta['latents_std'])
        print('checkpoint latents_mean rms %.3f | latents_std mean %.3f' % (np.sqrt((lm ** 2).mean()), ls.mean()))
        print('mean-vs-checkpoint corr %.3f' % float(np.corrcoef(mu, lm)[0, 1]))

    if args.decoded and os.path.exists(args.decoded):
        px = np.fromfile(args.decoded, dtype=np.float32).reshape(3, 28, 256, 448)
        print('pixels: mean %.4f std %.4f  per-frame sd min %.4f max %.4f'
              % (px.mean(), px.std(), px.std(axis=(0, 2, 3)).min(), px.std(axis=(0, 2, 3)).max()))
        print('frame-to-frame mean abs diff %.4f' % np.abs(np.diff(px, axis=1)).mean())

    if args.frames and os.path.isdir(args.frames):
        from PIL import Image
        for f in sorted(os.listdir(args.frames))[:3]:
            im = np.asarray(Image.open(os.path.join(args.frames, f)).convert('L'), dtype=np.float64)
            dh_ = np.abs(np.diff(im, axis=1))
            inner = dh_[:, [i for i in range(dh_.shape[1]) if i % 16 != 15]]
            bound = dh_[:, [i for i in range(dh_.shape[1]) if i % 16 == 15]]
            print('%-10s seam ratio %.3f (2.28 broken | 1.15-1.19 clean)  luma mean %.2f sd %.2f (coherent ~119.7/66.0)'
                  % (f, bound.mean() / inner.mean(), im.mean(), im.std()))


if __name__ == '__main__':
    main()
