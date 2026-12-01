"""Decode one latent under several storage orders and report which (if any) yields coherent structure.

The engine and the decoder must agree on the memory order of the latent body. If they disagree, a smooth
latent decodes to per-block confetti while every global statistic (mean, std, rms) still looks healthy,
and local correlation drops because neighbours in the file are not neighbours in the field.

Usage: probe_latent_order.py <latent.bin> --h 48 --w 84 --outdir build/inspect/order
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import make_take as mt  # noqa: E402  (reuse the exact loader/decoder the take path uses)


def lags(a):
    """Mean lag-1 correlation across the three spatial/temporal axes of a [T,H,W,C] tensor."""
    out = []
    for ax in (0, 1, 2):
        if a.shape[ax] < 2:
            out.append(float("nan"))
            continue
        x = np.take(a, range(0, a.shape[ax] - 1), axis=ax).ravel()
        y = np.take(a, range(1, a.shape[ax]), axis=ax).ravel()
        out.append(float(np.corrcoef(x, y)[0, 1]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("latent")
    ap.add_argument("--h", type=int, required=True)
    ap.add_argument("--w", type=int, required=True)
    ap.add_argument("--outdir", default="build/inspect/order")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--frame", type=int, default=11)
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    mean, std = mt.vae_stats()
    c = int(mean.size)
    raw = np.fromfile(args.latent, dtype=np.float32)
    rows = raw.size - 2
    t = rows // (args.h * args.w * c)
    if rows % (args.h * args.w * c):
        raise SystemExit(f"{rows} values is not a whole number of {args.h}x{args.w}x{c} patches")
    print(f"latent {args.latent}: t={t} h={args.h} w={args.w} c={c}", flush=True)

    # float32 for the numpy math; the latents are f32 on disk and the VAE is f16/f32 depending on the build,
    # so the tensor handed to it must be cast to the model dtype below (a float64 body made cudnn abort).
    body = raw[2:].reshape(t, args.h, args.w, c).astype(np.float32)

    # Each candidate is a function mapping the stored array to [T,H,W,C].
    # Names describe what the WRITER would have been doing for this permutation to be the fix.
    cands = {
        "t_h_w_c": lambda a: a,
        "t_c_h_w": lambda a: a.reshape(t, c, args.h, args.w).transpose(0, 2, 3, 1),
        "c_t_h_w": lambda a: a.reshape(c, t, args.h, args.w).transpose(1, 2, 3, 0),
        "t_w_h_c": lambda a: a.reshape(t, args.w, args.h, c).transpose(0, 2, 1, 3),
        "h_w_t_c": lambda a: a.reshape(args.h, args.w, t, c).transpose(2, 0, 1, 3),
        "h_w_c_t": lambda a: a.reshape(args.h, args.w, c, t).transpose(3, 0, 1, 2),
    }

    try:
        import torch as _t
        vae = mt.load_vae(_t.float16)
    except TypeError:
        vae = mt.load_vae()
    vae = vae.to(args.device)
    import torch

    for name, fn in cands.items():
        try:
            a = fn(body)
        except ValueError as exc:
            print(f"{name}: SKIP ({exc})", flush=True)
            continue
        if a.shape != (t, args.h, args.w, c):
            print(f"{name}: SKIP (shape {a.shape})", flush=True)
            continue
        lg = lags(a)
        norm = (a - mean.reshape(1, 1, 1, -1)) / std.reshape(1, 1, 1, -1)
        z = torch.from_numpy(np.ascontiguousarray(norm.transpose(3, 0, 1, 2))).unsqueeze(0).to(args.device)
        with torch.no_grad():
            out = vae.decode(z).float()[0].cpu().numpy()
        f = int(np.clip(args.frame, 0, out.shape[1] - 1))
        img = np.transpose((np.clip(out[:, f], 0, 1) * 255).astype(np.uint8), (1, 2, 0))
        p = os.path.join(args.outdir, f"{name}.png")
        try:
            from PIL import Image
            Image.fromarray(img).save(p)
        except Exception:
            p = p.replace(".png", ".rgb") + f" (raw {img.shape})"
            np.transpose(np.clip(out[:, f], 0, 1) * 255, (1, 2, 0)).astype(np.uint8).tofile(p)
        print(f"{name}: lags {['%.3f' % v for v in lg]} -> {p}", flush=True)

    print("done", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
