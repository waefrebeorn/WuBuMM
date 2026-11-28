"""Dump ComfyUI's RAW H3 VAE decoder output (before process_output) for a like-for-like comparison.

The pipeline has been comparing the C11 decoder against tools/vae_decode_pytorch.py, a hand-written
replica. Both agree at cos 1.000000000 - but two implementations written from the same reading of the
spec can agree while both differ from the real thing, which is exactly the shared-assumption trap.
This script produces the true reference: the tensor comfy.sd.VAE holds before any output scaling.

Usage: comfy_vae_raw.py <latents.bin> <out.bin> [--vae path] [--grid 7,16,28]
Output: raw f32, [F, 3, Hp, Wp] temporal-major, unwidened, unclamped.
"""
import argparse
import sys

COMFY = "D:/engines/ComfyUI"
if COMFY not in sys.path:
    sys.path.insert(0, COMFY)

import numpy as np
import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('latent')
    ap.add_argument('out')
    ap.add_argument('--vae', default='D:/code/Wan2GP/ckpts/MiniMax-H3-video_vae_fp16.safetensors')
    ap.add_argument('--grid', default='7,16,28')
    a = ap.parse_args()

    lt, lh, lw = [int(v) for v in a.grid.split(',')]
    with open(a.latent, 'rb') as f:
        hdr = np.fromfile(f, np.int32, 2)
        r, c = int(hdr[0]), int(hdr[1])
        z = np.frombuffer(f.read(), np.float32).reshape(r, c)[:lt * lh * lw].copy()

    import comfy.utils
    import comfy.sd
    sd = comfy.utils.load_torch_file(a.vae, safe_load=True)
    vae = comfy.sd.VAE(sd=sd)

    z = torch.from_numpy(z).reshape(lt, lh, lw, -1).permute(3, 0, 1, 2)[None].contiguous()

    # comfy.sd.VAE.decode casts the latents to the model dtype first; calling the model directly
    # skips that cast and conv3d then rejects float32 input against fp16 weights.
    mdt = next(vae.first_stage_model.parameters()).dtype
    z = z.to(mdt)

    fsm = vae.first_stage_model
    with torch.no_grad():
        # decode() is NOT the bare decoder here: it returns [0,1] already (measured: range 0.0..1.0),
        # so the output scaling lives inside it. Call the two submodules directly to get the tensor
        # the decoder actually produces, which is what the C11 decoder writes.
        raw = fsm.decoder(fsm.post_quant_conv(z))
    print('raw decoder output:', tuple(raw.shape), float(raw.min()), float(raw.max()))
    x = raw[0].float().cpu().numpy()          # [C, T, H, W]
    x = x.transpose(1, 2, 3, 0)               # [T, H, W, C]
    print('frames %s mean %.4f sd %.4f' % (x.shape, x.mean(), x.std()))
    x.astype(np.float32).tofile(a.out)
    print('wrote', a.out)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
