"""Verify the missing plumbing stage: does decode(denormalized z) reproduce ComfyUI's own output?

ComfyUI's MiniMaxH3VideoVAE.decode() begins with z = z*LATENTS_STD + LATENTS_MEAN, then post_quant_conv
-> decoder -> temporal assembly -> _finalize_pixels (x*pixel_std+pixel_mean, clamp 0..1).

This script performs those stages by hand, in that order, and compares against the tensor ComfyUI's own
decode() produces. If the hand-built chain matches, the C11 decoder just needs the denormalisation added
at its input (and the finalize transform applied to its output) to match ComfyUI exactly.

Usage: comfy_vae_denorm_check.py <latents.bin> <comfy_out.f32>
"""
import sys

COMFY = "D:/engines/ComfyUI"
if COMFY not in sys.path:
    sys.path.insert(0, COMFY)

import numpy as np
import torch


def main():
    latent, refpath = sys.argv[1], sys.argv[2]
    lt, lh, lw = 7, 16, 28

    with open(latent, 'rb') as f:
        hdr = np.fromfile(f, np.int32, 2)
        r, c = int(hdr[0]), int(hdr[1])
        z0 = np.frombuffer(f.read(), np.float32).reshape(r, c)[:lt * lh * lw].copy()

    import comfy.utils
    import comfy.sd
    sd = comfy.utils.load_torch_file(
        'D:/code/Wan2GP/ckpts/MiniMax-H3-video_vae_fp16.safetensors', safe_load=True)
    vae = comfy.sd.VAE(sd=sd)
    fsm = vae.first_stage_model
    dt = next(fsm.parameters()).dtype

    z = torch.from_numpy(z0).reshape(lt, lh, lw, -1).permute(3, 0, 1, 2)[None].contiguous().to(dt)

    # ---- the missing stage, spelled out ----
    mean = fsm.latents_mean.view(1, -1, 1, 1, 1).to(z)
    std = fsm.latents_std.view(1, -1, 1, 1, 1).to(z)
    z_denorm = (z * std + mean).to(dt)

    with torch.no_grad():
        raw = fsm.decoder(fsm.post_quant_conv(z_denorm))      # [B,3,28,256,448]
        fin = fsm._finalize_pixels(raw)                        # -> [0,1]
    x = fin[0].float().cpu().numpy().transpose(1, 2, 3, 0)     # [28,H,W,3]
    sel = np.concatenate([x[3:20], x[23:28]])

    ref = np.fromfile(refpath, dtype=np.float32).reshape(22, 256, 448, 3)

    def cos(a, b):
        a, b = a.ravel(), b.ravel()
        return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

    print('hand-built chain (denorm -> decoder -> finalize -> plan) vs ComfyUI decode():')
    print('  cos %.9f' % cos(sel, ref))
    print('  max abs diff %.6f' % float(np.abs(sel - ref).max()))
    per = [cos(sel[i], ref[i]) for i in range(22)]
    print('  per-frame min %.6f mean %.6f max %.6f' % (min(per), sum(per) / 22, max(per)))
    print('  chain mean %.4f  ref mean %.4f' % (sel.mean(), ref.mean()))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
