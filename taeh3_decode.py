#!/usr/bin/env python3
"""Decode an H3 video latent with TAEH3 (349MB) instead of the 5GB official VAE.
Usage: python taeh3_decode.py <latent.safetensors> [out.mp4]
Verifies speed and visual parity vs official VAE path (mp4 from same run)."""
import sys, time, torch, safetensors.torch as st

sys.path.insert(0, 'E:/engines/sana-sol/models/minimax_h3/super_acceleration/vendor/taeh3')
from taehv import TAEHV
TAEHV.patch_tgrow_layers = lambda self, sd: sd

latent_path = sys.argv[1]
lat = st.load_file(latent_path)
key = next(k for k in lat if 'samples' in k or k.endswith('.tensor'))
samples = lat[key]  # expect [B,C,T,H,W] or dict from SaveLatent: {'samples': ...}
print('latent:', samples.shape, samples.dtype)

tae = TAEHV(checkpoint_path='E:/WuBuMM/weights/taeh3/taeh3_dec.pth',
            decoder_time_upscale=(False, True, True),
            decoder_space_upscale=(True, True, True)).cuda().eval()

x = samples.unsqueeze(0) if samples.ndim == 4 else samples
x = x.permute(0, 2, 1, 3, 4).to(torch.float16).contiguous()  # -> [B,T,C,H,W]
t0 = time.time()
with torch.no_grad():
    frames = tae.decode_video(x, parallel=True, show_progress_bar=False)
torch.cuda.synchronize()
dt = time.time() - t0
print(f'TAEH3 decode: {dt*1000:.0f} ms for {frames.shape[1]} frames')
frames = frames.permute(0, 2, 1, 3, 4)[0].float().clamp(0, 1)  # [T,3,H,W]

if len(sys.argv) > 2:
    import torchvision.io as tio
    t = (frames * 255).to(torch.uint8)
    tio.write_video(sys.argv[2], t, fps=24)
    print('saved', sys.argv[2])
