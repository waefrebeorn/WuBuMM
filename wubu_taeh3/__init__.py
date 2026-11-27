"""WuBu-TAEH3: tiny distilled decoder for MiniMax H3 video latent space.

Latent spec (comfy.latent_formats.MiniMaxH3Video):
    channels=24, spatial /16, temporal /4, scale_factor=1.0
Teacher: comfy.ldm.minimax.vae.MiniMaxH3VideoVAE (36-layer ViT3D, patch 16x16x4).
Ours: causal conv + temporal memory blocks. Target: <1s decode on 8GB Turing,
parity PSNR >= 30dB / LPIPS <= 0.10 vs teacher on held-out clips.
"""
