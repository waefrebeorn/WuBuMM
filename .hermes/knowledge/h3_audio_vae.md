# WuBuMM H3 Audio VAE — Implementation Plan

## Status: Research complete, implementation pending

## Architecture Summary
The H3 audio VAE is a standard VAE (no flow model) with:
- **Encoder**: DAC-lineage strided conv stack (Snake activations, weight-normed Conv1d)
  - 5 stages: strides (2,4,4,5,5), product=800 (40 latents/s at 32kHz)
  - Channels: 64→128→256→512→1024→2048
  - Each stage: 3 residual units (dilations 1,3,9) + strided conv
- **Pre-block**: Causal self-attention + GeGLU MLP (2048→32 channels)
  - 8 attention heads, mean-pooled (not concatenated)
  - QKV projection with separate q/v biases, zero k bias
- **Posterior**: mean_proj + logs_proj (32→32, 1x1 conv)
- **Decoder**: BigVGAN
  - dec_in_proj: 32→2048 (1x1 conv)
  - conv_pre: 2048→1024 (k=7)
  - 7 upsampling stages: rates (5,5,2,2,2,2,2), kernels (9,9,4,4,4,4,4)
  - Each stage: 3 AMP blocks (kernel sizes 3,7,11, dilations 1,3,5)
  - activation_post: SnakeBeta with anti-aliased up/down sampling
  - conv_post: 8→1 (k=7), clamped to [-1,1]

## Key Differences from DAV (Music3)
- NO flow model — just standard VAE
- Per-channel latent normalization (latents_mean/latents_std)
- BigVGAN decoder (anti-aliased, AMP blocks) instead of gated convs
- Much more stable architecture

## Files
- Reference: `.venv_wubumm/Lib/site-packages/diffusers/models/autoencoders/autoencoder_kl_minimax_h3_audio.py`
- Weights: `D:/1aivoice/WuBuMM/models/MiniMax-H3/ComfyVAE/vae/minimax_h3_audio_vae_fp32.safetensors`
- Extracted weights: `build/h3_audio_vae_weights/` (917 files, 577MB)

## Implementation Plan
1. ✅ Extract weights to binary files
2. ⬜ Implement C11 BigVGAN decoder (~1000 LOC)
   - SnakeBeta activation with anti-aliased resampling
   - AMP residual blocks (dilated convs)
   - Transposed conv upsamplers
   - Weight normalization
3. ⬜ Implement C11 DAC encoder (~500 LOC)
   - Strided conv stack
   - Snake activation
   - Residual units
4. ⬜ Implement C11 causal attention pre-block (~300 LOC)
   - QKV projection
   - Causal self-attention
   - GeGLU MLP
5. ⬜ Verify vs PyTorch reference

## Memory
- GGUF Q2_K H3 at D:\1aivoice\WuBuMM\models\MiniMax-H3
- H3 audio VAE: D:\1aivoice\WuBuMM\models\MiniMax-H3\ComfyVAE\vae\minimax_h3_audio_vae_fp32.safetensors
- H3 video VAE: D:\1aivoice\WuBuMM\models\MiniMax-H3\ComfyVAE\vae\minimax_h3_video_vae_fp16.safetensors
- H3 FL2VA GGUF: D:\1aivoice\WuBuMM\models\MiniMax-H3\minimax_h3_fl2va_pruned-UD-Q2_K_XL.gguf
