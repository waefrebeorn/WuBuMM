# Native H3 full-run latent → VAE gap (2026-11-23)

Verified artifact: `build/full42_gpudq.bin` (50-block native DiT output after
CUDA QK-norm, GPU INT8 dequant, prefetch). Format: 8-byte header `(3136, 24)`
+ FP32 latents; range `[-19.8991, 14.7130]`. Denormalized with H3 VAE
mean/std via `tools/dit_to_video.py` gives `build/h3_vae_input.bin`
(range `[-9.0699, 14.5024]`).

## Blocker
Native `build/h3_vae_st.exe` loads the acquired
`minimax_h3_video_vae_int8_convrot.safetensors` (850 tensors) but fails on
`decoder.x_embedder.weight` with rc=-2. The older `h3_vae_omp.exe` expects
a missing `MiniMax-H3-video_vae_fp16.safetensors`. So the native DiT output
cannot yet be decoded to frames/MP4 on this machine.

## Rule
DiT latent parity is not video parity. Do not claim a generated video until
the VAE decoder produces frames and those frames pass visual/audio gates.
