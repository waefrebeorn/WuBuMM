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

## Fixed: auto-dtype INT8 VAE loader
`wubumm_h3_vae_st.c` now detects tensor dtype at load time: F32, F16, BF16,
or INT8 with neighboring `*_weight_scale` dequantization. The acquired int8
VAE's head layers are F32 (not F16) and transformer weights are row-scaled I8.
Full 36-block decode started and completed block 24/36 within the first 600s
run; restarted in background for the full result.

## Decode completed but visual gate FAILS
Auto-dtype loader worked: all 36 VAE blocks completed, output `[3136, 3072]`
(range `[-3.66, 3.57]`). Two reconstruction layouts were tried:
- `decode_vae_to_video.py` (Wan2GP 4×16×16 packing): 28 frames 256×448.
- `decode_vae_to_video_final.py` (planar R/G/B, 7 frames 512×896).
Both MP4s were produced, but frame inspection shows a regular mosaic/pixel-grid
with no coherent subject or scene. **Visual gate FAIL.**
Root cause is still open: either the VAE output layout/denormalization is wrong
or the DiT latent itself (despite bitwise block parity) does not match the
reference generation path. Do not claim native video until this passes.

## RESOLVED (2026-11-23, later session)
See `2026_11_23_convrot_root_cause.md`. The mosaic was three stacked bugs:
(1) ConvRot INT8 weights dequantized without the Hadamard-256 un-rotation in both
VAE and DiT, (2) a stale `vae_core.obj` (old QK-norm/RoPE), (3) token-major
SwiGLU gate/up indexing. After the fixes block-0 parity vs the fp32 vendor
reference is cos 1.0000000 (maxabs 1e-6) and the full 36-block decode matches the
torch fp16 reference at cos 0.9999998.

## Rule
DiT latent parity is not video parity. Do not claim a generated video until
the VAE decoder produces frames and those frames pass visual/audio gates.
