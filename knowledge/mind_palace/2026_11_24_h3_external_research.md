# H3 — external research digest (2026-11-24), with sources

Everything below is from published H3 material, not inference. Numbers in
[brackets] are the source's own calibration values and are now our gates.

## Sources
- MiniMax local-deploy guide: https://platform.minimax.io/docs/guides/local-deploy-h3
- ComfyUI guide: https://docs.comfy.org/tutorials/video/minimax/minimax-h3
- vllm.cpp H3 spec (very detailed, gate-by-gate): https://github.com/localai-org/vllm.cpp/blob/main/.agents/specs/minimax-h3.md
- vLLM-Omni packed_sequence API: https://docs.vllm.ai/projects/vllm-omni/en/stable/api/vllm_omni/diffusion/models/minimax_h3/packed_sequence/
- AMD day-0 article: https://www.amd.com/en/developer/resources/technical-articles/2026/day-0-support-for-minimax-h3-on-amd-gpus.html
- Diffusers pipeline: https://huggingface.co/docs/diffusers/main/en/api/pipelines/minimax_h3
- vLLM-Omni ConvRot: https://docs.vllm.ai/projects/vllm-omni/en/latest/user_guide/quantization/convrot/

## Confirmed architecture (matches what we implemented)
- 50 blocks + 2 token-refiner layers, H=5376, 56 heads × 128 (=7168), FFN 14336,
  SwiGLU fused [gate; up], video latent 24ch, audio latent 32ch, patch (1,2,2)
  → video row width 96, text dim 5120, RoPE rotates 6×16 = 96 of 128 dims.
- `adaln_out_features = 18*5376` = 6 vectors × 3 modalities; row select
  `combined_indices = inverse_indices*3 + token_tags.clamp(min=0)`.
- Packed varlen **non-causal** attention, `cu_seqlens = {0, used, seq_len}`
  (content doc + 64-alignment pad doc; pad rows isolated).
- 12 params + the RoPE buffer stay **FP32**: both patch projections, both
  time-embedder projections, both final output heads. The rest is BF16.
- Pruned/curve checkpoints: `adaln_t_table [1025, 8]`, `adaln_proj` in_features 8,
  **no SiLU** before the AdaLN linear, `t = 1 - sigma`.
- Scheduler: **Euler-ancestral, eta 0** (flow matching), video shift 12, audio
  shift 3; `rf_v_to_x0` conversion. CFG-distilled → no negative branch.
- Denoise-loop invariants: pinned conditioning rows are **re-pinned every step**;
  targets advance; everything finite.
- Duration snaps to the **17n + 5** frame lattice at 24 FPS; canvas 768 short edge,
  multiples of 32 (1344×768 native 16:9). ComfyUI template default: **20 steps**
  (the API default is 50).

## Coherence gates the vllm.cpp lane uses (adopt these)
| measure | white/broken | real encode | coherent |
|---|---|---|---|
| VAE-input latent adjacent-cell cosine | 0.06 white | 0.789 a real encode | 0.89+ |
| period-16 seam ratio on a decoded frame | 2.28 = known-broken lattice | — | 1.15–1.19 clean |

Measured on our renders:
| render | adjacent cos (dw/dh/dt) | seam ratio |
|---|---|---|
| v4 20-step WITH per-block RMS=2.0 renorm | 0.189 / 0.226 / 0.279 | 5.667 |
| v5 4-step, renorm removed | 0.408 / 0.448 / 0.807 | 1.852 |
| reference decode of the same latent | — | 1.852 (identical ⇒ our VAE path is right) |

## Things we had already gotten right / were not the bug
- `post_quant_conv` (Conv3d 24→24, 1×1×1, OUTSIDE ViT3DDecoder) — we apply it in
  `wubumm_h3_vae_st.c`; the checkpoint ships it under `post_quant_conv.*`.
- ConvRot INT8 (per-output-channel scales + Hadamard-256 on activations) — our
  C11 dequant matches comfy_kitchen bit-for-bit (cos 1.0000000, 2.4e-7).
- Audio VAE: DAC/BigVGAN 32 kHz stereo; legacy `weight_g`/`weight_v` weight-norm
  spelling in the shipped file (we strip it).

## Still open against the spec
- Our clip is 28 frames (T=7) — **not on the 17n+5 lattice** (22, 39, 56 …).
- Our canvas is 448×256, far below the 768-short-edge training distribution.
- The engine's sampler may not be plain Euler (reference: euler-ancestral eta 0).
- No padding rows — harmless given non-causal attention over one content document,
  but it means our N differs from the reference's packed length for the same clip.
