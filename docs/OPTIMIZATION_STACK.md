# WuBuMM optimization stack — what "do everything in WuBuMM" requires

Research date 2026-11-29. Sources are public papers/repos; each row states the *mechanism* so we can
rebuild it in C11 rather than vendor a Python package. Rule: we own the math, we measure the delta,
and any technique that changes output is gated behind a switch with a documented quality cost.

## 1. Speed LoRAs (workflow-changing, highest leverage)

| thing | mechanism | numbers | WuBuMM action |
|---|---|---|---|
| lightx2v 4-step distill (Wan2.1/2.2) | CFG + step distillation baked into a LoRA | 4 steps vs 20-40; 2-3x; ranks 4/8/16/32/64/128/256, rank32 recommended | LoRA load + **merge at load**: `W' = W + (alpha/r)·B·A`. Needs per-expert application (Wan2.2 has high-noise + low-noise pairs) |
| denoising step list | distilled LoRAs expect a specific sigma schedule | `[1000, 750, 500, 250]` | our sampler must accept an explicit step list, not just N-steps-uniform |
| 2-step preview LoRAs | aggressive distill for previews | ~37 s vs ~89 s at 512x848 | same path as above, lower rank, flagged preview-only |

Implementation notes: LoRA is two small matmuls per layer; merging is a one-time load cost and keeps
the hot loop unchanged (no speed penalty at inference). For MoE models apply the pair per expert.

## 2. Training-free caching (biggest speed win, no new weights)

Change-proxy gating: skip a block's recompute when the residual stream hasn't moved much.

| method | venue | speedup | fidelity |
|---|---|---|---|
| TeaCache | 2024/25 | 2.1-3.6x | baseline for comparisons |
| MagCache | 2025 | 2.3-2.6x | better SSIM than TeaCache at matched speed |
| D3-Cache (dynamic mode decomposition) | 2026 | 2.59-3.78x | SSIM 0.855 vs TeaCache 0.736, LPIPS 0.111 vs 0.232 |
| BWCache (block-wise) | ICLR 2026 | up to 2.6x | beats TeaCache/PAB on Open-Sora |
| SeaCache (spectral evolution) | CVPR 2026 | ~1.8x | FLUX.1-dev PSNR 27.2 vs TeaCache 20.8 |
| EpaCache (error-propagation aware) | 2026 | 2.63x (HunyuanVideo) | SSIM 0.905 |
| FastCache / AdaCorrection | ICIP 2026 oral | up to 4.5x (FLUX schnell) | training-free, 1.6x on Flux.1 |

WuBuMM action: implement **one** cache interface with pluggable proxy — start with the first-block
residual L1 proxy (simplest, already 1.9x in the literature), then the Taylor/D3 predictor. Cache the
block output tensor per step; a skip is a memcpy, not a compute. Keep it off by default until the
per-model threshold is calibrated against full-step output.

## 3. Tiny autoencoders (preview decode)

| model | shadows | size | decode | quality vs full VAE |
|---|---|---|---|---|
| TAESD / TAESDXL | SD1.x / SDXL | 4.9 MB | ~ms | softens fine detail |
| TAEF1 | FLUX.1 VAE | ~4 MB | 29 ms vs 300 ms (10x) | SSIM 0.94 |
| TAEF2 | FLUX.2 Klein VAE | ~4 MB | 30 ms vs 270 ms (8.7x), 0.59 GB vs 2.80 GB peak | SSIM 0.960 / LPIPS 0.057 |
| taew2.1 | Wan 2.1 VAE | few MB | fast | preview only |

Caveat that matters for video: tiny AEs **flicker across frames** because they invent detail per
frame. Use them for live preview inside the denoise loop; the final decode must be the full VAE.
WuBuMM already has TAE wiring for H3 — the gap is the FLUX/Wan families.

## 4. Attention precision (own kernel, not their library)

- SageAttention 1/2/3: INT8 then FP4 for `Q·K^T`, per-block scaling + outlier smoothing, FP16 accum.
- Reported: 2-3x on RTX 4090 vs PyTorch, up to 5x vs FlashAttention on RTX 5090; end-to-end quality
  loss "negligible" on CogVideoX/Hunyuan/Mochi/Flux/SD3.5.
- Attn-QAT (2026) shows plain FP4 *does* cost video quality on Wan2.1 14B (overall 0.7968 vs 0.8335
  BF16) and QAT recovers it (0.8279). So **FP4 without QAT is a quality gamble** on video.
- Critical caveat measured by InvokeAI: on **GGUF** models much of each step is dequantization, so
  attention gains shrink (and at 1280x720 with a 24 GB card SageAttention made denoising *slower*,
  293 s -> 662 s, from memory pressure).

WuBuMM action: INT8 `Q·K^T` with per-row scaling is the safe, portable win for our Vulkan path;
FP4 only with a quality gate we measure ourselves.

## 5. What "all things" also means (capability surface still missing)

Beyond the four above, parity with a ComfyUI-class workflow needs:

1. LoRA: load, merge, per-layer strength, per-expert (MoE) pairs
2. Samplers: euler/lcm/unipc/dpm++ with explicit sigma lists, CFG and CFG-distilled (=1.0) paths
3. ControlNet / IP-Adapter / reference-conditioning injection at named layers
4. Upscalers: Real-ESRGAN, GFPGAN/CodeFormer faces
5. Text encoders: CLIP-L/G, T5-XXL, Qwen text — with tokenizer parity (we have Qwen3 already)
6. VAE encode (img2vid, img2img) as well as decode
7. Tiled VAE decode for large frames at low VRAM (bounded receptive field needed for clean seams)
8. Inpainting/masking, and video frame-interpolation (RIFE/FILM class)

## 6. Priority order for WuBuMM

1. **LoRA merge + sigma-list sampler** — unlocks 4-step models immediately, no runtime cost
2. **TAE preview decode** — cheap, huge perceived-speed win during generation
3. **One cache interface** (first-block proxy) behind a switch — 1.9-2.6x when calibrated
4. **INT8 attention `Q·K^T`** — verify 1:1 against FP32 reference at our tolerances before enabling
5. Tiled VAE decode, then upscalers, then ControlNet-class conditioning

## 7. Non-negotiable measurement rules

- Every technique ships with a **switch** and a measured delta vs the unoptimized path.
- "Lossless" claims from papers are for *their* models and metrics; we re-measure on our checkpoints.
- A cache that skips compute is only correct if we can show cos-similarity vs full-step output at the
  same step count — the same standard we applied to Kokoro and the H3 VAE.
