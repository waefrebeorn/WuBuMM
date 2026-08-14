# WuBuMM RESEARCH MAP

> Navigation index for WuBuMM research. Mirrors the WuBuRVC knowledge/
> convention (25 files there). Every research file lives in knowledge/.
> Status: 2026-08-14.

## Native kernels (src/) — build `bash build_c11.sh test`

| File | Status | Tests | Notes |
|------|--------|-------|-------|
| `wubumm_nf4.c` | ✅ | 4 | NF4 dequant, 16 inverse-CDF levels |
| `wubumm_h3norm.c` | ✅ | 4 | H3 hyperbolic act, tanf→tanhf fixed |
| `wubumm_mmrope.c` | ✅ | 4 | 3D MM-RoPE |
| `wubumm_patchembed.c` | ✅ | 7 | ViT patch embedding |
| `wubumm_matmul.c` | ✅ | 4 | AVX2 F32+NF4 gemv + bias |
| `wubumm_rmsnorm.c` | ✅ | 6 | AVX2 RMSNorm |
| `wubumm_gqa.c` | ✅ | 6 | Qwen3 GQA decode attention (AVX2), grouped KV sharing |
| `wubumm_qwen3.c` | ✅ | 4 | **WuBuMM engine**: Qwen3 block forward (RMSNorm+GQA+SiLU FFN), Music3 8B LLM unit, F32+BF16 |
| `wubumm_flowblock.c` | ✅ | 7 | **Music3 flow-matching transformer block** (DiT pre-norm, gated SiLU FFN), F32+BF16, real weights 12-14 ms/step |
| `wubumm_model.c` | ✅ | — | Full 36-layer model + logits; F32 + BF16 init; real-8B autoregressive gen |
| `wubumm_st.c` | ✅ | 4 | safetensors reader (mmap, F32/BF16/NF4, 64-bit, dtype-fix) |
| `wubumm_folded.c` | ✅ | 10 | AVX2 folded sin/cos/exp/SiLU — **6.6x faster than libm** |
| `wubumm_fused.c` | ✅ | 4+bench | Fused QKV (1→3 gemv), fused norm+residual, online attention O(n) mem |
| `wubumm_teacache.c` | ✅ | unit | Adaptive step skipping for flow matching (2-3x speedup) |
| `wubumm_q2k.c` | ✅ | 4 | Q2_K dequantize + reference GEMV |
| `wubumm_q2k_fast.c` | ✅ | 2+bench | **Q2_K GEMV staying in quantized space** — 1.82x faster, 12x less memory |
| `wubumm_q2k_simd.c` | ✅ | vs ref | AVX2-native Q2_K GEMV (no dequantize-to-fp32) |
| `wubumm_repack.c` | ✅ | unit | Cache-blocked weight repacking at load (BM=64, BK=256) |
| `wubumm_snake.c` | ✅ | 3 | Snake activation for vocoder (max diff 3e-7) |
| `wubumm_music3.c` | ✅ | — | Full E2E pipeline: LLM → flow matching → TeaCache → latent |
| `wubumm_vocoder.c` | ✅ | — | Conv-upsampling vocoder (RVQ→44.1kHz audio) |
| `wubumm_speculate.c` | ✅ | unit | Speculative decoding for Qwen3 8B (1.5-2x token gen) |
| `wubumm_gguf.c` | ✅ | 1+real | **GGUF reader**: opens 7.6GB H3 file, Q2_K dequant, 532 tensors |

## Research files (knowledge/)

| File | Content |
|------|---------|
| `KERNEL_RESEARCH_BASE.md` | The 5 speed pillars (folded poly, conv microkernel, Vulkan sync/fusion/staging, 5-way backend, memory/layout) + roadmap |
| `ARCHITECTURE_REFERENCE.md` | Exact component map of both models (weights, classes, kernel targets) |
| `ENGINE.md` | **Engine architecture, verification table, optimization story, testing philosophy** |
| `HARDWARE_TRUTH_OPTIMIZATION.md` | Zen 2 / Turing hardware-truth tuning (measured: BF16, OpenMP, vector-width, FP16-not-BF16 on GPU) |
| `KEVIN_BACON_25_MORE.md` | 7-step cascade → 29 more improvements (devil's-advocated) |

## New modules (2026-08-14 wave)

| File | Status | Tests | Notes |
|------|--------|-------|-------|
| `wubumm_fused.c` | ✅ | 4/4 + bench | Fused QKV (1 gemv→3), fused norm+residual, online attention (O(n) mem) |
| `wubumm_teacache.c` | ✅ | unit | Adaptive step skipping for flow matching (2-3x speedup) |
| `wubumm_q2k_simd.c` | ✅ | vs ref | AVX2-native Q2_K GEMV (no dequantize-to-fp32) |
| `wubumm_repack.c` | ✅ | unit | Cache-blocked weight repacking at load time (BM=64, BK=256) |
| `wubumm_speculate.c` | ✅ | unit | Speculative decoding for Qwen3 8B (1.5-2x token gen) |
| `wubumm_music3.c` | 🔨 | — | Full E2E pipeline: LLM → flow matching → TeaCache → latent |

## Priority (P0 = fastest win)
1. ~~**Full 36-block transformer assembly**~~ ✅ DONE
2. ~~**Flow-matching sampling**~~ ✅ DONE (wubumm_sampler)
3. ~~**AVX2 folded sin/cos/exp**~~ ✅ DONE (wubumm_folded, 6.6x)
4. ~~**Qwen3 GQA attention**~~ ✅ DONE (wubumm_gqa + OpenMP)
5. **Flow-VAE decoder (vocoder)** — final 32kHz WAV out. NEXT.
6. **Fused QKV in flowmodel** — replace 3x gemv with wubumm_fused_qkv_bf16
7. **Online attention in flowmodel** — replace O(n²) scores with wubumm_fused_online_attention
8. **TeaCache integration** — plug into Music3 E2E pipeline
9. **Q2_K SIMD for H3** — use wubumm_q2k_gemv_simd for the 7.6GB H3 model
10. **Weight repacking** — repack all BF16 weights at load for cache efficiency

## Cross-repo debt
- wubuwizard `wubu_h3_norm.c` tanf→tanhf bug (fixed in WuBuMM, flagged to main dev).
- WuBuRVC Vulkan re-uploads 110MB weights per chunk — device-local staging is the fix.

## DAV Tokenizer (dav.pth) — reverse-engineered 2026-08-14

The `dav.pth` file (480MB) contains the COMPLETE audio tokenizer that MiniMax
didn't document separately. Architecture reverse-engineered from weight shapes:

**Encoder** (audio → latent, stride=8192):
- gated_conv(1→64, k=7) → 3×res_snake(64) + downsample(64→128, s=4) →
- 3×res_snake(128) + downsample(128→256, s=8) →
- 3×res_snake(256) + downsample(256→512, s=16) →
- 3×res_snake(512) + downsample(512→1024, s=16) →
- Snake(1024) → gated_conv(1024→1024, k=3)

**Flow** (4 steps, normalizes latent distribution):
- Each: pre(64→256, groups=2) → 4×(attn/FFN + layer_norm) → post(256→32, symmetric)

**Key discoveries**:
- Gated conv: depthwise 1×1 gate (groups=C_in), NOT channel-wise scaling
- Flow: groups=2 processes 64ch latent as 2×32ch groups
- Post: symmetric — same 32ch output added to both halves of z
- Res units: 3 per block (not 4!), with a standalone Snake at block.3
- Downsample: conv1d stride > 1 (NOT transposed conv)

**Verification**: 96000 samples (4s × 24kHz) → 8 frames × 64-dim latent ✅

This enables: fine-tuning on custom music, teacher forcing, audio→latent→audio.
