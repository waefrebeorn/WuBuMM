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

## Research files (knowledge/)

| File | Content |
|------|---------|
| `KERNEL_RESEARCH_BASE.md` | The 5 speed pillars (folded poly, conv microkernel, Vulkan sync/fusion/staging, 5-way backend, memory/layout) + roadmap |
| `ARCHITECTURE_REFERENCE.md` | Exact component map of both models (weights, classes, kernel targets) |
| `ENGINE.md` | **Engine architecture, verification table, optimization story, testing philosophy** |
| `HARDWARE_TRUTH_OPTIMIZATION.md` | Zen 2 / Turing hardware-truth tuning (measured: BF16, OpenMP, vector-width, FP16-not-BF16 on GPU) |
| `KEVIN_BACON_25_MORE.md` | 7-step cascade → 29 more improvements (devil's-advocated) |

## Priority (P0 = fastest win)
1. **Full 36-block transformer assembly** — all 36 flow blocks + proj_in/preprocess_conv + time_embed (the denoiser end-to-end).
2. **Flow-matching sampling** — Euler steps over the latent (noise conditioning).
3. **AVX2 folded sin/cos/exp** — vocoder + scheduler + snake hot path. Biggest scalar win.
4. **Qwen3 GQA attention** — the 8B LLM is the Music3 bottleneck (single-threaded still; needs the OpenMP treatment on the FFN).
5. **Flow-VAE decoder (vocoder)** — final 32kHz WAV out.

## Cross-repo debt
- wubuwizard `wubu_h3_norm.c` tanf→tanhf bug (fixed in WuBuMM, flagged to main dev).
- WuBuRVC Vulkan re-uploads 110MB weights per chunk — device-local staging is the fix.
