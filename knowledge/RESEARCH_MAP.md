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
| `wubumm_qwen3.c` | ✅ | 4 | **WuBuMM engine**: Qwen3 block forward (RMSNorm+GQA+SiLU FFN), Music3 8B LLM unit |
| `wubumm_folded.c` | ✅ | 10 | AVX2 folded sin/cos/exp/SiLU — **6.6x faster than libm** |

## Research files (knowledge/)

| File | Content |
|------|---------|
| `KERNEL_RESEARCH_BASE.md` | The 5 speed pillars (folded poly, conv microkernel, Vulkan sync/fusion/staging, 5-way backend, memory/layout) + roadmap |
| `ARCHITECTURE_REFERENCE.md` | Exact component map of both models (weights, classes, kernel targets) |

## Priority (P0 = fastest win)
1. **AVX2 folded sin/cos/exp** — vocoder + scheduler + snake hot path. Biggest scalar win.
2. **Qwen3 GQA attention** — the 8B LLM is the Music3 bottleneck.
3. **Vulkan conv1d/convT1d** — from WuBuRVC, for vocoder + VAEs.
4. Flow-matching transformer block — Music3's 2.4B denoiser.
5. Flow-VAE decoder (vocoder).

## Cross-repo debt
- wubuwizard `wubu_h3_norm.c` tanf→tanhf bug (fixed in WuBuMM, flagged to main dev).
- WuBuRVC Vulkan re-uploads 110MB weights per chunk — device-local staging is the fix.
