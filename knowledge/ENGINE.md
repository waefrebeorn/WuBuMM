# WuBuMM ENGINE — C11 native media engine (MiniMax Music3 + H3)

The WuBuDesk native media engine: runs MiniMax's omni-modal generators
(Music3 text→song, H3 text→video) on this rig (Ryzen 5 3600 AVX2, RTX 2080
SUPER sm_75, 64 GB) as fast as we can make them, reusing the C11 kernel work
from wubuwizard and the Vulkan accelerator from wuburvc.

## Two models

| Model | What it does | Runtime | Weights |
|-------|-------------|---------|---------|
| **MiniMax-Music3** | Text+lyrics → 32 kHz stereo song | diffusers ModularPipeline (offload) + **our C11 engine** | `D:\1aivoice\WuBuMM\models\MiniMax-Music3` |
| **MiniMax-H3** | Text → video + audio, 24 fps | stable-diffusion.cpp sd-cli (GGUF) | `D:\1aivoice\WuBuMM\models\MiniMax-H3` |

## Engine layout (split, self-contained — no god headers)

```
src/wubumm_st.c          # safetensors reader (mmap'd, F32/BF16/NF4, 64-bit)
src/wubumm_nf4.c         # NF4 dequant (bitsandbytes inverse-CDF codebook)
src/wubumm_matmul.c      # gemv F32 / BF16 (SIMD) / NF4 / threaded (OpenMP)
src/wubumm_rmsnorm.c     # RMSNorm
src/wubumm_folded.c      # folded SiLU
src/wubumm_gqa.c         # GQA attention (KV cache)
src/wubumm_qwen3.c       # Qwen3 transformer block (the 8B language model)
src/wubumm_model.c       # full model (36 layers) + logits
src/wubumm_flowblock.c   # Music3 flow-matching transformer block (2.4B denoiser)
src/wubumm_h3norm.c      # H3 norm (H3 model)
src/wubumm_mmrope.c      # MiniMax rotary embedding
src/wubumm_patchembed.c  # patch embedding
```

Each module is one responsibility, opaque struct, minimal includes, C11 only.
Builds with `bash build_c11.sh` (all targets documented at the top).

## What is VERIFIED on real weights (Triple-DA)

| Test | Tool | Result |
|------|------|--------|
| Full 8B Qwen3 load + autoregressive gen (F32) | `tools/test_generate.c` | 36 layers, real logits, token chain |
| Full 8B Qwen3 BF16 fast-path gen | `tools/test_generate.c` | same tokens, 1.55x faster |
| Flow-matching transformer block-0 (real weights) | `tools/test_flow_real.c` | d=2048, 14.5 ms/step |
| Safetensors reader (F32/BF16/NF4, 64-bit) | `tools/test_st.c` | all dtypes |
| Unit suite (kernels, blocks, both precisions) | `tools/test_native.c` | 62/62 |
| Differential (kernel vs scalar ref, deterministic) | `tools/diff_test.c` | 6/6 |

## Optimization story (hardware-truth, measured not assumed)

Full detail: `knowledge/HARDWARE_TRUTH_OPTIMIZATION.md`.

- **BF16 weights**: halve memory traffic (memory-bound inference). 1.55x real gen.
- **OpenMP threading over M** (6 cores): ~4.5x over single-thread BF16.
- **BF16 + OpenMP vs F32**: ~5x.
- **Zen 2 = AVX2 256-bit, NO AVX-512.** `-march=znver2 -mprefer-vector-width=256`
  was SLOWER (0.85 vs 0.70 ms) on the bandwidth-bound gemv — reverted. Keep
  `-mavx2 -mfma -O2`.
- **Turing sm_75 = FP16 tensor cores, NO BF16** (BF16 is Ampere+). Any GPU path
  must use FP16, never BF16.
- **Differential harness caught a real bug**: `gemv_bf16_mt` used a scalar loop
  while single-thread used SIMD → 1.1e-3 diff. Fixed by sharing one SIMD
  `bf16_row_dot` → bit-exact (0.0).

## Testing philosophy (boss)

> "Debugging is only as fast as the testing process — as fast as possible with
> high accuracy."

- Differential harness (`tools/diff_test.c`): every kernel vs a known-correct
  scalar reference, odd-sized random inputs (exercises SIMD tails), fixed seed
  (deterministic/reproducible), per-kernel tolerance, fails fast.
- Full suite runs in ~1 second. A regression shows as both a diff spike AND a
  time change.
- Never report "works" without a runtime artifact (Triple-DA standard).

## Run the checks

```bash
bash build_c11.sh all        # unit + differential + bench + real-weight
bash build_c11.sh test       # unit only
bash build_c11.sh diff       # differential only (fast)
bash build_c11.sh bench      # benchmark only
bash build_c11.sh real       # real-weight tests only
```

## Principles (WuBuDesk creed)

- Split, don't monolith. One responsibility per module. No god headers.
- Proper engineering over quick hacks. C11 porting is a reason, not an excuse.
- Fix the broken code — that's always a good move.
- Stop lying about time scale. Agentic work takes minutes. Maximum effort.
- Verify with a runtime artifact, never "it compiles."
- **Stay in quantized space. Dequantize only at the final output.**

## Quantized-first doctrine

**Never dequantize to FP32 unless absolutely unavoidable.** Every kernel
stays in its native quantized space:

| Weight format | Kernel | Technique |
|---------------|--------|-----------|
| BF16 | `wubumm_gemv_bf16_mt` | widen bf16→f32 in-register, FMA |
| Q2_K (2-bit) | `wubumm_q2k_gemv_quantized` | bsums trick: sum(q*x)=Σ_maskN(x) |
| NF4 (4-bit) | `wubumm_gemv_nf4` | codebook lookup per element |
| F32 | `wubumm_gemv_f32` | AVX2 FMA |

Q2_K result: **1.82x faster than FP32 GEMV, 12.2x less memory, max rel error 7.7e-7.**
