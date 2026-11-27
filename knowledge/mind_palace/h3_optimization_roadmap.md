# H3 Optimization Roadmap — VERIFIED RESEARCH (2026-08-30)

## SOURCES (all verified, not fabricated)
1. LMSYS SGLang Diffusion Team (2026-08-27): "MiniMax-H3 on 8×H200" — https://www.lmsys.org/blog/2026-08-27-minimax-h3-h200
2. FastVideo / Hao AI Lab (2026-08): "FastH3 Preview v1" — https://haoailab.com/blogs/fasth3-preview/
3. NVIDIA Sol Engine (2026-06): "Deploy MiniMax-H3 with Sol Engine" — https://nvlabs.github.io/Sana/Sol-Engine/H3/
4. Andrew Zhu / xhinker (2026-08-06): "MiniMax H3: Everything I Know" — https://xhinker.medium.com/minimax-h3-everything-i-know-after-days-of-testing-what-works-what-not-648e4df78128
5. wildminder/awesome-minimax-H3 (2026-08-27): https://github.com/wildminder/awesome-minimax-H3
6. Cache-DiT docs: https://docs.vllm.ai/projects/vllm-omni/en/latest/user_guide/diffusion/cache_acceleration/cache_dit/

---

## VERIFIED OPTIMIZATION TECHNIQUES

### 1. Cache-DiT (Cross-Step Cache) — UP TO 2.99× LOSSLESS QUALITY
- Source: LMSYS benchmark, Cache-DiT team
- What: Reuses transformer block outputs between denoising steps when residual change < threshold
- Modes:
  - Conservative (RDT=0.04, max 1 cached): 2.65× speedup, SSIM 0.90-0.97
  - Stride (RDT=0.08, max 3 cached): 4.10× speedup, SSIM 0.80-0.92
- Status: Built into Wan2GP v12.434+ as "First Block Cache" and "Spectrum"
- Our test: First Block Cache on 4-step turbo = HUNG (incompatible with few-step models)
- Action: Need to test Spectrum mode (different algorithm than First Block Cache)

### 2. SubBlock Sparse Attention — UP TO 2.85× ADDITIONAL
- Source: LMSYS benchmark, NVIDIA
- What: Skips attention blocks with contribution below threshold (0.75 or 0.80)
- Combined with Cache-DiT stride: UP TO 6.24× total (SSIM 0.85-0.91)
- Status: NOT available on Turing (sm_75) — requires Ampere+ for Sol-Attn
- Alternative: SageAttention (installed, but no speedup due to pinning bottleneck)

### 3. FastH3 (4-Step Sparse Distilled) — 14× ON BLACKWELL
- Source: FastVideo / Hao AI Lab / NVIDIA FastGen
- What: Post-trained H3 for 4-step generation with VSA (Video Sparse Attention)
- Checkpoint: FastVideo/FastVideo-FastH3-4-step-Preview-v1-VSA-DataFree
- Requires: FastVideo's VSA-H3 backend (NOT compatible with Wan2GP directly)
- Action: Port the LoRA to Wan2GP (pre-extracted LoRA available)

### 4. Fused Kernels — 2-12× ON INDIVIDUAL OPERATORS
- Source: LMSYS SGLang
- What: Fused AdaLN + gated residuals + SwiGLU + QK RMSNorm with 3D RoPE
- SwiGLU: 3.46× speedup (364.5μs → 105.2μs)
- Status: SGLang-only, NOT in Wan2GP
- Action: Port to custom CUDA kernels for Wan2GP

### 5. GGUF Quantization — 2× FASTER LOADING
- Source: wildminder/awesome-minimax-H3, Wan2GP docs
- What: Q4_K_M GGUF transformer (11.42 GB vs 21 GB int8)
- Wan2GP already supports GGUF for H3 (config exists)
- Action: Switch transformer to Q4_K_M GGUF, keep others same

### 6. Model Pinning Optimization — ELIMINATES 8-MIN RE-PIN
- Source: Our own testing
- What: Persistent server that keeps model loaded in RAM
- Status: Server written (tools/h3_gpu_server.py), needs testing with gc.collect fix
- mmgp patch applied: gc.collect() before pinning + retry on failure

---

## ACTION PLAN (Priority Order)

### P0: Test Spectrum Mode (Built-in, Immediate)
- Wan2GP has Spectrum step skipping built in
- Different from First Block Cache (which hung)
- Uses Chebyshev ridge regression for hidden state forecasting
- Expected: ~2× fewer transformer evaluations on 20-step models
- On 4-step turbo: may not help (too few steps to skip)

### P1: Switch to Q4_K_M GGUF Transformer
- Cuts model size from 21GB → 11.42GB
- Pinning time should drop from ~8min to ~4min
- Quality: minimal (Q4 is near-lossless for transformers)
- Need to: Add GGUF variant to Wan2GP model config JSON

### P2: Port FastH3 LoRA to Wan2GP
- Pre-extracted LoRA available at FastVideo/FastVideo-FastH3-4-step-Preview-v1-LoRA
- Trained for 4-step generation with VSA
- May work with Wan2GP's standard attention (quality tradeoff)
- Need to: Download LoRA, test with our pipeline

### P3: Implement Cache-DiT Properly
- Cache-DiT is built into Wan2GP but needs proper configuration
- Parameters: Fn=1, Bn=0, 4 warmup steps, RDT threshold, max consecutive
- Need to find the API parameters for submit_task

### P4: Custom CUDA Kernels (C11)
- Port SGLang fused kernels to custom CUDA
- Target: SwiGLU fusion, AdaLN fusion, QK RMSNorm + 3D RoPE
- Requires: CUDA toolkit, Turing-compatible kernels
- Long-term: biggest per-step speedup available

### P5: Persistent Server with Model Keep-Alive
- Eliminate re-pin between jobs
- mmgp gc.collect patch should fix the hanging issue
- Need to verify with multi-job pipeline test

---

## CURRENT BENCHMARKS (OUR MEASUREMENTS)

| Config | Time | Notes |
|--------|------|-------|
| Single-phase 4-step turbo | 620s | 72s/step, FASTEST |
| Two-phase (no turbo) | 1272s | Phase 2 at 205s/step |
| Two-phase (turbo phase 1 only) | ~1100s | Phase 1 at 72s/step, phase 2 at 205s/step |

## TARGET: Single-phase 4-step + Cache-DiT
- If Cache-DiT skips 30% of computations: ~434s target
- If Q4 GGUF cuts pinning to 4min first run: ~500s first run, ~380s steady
