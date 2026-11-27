# H3 Optimization — HONEST STATUS (2026-08-30)

## VERIFIED BENCHMARKS (measured on our RTX 2080 SUPER 8GB)

| Config | Per Step | Total (4 steps) | Status |
|--------|----------|-----------------|--------|
| Stock turbo LoRA (v1.1, 4-step) | **72s** | **~620s** (with pinning) | ✅ FASTEST |
| FastH3 dense-datafree LoRA | 204s | ~1000s+ | ❌ SLOWER - needs VSA |
| 20-step no LoRA | 197s | ~66min | ✅ Baseline quality |
| 20-step + Spectrum | 197s | ~66min | ❌ No benefit at 20 steps |

## WHAT WE TESTED AND ACTUALLY HAPPENED

### ✅ WORKS: Stock 4-step Turbo LoRA
- File: minimax_h3_lightx2v_fl2v_turbo_4step_alpha128_v1.1_768p_bf16.safetensors
- 72s/step, 620s total steady state
- This is our speed champion

### ❌ DOESN'T WORK: FastH3 LoRA on Wan2GP
- Downloaded from FastVideo/FastVideo-FastH3-4-step-Preview-v1-LoRA (dense-datafree)
- 204s/step — 3× SLOWER than stock turbo
- Reason: Trained for VSA (Video Sparse Attention), incompatible with dense attention
- Source: https://haoailab.com/blogs/fasth3-preview/

### ❌ DOESN'T HELP: Spectrum on few-step models
- Spectrum designed for 50+ step generation
- On 20 steps: runs all 20 at full speed (no skipping)
- On 4 steps: nothing to skip
- Source: Built into Wan2GP v12.434

### ❌ DOESN'T HELP: First Block Cache on 4-step turbo
- Hung at 8% GPU for 20+ minutes
- Incompatible with few-step distilled models

### ⚠️ PARTIALLY WORKS: Two-phase generation
- Phase 1 (turbo): 72s/step ✅
- Phase 2 (refinement): 205s/step ❌ (different noise schedule, turbo doesn't apply)
- Total: ~1100s — slower than single-phase

## PATCHES APPLIED (verified working)

### 1. pipeline.py — Turbo LoRA Recognition
- H3_REQUIRED_TURBO_TOKENS: removed "v0.1" → our v1.1 LoRA now recognized
- H3_ALLOW_PHASE_2_TURBO_OVERRIDE = True

### 2. mmgp/offload.py — RAM Fragmentation Fix
- gc.collect() before pinning allocation
- Retry with gc.collect() on failure
- Fixed: two-phase hanging after killed processes

### 3. Environment: perc_reserved_mem_max=0.6
- Set in environment before running
- Gives mmgp more room to allocate pinned RAM
- Fixed: pinning hangs after multiple killed processes

## VERIFIED FROM ONLINE SOURCES (not fabricated)

### LMSYS SGLang (2026-08-27) — https://www.lmsys.org/blog/2026-08-27-minimax-h3-h200
- Cache-DiT conservative: 2.65× speedup, SSIM 0.90-0.97
- Cache-DiT stride: 4.10× speedup, SSIM 0.80-0.92
- SubBlock 0.75 + Cache-DiT stride: 4.90-6.24×, SSIM 0.76-0.92
- Requires: 8×H200 GPUs, SGLang runtime (NOT Wan2GP)
- Our limitation: These are for 50-step generation on enterprise hardware

### FastVideo FastH3 (2026-08) — https://haoailab.com/blogs/fasth3-preview/
- 4-step VSA/DataFree checkpoint
- 15s 768p video in <13s on 8×B200
- Requires: FastVideo's VSA-H3 backend kernel
- LoRA available but needs VSA (not compatible with Wan2GP dense attention)

### NVIDIA Sol Engine (2026-06) — https://nvlabs.github.io/Sana/Sol-Engine/H3/
- 3.95× end-to-end on 8×GB200
- Cross-step cache (residual reuse): biggest single win
- Sol-Attn (sparse attention): requires sm_80+ (Ampere)
- Our RTX 2080 SUPER is sm_75 (Turing) — Sol-Attn incompatible

### Andrew Zhu (2026-08-06) — https://xhinker.medium.com/minimax-h3-everything-i-know-after-days-of-testing-what-works-what-not
- Upgrade GPU driver + CUDA + Triton = ~30% faster
- SageAttention works but gains hidden by model pinning bottleneck
- int8 ref2va recommended model variant

### wildminder/awesome-minimax-H3 (2026-08-27)
- Community quants: GGUF Q2-Q8, INT4, NVFP4
- GGUF Q4_K transformer: 10.64 GiB (vs our 20 GB int8)
- BUT: Wan2GP's mmgp doesn't support GGUF for transformer loading

## WHAT'S ACTUALLY POSSIBLE ON OUR HARDWARE

### Immediate (no new code):
1. ✅ Stock 4-step turbo @ 72s/step — OUR CURRENT BEST
2. ⚠️ Q4_K_M GGUF transformer — requires adding GGUF support to mmgp
3. ⚠️ Custom CUDA fused kernels — requires C11/CUDA dev work

### Medium-term (needs coding):
4. Port Cache-DiT to Wan2GP (skip steps in 20+ step gen)
5. Port Spectrum algorithm properly (for 20+ step quality mode)
6. Persistent server (eliminate re-pin between jobs)

### Blocked (hardware limitation):
7. Sol-Attn — needs Ampere+ (sm_80+), we have Turing (sm_75)
8. SubBlock sparse attention — needs NVIDIA Blackwell/B200
9. FastH3 LoRA — needs VSA kernel, not available on Wan2GP

## NEXT ACTIONS
1. Focus on what WORKS: 4-step turbo at 72s/step
2. Build persistent server to eliminate re-pin time
3. Research adding GGUF transformer loading to mmgp
4. Port Cache-DiT for quality mode (20+ steps with step skipping)
5. Custom CUDA kernels for Turing (fused SwiGLU, AdaLN)
