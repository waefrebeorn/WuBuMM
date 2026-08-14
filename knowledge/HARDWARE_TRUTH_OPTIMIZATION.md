# WuBuMM HARDWARE-TRUTH OPTIMIZATION — Zen 2 (Ryzen 5 3600) + Turing (RTX 2080 Super)

Researched 2026-08-14. Each finding tagged with source-check and whether it was
applied. Empirical > assumption: every claimed speedup measured on the real rig.

## CPU: AMD Ryzen 5 3600 (Zen 2, 6c/12t, 3.6 GHz, 32 MB L3)

### 1. Vector width = 256-bit, NO AVX-512  [✅ Verified — docs.discoverer.bg/zen2]
Zen 2 supports AVX2 only. Optimal vector width is 256-bit (8 floats), matching
the dual 256-bit FMA units per core.
- RECOMMENDED by guide: `-march=znver2 -mprefer-vector-width=256 -mfma`
- MEASURED on our gemv (BF16+OMP): `-mavx2 -mfma` = 0.70 ms, `-march=znver2` = 0.85 ms
- **CONCLUSION: the guide's own warning applies — for BANDWIDTH-bound kernels,
  forcing explicit vector scheduling HURTS. We keep `-mavx2 -mfma` at -O2.**
  Compute-bound kernels (dot/FMA) get 5.6x from AVX2 FMA; bandwidth-bound gemv
  does NOT benefit from wider/wider-scheduled vectors. ✅ Applied (kept as-is)

### 2. Memory alignment → up to 6.58x  [🟡 Verified — guide §9]
64-byte-aligned buffers enable full-width loads and avoid cache-line splits.
Our weights come from mmap'd safetensors (not necessarily aligned). Hot gemv
uses `_mm256_loadu_ps` (unaligned). 
- **Action: keep unaligned loads (safe); align the per-call workspaces.** The
  per-call NF4 dequant malloc was already replaced with a thread-local reused
  buffer. ✅ Applied (thread-local reuse, kills per-token malloc)

### 3. Memory-bound vs compute-bound split  [✅ Verified — guide §"Vector width"]
Zen 2's scalar path is highly optimized; forcing AVX2 intrinsics on
BANDWIDTH-bound code is 1.2-1.4x SLOWER than compiler-auto-vectorized scalar.
- gemv (FFN, lm_head) = memory-bound (reads 2 bytes/weight) -> use SIMD FMA +
  OpenMP threading, but don't over-force vectorization.
- dot product at L1/L2 = compute-bound -> AVX2 FMA = 5.8x.

### 4. GEMM cache blocking / register tiling  [✅ Verified — salykova.github.io/gemm-cpu]
BLIS-style: tile for L3 (nc), L2 (kc), L1 (mc); pack A column-major, B row-major;
micro-kernel with mR x nR accumulator tile (16 YMM regs, e.g. 8x8).
- Our FFN is a GEMV (M=12288, K=4096), not a dense GEMM: each output row is an
  independent dot. OpenMP over M is the right parallelization (no tiling needed).
- For a true GEMM (e.g. batch attention over many tokens) tiling would apply.
  ✅ Documented, not yet needed (gemv-dominated).

### 5. `_Thread_local` workspace reuse  [✅ Applied]
NF4 gemv allocated a K-float buffer every call. Replaced with a thread-local
reused buffer grown once. Kills per-token malloc in the hot inference path.

### 6. SIMD/shared row-dot for mt  [✅ Applied — BUG FIX + determinism]
The OpenMP gemv_bf16_mt used a SCALAR inner loop while single-threaded used SIMD.
- Bug: different FP accumulation order -> mt results differed from single-thread
  (maxdiff 1.1e-3) — caught by the differential harness.
- Fix: extract `bf16_row_dot` (SIMD), use it in BOTH paths -> bit-identical
  (maxdiff 0.000e+00) AND faster (mt now uses SIMD too).

## GPU: NVIDIA RTX 2080 Super (Turing, sm_75)

### 7. FP16 tensor cores YES, BF16 NO  [✅ Verified — ai-muninn.com, TensorRT docs]
Turing (sm_75) has fp16 tensor cores but NO bf16 tensor cores (bf16 arrived
with Ampere). A bf16 checkpoint on Turing falls back to fp32 (3.4x slower).
- **GPU path rule: use FP16, never BF16, on the 2080 Super.**
- Our CPU engine uses BF16 (correct for CPU, halves memory traffic). If/when we
  add a CUDA/Vulkan GPU GEMM path, weights must convert to FP16 for tensor cores.

## Test strategy: "debugging is only as fast as the testing process"

### 8. Differential test harness  [✅ Applied — tools/diff_test.c]
- Every kernel runs against a known-correct SCALAR reference (double-accumulate)
  on odd-sized random inputs (exercises SIMD tails) with a fixed seed.
- Reports max-abs-diff (accuracy) + pass/fail, per-kernel tolerance.
- CAUGHT a real bug on first run: gemv_bf16_mt non-determinism (1.1e-3).
- Fast: runs in <1s, so the debug loop is tight.

## Verified speedups on the real rig
| Change | Effect |
|---|---|
| BF16 weights (halve memory traffic) | 1.25x single, 1.55x real-gen |
| OpenMP threading over M (6 cores) | ~4.5x over single-thread BF16 |
| BF16 + OpenMP total vs F32 | ~5x |
| `-march=znver2` on bandwidth gemv | -21% (SLOWER — reverted) |
| NF4 thread-local buffer reuse | removes per-token malloc |
| mt shared SIMD row-dot | bit-exact + SIMD speed |

## Sources
- AMD Zen2 Optimization Guide (docs.discoverer.bg/zen2.html)
- Salykova GEMM on CPU (salykova.github.io/gemm-cpu)
- NVIDIA TensorRT Accuracy Considerations
- ai-muninn Turing 2080 Ti fp32-fallback analysis (sm_75 no bf16 tensor cores)
