# Kevin Bacon SEVEN-STEP CASCADE — WuBuMM 25+ MORE IMPROVEMENTS

> Researched 2026-08-14, 6+ targeted searches. The boss's "seven steps to Kevin
> Bacon" cascade for CPU/GPU performance, applied to WuBuMM's native engine
> (8B Qwen3 LLM + flow-matching transformer). Every item cites its source.
> Status: each = one Triple-DA testable change. We're memory-bandwidth-bound
> (inference), so the biggest wins are PRECISION (BF16) and THREADING.

## The seven steps (WuBuRVC's proven cascade)
conv micro-kernels → GEMM → memory layout → threading → precision → math →
compiler → pipeline. 25+ improvements below, grouped.

---

## A. GEMM (the workhorse — every linear layer)

1. **Register-blocked microkernel (BLIS design)** — accumulate into a
   `__m256 C[mR][nR]` buffer (e.g. 6×2 YMM accumulators), read A row once per
   output block, reuse B in registers. salykova/gemm-cpu confirms this is THE
   kernel shape for peak FP32 FMA throughput. We have single-output gemv;
   a **blocked gemm** (M rows × N cols output in register tiles) replaces it.
   [salykova.github.io/gemm-cpu; siboehm Fast-MMM-on-CPU]
2. **Cache tiling (mc/nc)** — tile for L1/L2/L3: on a modern core,
   `mc≈1024, nc≈1535` hit best. Multi-level tiling means the inner loop reads
   a cache-resident A-tile, never spilling. [salykova; CUTLASS]
3. **Parallelize both packing AND arithmetic** — the weight-packing loops and
   the tile loops both get OpenMP. On >16 cores, nested parallelism (parallelize
   2-3 loops) wins. [salykova §9]
4. **OpenMP `collapse(2)`** on the two inner tile loops — joint parallelization
   beats parallelizing either alone on Ryzen-class parts. [salykova §9]
5. **Weight repacking ONCE at load** — pack weights into the blocked/tiled
   layout at load time; never during inference. Already have this philosophy
   in WuBuRVC (item 12). [XNNPACK "weights cache"]

## B. Memory / layout (bandwidth-bound = king)

6. **BF16 weight storage (THE win)** — inference is memory-bandwidth-bound.
   Keeping weights BF16 (16-bit) **halves memory traffic** vs our current F32.
   BF16 keeps FP32's 8-bit exponent (no overflow, same range) at the cost of
   mantissa precision — ideal for stable inference. [beam.cloud bf16-vs-fp16;
   deepinfra precision-to-quantization]
7. **FP32 accumulation with BF16 weights** — quantize weights to BF16, keep
   activations/accumulators FP32 for stability. The DeepInfra pattern: "int8
   weights + bf16/fp16 activations for stability". [deepinfra]
8. **mmap read-only weights (zero-copy)** — our `wubumm_st` already mmaps; the
   F32 dequant per-tensor should be replaced by **BF16 in-place reads** (no
   copy, no 2x F32 allocation). [llama.cpp pattern]
9. **64-byte cache-line alignment** on all AVX buffers (gemv A rows, tile
   buffers, KV cache). [XNNPACK]
10. **Prefer BF16→F32 on-the-fly in the gemv inner loop** — read 16-bit
    weights, widen to F32 in-register, FMA. Avoids a full F32 materialization
    pass (extra read+write of the whole tensor). [own analysis; deepinfra]

## C. Threading

11. **OpenMP on the gemv M-loop** — the FFN (4096×12288) and lm_head
    (200000×4096) gemvs have thousands of independent output rows; `#pragma omp
    parallel for` on M is embarrassingly parallel. **This is the #2 win.**
    [salykova; OpenMP guide]
12. **OMP_NUM_THREADS = physical cores (6 on the Ryzen 5 3600)** — don't
    oversubscribe with SMT. [WuBuRVC item 19: 4 threads beat 32 on consumer]
13. **Static schedule for balanced tiles** (identical cost per row-group).
    [OpenMP semantics]
14. **`collapse(2)` on the gemv outer (M, inner block) loops** where the
    output is large enough to need it. [salykova §9]
15. **Parallelize the 36-layer loop** across layers when batch>1 (not for
    decode/1-token — sequential KV dependency). Deferred; correct decode is
    serial. [own; transformer dataflow]

## D. Precision

16. **BF16 weights + FP32 accum (done via #6/#7)** — halve traffic, keep range.
    Measured target: ~2x on the FFN+lm_head gemvs (memory-bound). [deepinfra;
    beam.cloud]
17. **NF4 for the largest tensors (lm_head 3.2GB)** — our `wubumm_nf4` exists;
    NF4 the lm_head → 1.6GB weight, ~2x less traffic on the single hottest
    gemv. [deepinfra PTQ; our wubumm_nf4]
18. **Keep KV cache F32** (correctness first); quantize KV cache later (int8
    KV unlocks longer context). Deferred. [deepinfra]

## E. Math (fast scalar funcs — vocoder/flow hot path)

19. **Folded sin/cos/exp already done (6.6x libm)** — feeds the flow-matching
    scheduler + vocoder. [WuBuRVC FOLDED_POLYNOMIAL]
20. **Fast sigmoid via folded exp** — sigmoid(x) = 1/(1+e^-x), e^-x via
    wubumm_exp_folded. Avoid libm's branchy exp. [stackoverflow fast-sigmoid]
21. **Fast tanh** — via the folded sigmoid identity tanh(x)=2sigmoid(2x)-1,
    OR the folded sin/cos path. [semanticscholar activation survey]
22. **SiLU (already have)** — via folded exp. [own wubumm_folded]

## F. Compiler / pipeline

23. **PGO (Profile-Guided Optimization)** — 8-12% average speedup on the
    native binary (12.1% with GNN-guided). Build a `-O3 -fprofile-generate` run,
    then `-fprofile-use`. [NeurIPS 2025 PROFIX; emergentmind PGO]
24. **`-O3 -march=native` + `-flto`** — beyond our `-O2 -mavx2 -mfma`, add LTO
    for cross-module inlining of the hot gemv. [GCC docs; medium compiler-opts]
25. **`-fomit-frame-pointer` + `-falign-functions=32`** — micro but free;
    aligns hot loops, drops a pointer push/pop per call. [GCC docs]
26. **Hot/cold split + `-freorder-blocks-and-partition`** — the error/guard
    paths move out of the hot loop; icache stays clean. [GCC docs]

## G. Pipeline (decode latency)

27. **Prefetch the next A-row while FMAs run** (`_mm_prefetch` with the
    distance tuned to hide L2→L1 latency). [oneDNN; CUTLASS mainloop]
28. **Fuse the q/k/v projections** — q,k,v come from the SAME input x; one
    concatenated [q+k+v] weight matrix → one gemv instead of three (they're
    already separate `wq/wk/wv` in our model loader; fuse at load into `wqkv`).
    [transformers/llama fused QKV]
29. **Fuse RMSNorm + the residual add** — apply norm in-place then add the
    residual in the same pass (avoid a separate read/write). [oneDNN fused]

## Priority (what we're implementing now)
- **P0a (this session): #6/#7 BF16 weights + FP32 accum** — halve memory traffic
- **P0b (this session): #11 OpenMP on the gemv M-loop** — use the 6 physical cores
- **P1: #17 NF4 lm_head, #23 PGO, #24 LTO, #28 fused QKV**
- **Architecture: flow-matching transformer block (DiT-style pre-norm)** —
  the Music3 2.4B denoiser, same Qwen3-block pattern but 1D-audio.

## Sources
- salykova.github.io/gemm-cpu — FMA3/AVX2 GEMM, cache tiling, collapse(2)
- siboehm Fast-MMM-on-CPU — register-blocked microkernel
- beam.cloud/blog/bf16-vs-fp16 — BF16 range vs FP16
- deepinfra.com/blog/precision-to-quantization — PTQ, BF16, int8 weights
- NeurIPS 2025 PROFIX (PGO w/ GNN) + emergentmind PGO
- WuBuRVC knowledge/: 50_CPU_SPEED_FIXES.md, FOLDED_POLYNOMIAL.md,
  VULKAN_KERNEL_OPTIMIZATION_RESEARCH.md
