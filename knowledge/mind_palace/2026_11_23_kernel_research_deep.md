# Deep kernel research — Turing sm_75 / Zen2 AVX2 (2026-11-23)

Consolidated from four parallel research agents. Sources are data; every claim
below is a hypothesis until a local gate runs on this rig.

## Hardware truth (load-bearing)
- RTX 2080 SUPER = Turing sm_75: FP16/INT8/INT4 tensor cores via `mma.sync`,
  **no BF16 tensor cores, no FP8, no FP4, no WGMMA/TMA/cp.async**.
- FlashAttention-2 requires sm_80+ (`mma.sync.m16n8k16`); FA3 is Hopper
  (TMA+WGMMA+persistent). Official Sol-Attn is Ampere+/CuTe; Triton ≥3.3
  dropped sm_75. Do not plan around those on this GPU.
- Ryzen 5 3600 = Zen 2, 12 threads, AVX2+FMA (two 256-bit FMA units), no
  AVX-512/VNNI/AMX. Measured: `-O2 -mavx2 -mfma` beats `-march=znver2`.

## Ranked kernel deltas

### 1. Keep decode GEMV on SIMT; use tensor cores only for real M≥16 tiles
Measured sm75 result: BF16-GEMV-on-tensor-cores was 1.3–2.2× **slower**
(e.g. 35.08 µs → 77.73 µs) because one token wastes 15/16 MMA rows. Use
`mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32` only for prompt/attention
tiles with actual m16 rows. Source:
https://github.com/gsatyadev/Strata-LLM/tree/main/bench/results/2026-09-30-tc-gemv-sm75

### 2. Four independent AVX2 FMA accumulators per output row
Zen2 FMA latency ~4–5 cycles, throughput 1; 32-wide unroll into acc0..acc3
hides latency without changing the reduction count. Verify ULP parity.
Source: https://github.com/shifulegend/project-zero/blob/master/docs/ai/decision-log.md

### 3. Register-only scale permutes in quantized AVX2 dot kernels
ggml PR: `_mm256_permute2x128_si256` for widened scales, avoid memory-backed
`vpshufb`, split sums into 4 accumulators. Reported 1.26× Q6_K, 1.06× Q4_K/Q5_K,
bit-exact. Source: https://github.com/ggml-org/llama.cpp/pull/31061

### 4. sm75 GEMM: ldmatrix.x4 + vector LDG/STS, no cp.async, ≤64 KB smem
Turing `cp_async` degrades to register-mediated load/store; 90 KB dynamic
smem fails launch (64 KB cap). 128×128 FP16 tiles with
`ldmatrix.sync.aligned.m8n8.x4.shared.b16` reached ~17 TFLOP/s on T4 — use as
a realistic ceiling, not datasheet peak. Source:
https://github.com/drakempham/cuBLAS-worklog and
https://github.com/weicj/exllamav3-turing/blob/turing-sm75/doc/sm75.md

### 5. Store TC operands as FP16, accumulate FP32
BF16→FP16 is exact for weights (7-bit mantissa fits 10 bits); sm75 forms are
FP16-only. Keep an F32 master copy for numerical safety and abandon the BF16
StructuredBuffer readback path (it returned zeros here). Source:
https://github.com/kadirnar/kernel-agent/issues/257

### 6. Online-softmax tiled attention (FA2 loop order) in FP16
Outer loop over row blocks, inner over KV blocks, keep unscaled O-tilde and
divide once, store only logsumexp. Split Q across 4 warps for prefill. For
Nq=1 decode there is no sequence-length parallelism; use split-KV instead.
Sources: https://web3.arxiv.org/pdf/2307.08691 and
https://flashinfer.ai/2024/02/02/introduce-flashinfer.html

### 7. Fuse GEMM epilogues
Bias/activation/residual in the accumulator store path; cache algorithm by
(M,N,K,dtype). Beware tanh-GELU approximation (~2.2e-4 at x=1.5).
Source: https://github.com/karpathy/llm.c/blob/master/llmc/matmul.cuh

### 8. Offline tile autotuning; never sweep pipeline depth on sm75
Sweep BLOCK_M/N/K and L2 swizzle GROUP_SIZE_M, keep 2–3 configs plus
baseline; `num_stages` has no sm75 hardware support. Source:
https://arxiv.org/html/2607.04454v1

### 9. W4A8 `__dp4a` path (Turing has dp4a)
Quantize activations per 32-element group to INT8, unpack 4-bit weights in
registers, accumulate with `__dp4a`, 4 warps per row. Source:
https://arxiv.org/html/2604.21026

### 10. Fold rotations offline (QuaRot/SpinQuant)
R1/R2 Hadamard rotations can be baked into weights so existing INT8/INT4
kernels stay unchanged; only W4A4 needs online FWHT. Source:
https://github.com/intel/auto-round/blob/main/docs/rotation_details.md

## Explicitly rejected for this GPU (do not spend time)
- FlashAttention-2/3, official Sol-Attn, Triton ≥3.3: sm80+ only.
- WGMMA/TMA/SM90 persistent kernels, FP8/FP4 tensor cores: absent on sm75.
- BitNet 1.58-bit INT8 m16n8k32: requires sm80+; on sm75 prefer `__dp4a`.
- Benchmarking quant layouts by file size only: L4 data show kernel choice
  dominates (bf16 62.32 ms vs GPTQ+ExLlamaV2 17.36 ms/step).

## Systems/tandem synthesis (from agent 4)
- Our async submit change matches the Disruptor "claim/publish then deferred
  barrier" pattern; the old blocking submit was the exact serialization.
- Next cheap delta: **cache-line pad** `produced`, `consumed`, A-hot and B-hot
  fields; the current struct packs them and causes MESI invalidation between
  islands. References:
  https://github.com/SidJanawade/Lock-Free-SPSC-Queue,
  https://github.com/Dd1235/SPSC_Queue.
- The hive registry we landed is the right stable-pointer module store;
  thread-safety remains an external discipline (register before tandem start).

## Gate discipline
Every item above needs a local microbenchmark on the 2080 SUPER / Zen2 with
an independent reference and a >=10% win before promotion. Cross-GPU numbers
are leads only.
