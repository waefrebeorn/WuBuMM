# H3 attention: why the native path was 3.5 s per block, and the tiled fix

Date: 2026-11-25. Scope: native C11/Vulkan H3 DiT (`build/h3vk2_pi*.exe`), one
block measured at a time (`H3_NBLOCKS=1`), RTX 2080 SUPER 8 GB (SM75).

## The measurement that started it

Full-run log line (`H3_TIMING=1 H3_STAGE_TIMING=1`):

    STAGE qkv=34.49ms attn=3152.55ms outproj=36.23ms ffn=218.39ms

Without a queue wait at each stage boundary those numbers smear. With
`H3_SYNC_STAGES=1` (a `queue_wait` inserted before each stage timestamp) and
`H3_NO_DEBUG=1` (debug readbacks removed) the numbers are stable and honest:

| stage | Vulkan `h3_attention_v6` | tiled CUDA (`H3_CUDA_ATTN=2`) |
|---|---|---|
| qkv | 38.0 ms | 36.4 ms |
| attn | **3567.2 ms** | **109.4 ms** (kernel 15.8 ms) |
| outproj | 37.0 ms | 37.8 ms |
| ffn | 231.6 ms | 231.5 ms |
| **block compute** | **3977.2 ms** | **517.5 ms** |

Same checkpoint (`minimax_h3_pi2step_f16.safetensors`), same seed, same step,
same flags. **7.7x per block, 225x on the attention kernel.**

## Root cause

Both old paths (`src/vulkan/h3_attention_v6.slang` and `cuda_h3_attn_device`)
run one workgroup/block per (query token, head) and re-read K and V from global
memory for every query. That is ~128x read amplification with no reuse, and the
V shader's pass 3 is a serial 944-iteration FMA chain per thread with only 4
warps to hide latency. Measured throughput ~7-8 GFLOPS on a 13 TFLOPS fp32 card.

It is not a CUDA-vs-Vulkan issue: the CUDA `attn_device` path measured 3468 ms
on the same block.

## The fix

`cuda_h3_attn_tiled.cu`: one warp per query row, 8 rows per block, K and V
staged in shared memory in 32-key tiles with float4 loads, online softmax,
fp32 accumulate, `__shfl_sync` reductions broadcast from lane 0.

Verification (all on the real block-0 Q/K/V dumps, T=944 H=56 D=128):
- standalone kernel vs dense fp32 reference kernel: **cos 1.00000000**,
  maxabs 8.3e-5, meanabs 7e-7, 16.45 ms vs 801 ms for the naive dense kernel.
- in-engine attention dump vs dense fp32: **cos 0.9999935** — identical to the
  Vulkan shader's 0.999993 on the same data. Same fidelity, 225x the speed.

Engine knob: `H3_CUDA_ATTN=2` with `H3_CUDA_INTEROP=1` (default interop is on;
`H3_NO_CUDA_INTEROP=1` forces the Vulkan path). Build: `build_tiled.bat` ->
`build/h3vk2_pi_tiled.exe`.

## Pitfalls that cost real time here

1. **A .bat that echoes BUILD OK unconditionally hides failed links.** Two
   "rebuilds" silently did nothing and every A/B used a stale binary. Check the
   exe mtime (and size) before trusting any measurement.
2. **Never read Vulkan-imported memory while a CUDA kernel may still be
   running.** The first tiled dump showed cos 0.883 purely because the readback
   raced the kernel. All `cuda_h3_attn_device*` entry points must be synchronous
   before returning; the tiled one now calls `cudaDeviceSynchronize()`.
3. **Stage timings need a queue wait at each boundary.** Without
   `H3_SYNC_STAGES` the "attn" number is really the queue backlog draining, and
   it can move to any stage (one run reported attn=24.5 s and ffn=18.1 s for the
   same block).
4. `cuda_h3_qknorm_rope` used to `cudaMalloc`/`cudaMemcpy`/`cudaFree` three
   staging buffers and `cudaDeviceSynchronize` on every call — ~90 ms of the
   110 ms attention stage. Now cached; the sync is unnecessary because the
   attention kernel is enqueued on the same stream and syncs before any alias
   read.

## What this does not fix

The block is still 517 ms, now dominated by FFN (232 ms) and the qkv/out
projections. Next targets, in order: FFN GEMM tiling, then the int8/ConvRot
dequant path for the projections, then VAE decode. Attention is no longer the
bottleneck and sparse-attention work (Sol3) should stay parked until the token
count is large enough for sparsity to pay (see
`2026_11_25_sol3_verdict.md`).
