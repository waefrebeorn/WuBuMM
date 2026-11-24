# Attention bottleneck localization — 2026-11-23

## Dispatch overhead is not the problem
`tools/bench_vk_dispatch.c` times 100 real `wubumm_vk_dispatch` calls on the
Vulkan backend: **0.10 ms per dispatch**. Even the old 4-chunk attention path
has negligible host submission cost.

`H3_ATTN_CHUNK=1024` collapses attention to 1 dispatch and remains byte-identical
(cos 1.0, maxdiff 0.0) but attention time stays ~3.19s. Therefore the cost is
in the shader, not in fence/descriptor/chunk overhead.

## GPU utilization probe
During a 1-block no-debug run, `nvidia-smi` sampling showed mostly 4-10%
utilization with brief 44-62% spikes and ~70 W. The shader is not saturating
the GPU; it is latency/bandwidth-bound with poor work distribution.

## Variants gated (all on RTX 2080 SUPER)
| Variant | Output vs baseline | Attention ms | Verdict |
|---|---|---:|---|
| v6 baseline (1 query/group, parallel reduction) | reference | 3199 | kept |
| float4, 32 threads, 4 dims/thread | byte-identical | 3176 | verified alternative, no speedup |
| 4-query/group, 512 threads, shared K/V (correct `SV_GroupThreadID`) | byte-identical | 3179 | verified alternative, no speedup |
| tiled 8-query/group, 32-key K/V tiles, online softmax | byte-identical | 3195 | verified alternative, no speedup |
| `H3_ATTN_CHUNK=1024` + no pre-attn wait | byte-identical | 3193 | safe, no speedup |

Conclusion: naive data reuse and vectorization do not help. A real FA2-class
kernel with sm75 `mma.sync` + warp-specialized tile scheduling (or the sparse
SLA path with CPU LUT/H/Z precompute) is required for a material gain. Those
change reduction order/output and must be gated visually, not just by cos.

## Sparse-Linear Attention experiment — VERIFIED_NEGATIVE
`H3_SLA=1` enables `h3_sla_attention.slang` with CPU precompute of the top-k
LUT and H=K^T@V / Z=sum(K) (`sla_precompute()` in `h3vk2_safetensors_v2.c`).
Gate result: attention 7.65s vs dense 3.19s (2.4x slower) and output diverges
(cos 0.965, maxdiff 105). The CPU precompute is fast (~10ms in an AVX2 micro-
bench), but the shader's per-sparse-token LUT loops and linear term cost far
more than the dense path on this GPU. Kept behind the env flag as a documented
negative; default remains dense.

## CUDA/cuBLAS attention — FAST BUT NOT YET CORRECT
`tools/bench_cuda_h3_attn.cu` uses cuBLAS strided-batched FP16 tensor-core
GEMMs for QK^T and PV with a softmax kernel. On the real shape (N=800,H=56,
D=128) it runs in **~75-98ms vs 3190ms dense Vulkan (~33x)** and matches an
independent FP32 naive CUDA kernel at cos 0.992 / maxdiff 0.009 (FP16 floor).
`cuda_h3_attn.cu` wraps this as an F32 host-ABI function and `H3_CUDA_ATTN=1`
integrates it into the native pipeline via Vulkan buffer download/upload.
Replay gate (`tools/replay_cuda_attn.cpp`) against Vulkan debug Q/K/V dumps:
cos 0.025 — the dumps do not correspond to the actual Vulkan attention inputs
(extra in-place processing after the dump). The integrated run was also
**8.0s** (host round-trip) and cos 0.942 vs dense output.
VERDICT: promising kernel, NOT promoted. Needs Vulkan↔CUDA buffer interop or
an in-engine tensor-core path plus a correct input handoff before it can be
trusted. Default remains dense Vulkan.

## CUDA interop v2 — real VRAM handoff works, full-run 1:1 still FAILS
`H3_CUDA_INTEROP=1` exports the four Q/K/V/O Vulkan buffers as Win32 KMT
handles and imports them into CUDA via `cudaImportExternalMemory`. GPU QK-norm+
RoPE and cuBLAS FP16 tensor-core attention replaced the CPU round-trip.
1-block gate: compute `3.55s -> 0.60s`, attn `3.18s -> 0.22s`, output cos
`0.99999994` / maxdiff `0.024` vs dense (FP16 floor).
Full 50-block run: compute `150s -> 27s`, wall `231s -> 121s` (FP16) or
`108s` (FP32), but output cos `0.58-0.79` vs a fresh deterministic dense
run. An exact-shape CUDA kernel mirroring the shader gets attn maxdiff
`6.7e-6` at 1 block but still drifts at 50 blocks. Full 1:1 is NOT met.
VERDICT: fast path preserved behind opt-in env flags, default remains dense.
Do not claim end-to-end correctness until bitwise parity is solved.

## CUDA interop v3 — PROMOTED: GPU QK-norm only, Vulkan attention kept
After v2's full-run drift, root cause was isolated: QK-norm+RoPE differed by
~2e-6 per element (CUDA FMA). Compiling the CUDA side with `-fmad=false`
made Q/K **bitwise identical** to the CPU spec path. The remaining attention
drift (4.8e-6 at 1 block, exponential over 50) still fails 1:1, so the CUDA
attention variants stay opt-in and unpromoted.
Hybrid default (`H3_CUDA_INTEROP` + `H3_CUDA_QKNORM_ONLY`, both on unless
`H3_NO_*` set): CUDA does QK-norm+RoPE on the exported device buffers, Vulkan
keeps the exact dense attention shader.
- Full 50 blocks: **compute 150s -> 30s**, wall `231s -> 108s` (2.1x).
- Output vs fresh dense run: **cos 1.0, maxdiff 0.0, ndiff 0** — byte-identical.
-  Escape hatches: `H3_NO_CUDA_INTEROP=1`, `H3_NO_CUDA_QKNORM=1`.
  Second promoted layer: background Win32 thread prefetches the next block's
  weights from the mmap'd safetensors while the current block computes.
  Full 50-block gate: load `77s -> 41s`, wall `108s -> 71s`, still byte-identical
  (cos 1.0, maxdiff 0.0). Escape hatch: `H3_NO_PREFETCH=1`.

## CUDA interop v4 — PROMOTED: INT8 weight upload + GPU dequant
Instead of dequantizing INT8 weights to FP32 on the CPU and uploading ~350 MB
per block, the engine now uploads raw INT8 (~88 MB) plus row scales and runs a
Vulkan dequant shader (id 48) into the existing FP32 weight buffers.
- 1-block: load+upload `1.48s -> 0.33s`, byte-identical output.
- Full 50 blocks: load `41s -> 8.8s`, wall `71s -> 38.4s`.
- 1:1 vs dense: cos 1.0, maxdiff 0.0, ndiff 0.
- Escape hatch: `H3_NO_GPU_DEQUANT=1` (also auto-disabled with `H3_PI3_ADAPTER`
  because LoRA must be merged on dequantized FP32 weights).

## Rejected: monolithic batched weight upload
Tried recording all per-block uploads into one 1–2 GiB staging command buffer.
Result: full run `74.5s` vs `71.3s` for the existing per-buffer upload path,
still byte-identical. Larger staging hurt memcpy locality; reverted. Keep the
existing upload path + prefetch.

## Rejected: gemm_tiled tile tuning
Tried `BK=32` (from 16) and `TM=TN=8` (from 4) in `gemm_tiled.slang`.
Both stayed byte-identical at 1 and 50 blocks, but full-run totals were
`38.31s` (BK32) and `40.87s` (TM/TN8) vs `38.38s` baseline — no gain / worse.
Reverted. Existing 64x64x16 / TM=TN=4 tile remains best.

## Rejected: fused FFN gate+up GEMM
Tried a single tiled GEMM computing gate and up together into one
`[N, 2*FD]` buffer, with SwiGLU reading offset slices. Result: cos 0.024 and
compute 2.9s/block (vs 0.59s) — the large-N tiled dispatch is both wrong and
much slower here. Reverted from git; byte-identical baseline restored.

## Rejected: direct INT8 tiled GEMM for FFN down
Tried shader 38 (`gemm_i8_tiled`) on the FFN down projection, consuming raw
INT8 weights/scales directly and skipping dequant. Result: cos 0.051 and
compute 0.66s/block (vs 0.59s) — wrong and slower. Reverted.

## Batch dispatch recorder made correct, but no wall gain
Fixed `wubumm_vk_batch` to submit with a fence and add initial/final memory
barriers. Batched the three QKV GEMMs behind `H3_BATCH_DISPATCH=1`.
Full run: `38.50s` vs `38.38s` baseline, byte-identical — within noise.
Kept opt-in as correct infrastructure for future whole-block batching.

## Rejected: whole-block batch dispatch
Tried recording every per-block dispatch into one command buffer with a single
submit. Result: cos 0.157 — single-submit batch path still races even with
full `MEMORY_WRITE/READ` barriers and fence wait. The per-dispatch submit+wait
path remains the only bit-exact path. Reverted from git.

## Rejected: CUDA exact-attention exp2f rewrite
Tried replacing CUDA `expf`/`__expf` with `exp2f(x*log2e)` to mirror GLSL
`exp`. 1-block attention maxdiff stayed 4.77e-6 / 4.66M differing elements —
no parity gain. Reverted.

## Rule
Do not keep claiming "kernel optimized" from <2% timing deltas. Report them as
verified alternatives at the F32 floor and continue to the algorithmic change.
