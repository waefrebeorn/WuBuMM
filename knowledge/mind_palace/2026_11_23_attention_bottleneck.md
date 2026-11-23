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

## Rule
Do not keep claiming "kernel optimized" from <2% timing deltas. Report them as
verified alternatives at the F32 floor and continue to the algorithmic change.
