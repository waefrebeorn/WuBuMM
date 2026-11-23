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

## Rule
Do not keep claiming "kernel optimized" from <2% timing deltas. Report them as
verified alternatives at the F32 floor and continue to the algorithmic change.
