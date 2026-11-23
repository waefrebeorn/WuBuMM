# H3 attention Devil's Advocate — 2026-11-23

## Instrumentation added
`h3vk2_safetensors_v2.c` now supports `H3_TIMING=1` and `H3_STAGE_TIMING=1`,
and `H3_NO_DEBUG=1` disables the per-block GPU->host dump blocks. This exposed
a major false bottleneck: the debug dumps themselves cost ~41s per block.

## Measured 1-block timings (H3_SEED=42, H3_NBLOCKS=1, 1 denoise step)
| Config | load+upload | compute | attention | FFN |
|---|---:|---:|---:|---:|
| with debug dumps | 1.59s | 44.68s | (inflated by downloads) | — |
| H3_NO_DEBUG=1 | 1.51s | 3.56s | 3.19s | 0.22s |

Conclusion: the real block is ~3.6s, not 44.8s. Attention is ~90% of block
compute. Prefetching block weights is capped at ~4% gain (2s load / 3.6s
compute), so it is deprioritized.

## Kernel experiments
1. Parallel max/sum reduction replacing thread-0 serial scan in
   `h3_attention_v6.slang`: output cos 1.0 vs baseline, maxdiff 4.3e-4;
   attention 3.186s vs 3.220s (~1%, within noise). Kept because it removes an
   O(N) serial path, but NOT claimed as a speedup.
2. 4-query-per-workgroup reuse shader: first attempt used `SV_DispatchThreadID`
   for the local index, which includes `gid.x*512` and broke every group after
   the first (cos 0.962, maxdiff 258) — the exact pitfall from the wubumm-engine
   skill. Corrected version uses `SV_GroupThreadID` and is **byte-identical** to
   baseline (cos 1.0, maxdiff 0.0), but attention 3.179s vs baseline 3.199s is
   within noise. Kept as a verified alternative, NOT a speedup. Baseline
   header/dispatch/exe restored and re-verified byte-identical.
   Sources: `src/vulkan/h3_attention_v6_4q.slang` + generated header.

## Dispatch-count control
`H3_ATTN_CHUNK` now sets the query chunk size (default 200). With 1024 (a
single attention dispatch for this shape) and the redundant pre-attention
`wubumm_vk_wait` removed, the output is byte-identical (cos 1.0, maxdiff 0.0)
but attention stays ~3.19s. The cost is inside the shader, not in dispatch
count or synchronization. Default remains 200 for TDR safety.

## Next target
Attention's 3.2s with ~800 tokens and 56 heads needs a real tiled online-softmax
kernel (FA2-class with sm75 `mma.sync`), not more bookkeeping tweaks. The
existing `h3_sla_attention.slang` sparse/linear path needs CPU LUT/H/Z
precompute; it is a larger port and must be gated against this dense baseline.

## Rule
Never benchmark a kernel stage with debug GPU downloads enabled. The 44.8s
"compute" number was a measurement artifact, not the model.
