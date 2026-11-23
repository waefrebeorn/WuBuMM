# H3 float4 attention experiment — prepared, not yet gated (2026-11-23)

While the full 42-block no-drop vs block-drop timing ran, I prepared a
float4 variant of `h3_attention_v6.slang` without touching the live executable:

- `src/vulkan/h3_attention_v6_float4.slang`: 32 threads/workgroup, each thread
  handles 4 feature dims with `float4` Q/K/V loads and `WaveActiveSum` QK
  reduction (one wave instead of four). Dispatch stays one workgroup per
  query token x head; group count unchanged.
- `src/vulkan/h3_attention_v6_float4_shader.h` regenerated with slangc
  (1772 SPIR-V words).

Gate plan (after the background full42 run finishes):
1. Save current v6 header.
2. Swap in float4 header, rebuild, run `H3_SEED=42 H3_NBLOCKS=1
   H3_NO_DEBUG=1 H3_TIMING=1 H3_STAGE_TIMING=1`, compare cos/maxdiff and
   attention ms against the 1-query parallel-reduction baseline
   (attn ~3.19s, cos 1.0 locally).
3. Restore baseline header if cos < 1.0 (or maxdiff materially worse) or if
   the timing gain is within noise. Do not report it as an improvement
   without a clean oracle.
