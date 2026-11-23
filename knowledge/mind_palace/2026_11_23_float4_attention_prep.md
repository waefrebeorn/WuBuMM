# H3 float4 attention experiment — prepared, not yet gated (2026-11-23)

While the full 42-block no-drop vs block-drop timing ran, I prepared a
float4 variant of `h3_attention_v6.slang` without touching the live executable:

- `src/vulkan/h3_attention_v6_float4.slang`: 32 threads/workgroup, each thread
  handles 4 feature dims with `float4` Q/K/V loads and `WaveActiveSum` QK
  reduction (one wave instead of four). Dispatch stays one workgroup per
  query token x head; group count unchanged.
- `src/vulkan/h3_attention_v6_float4_shader.h` regenerated with slangc
  (1772 SPIR-V words).

## Gate result (2026-11-23)
- Full 42-block run: no-drop 230.92s (load 80.99s + compute 149.92s);
  H3-Tiny block-drop plan 214.41s (load 63.95s + compute 150.46s).
  Block-drop saves ~17s of load time (7.2% wall) and does not change compute,
  as expected; output is intentionally different because blocks are removed.
- Float4 32-thread attention: output **byte-identical** to baseline (cos 1.0,
  maxdiff 0.0) with attention 3175.98ms vs baseline 3199.47ms (~0.7%, within
  noise). Kept as a verified alternative, NOT claimed as a speedup.
- Baseline header and executable restored after the A/B; byte-identical
  rerun confirmed.
- Real remaining target is a tiled online-softmax/FA2-class kernel: attention
  is ~3.2s of a ~3.6s block and neither reduction nor float4 vectorization
  moved it materially.
