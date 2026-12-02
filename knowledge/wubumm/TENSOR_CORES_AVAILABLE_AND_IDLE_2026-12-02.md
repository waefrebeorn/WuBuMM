# The 2080 SUPER has 11 cooperative-matrix configurations available, and the engine dispatches none

`tools/probe_coopmat.exe`, run on this machine:

    devices: 1
    [0] NVIDIA GeForce RTX 2080 SUPER | api 1.4.351 | KHR_coopmat=1 NV_coopmat=1
        11 configurations
        M     N     K      A    B    C    R     scope
        16    16    16     f16  f16  f16  f16   subgroup
        16    8     16     f16  f16  f16  f16   subgroup
        16    8     8      f16  f16  f16  f16   subgroup
        16    16    16     f16  f16  f32  f32   subgroup
        16    8     16     f16  f16  f32  f32   subgroup
        16    8     8      f16  f16  f32  f32   subgroup
        16    16    32     u8   u8   u32  u32   subgroup
        16    16    32     s8   s8   s32  s32   subgroup
        16    8     32     u8   u8   u32  u32   subgroup
        16    8     32     s8   s8   s32  s32   subgroup

**Both the KHR and NV extensions are present, and 11 configurations are enumerated on this Turing card.** The
earlier assumption in this session - that Turing cannot do cooperative matrix - was wrong. The research note about
HMMA/OoT artefacts on Turing was a shader-artefact workaround, not an unavailability.

## What is idle

`H3_DISPATCH_TRACE` at T=32, one block, distinct shader ids actually dispatched:

    8 (x4)  9 (x4)  21 (x1)  33 (x9)  48 (x2)  50 (x2)  59 (x6)  82 (x7)
    DISP 57/58/73: 0

Every matrix multiply goes to shader 33, the F32 tiled GEMM, nine times per block. Shaders 57 (f32_to_f16),
58 (KHR cooperative matrix), and 73 (NV cooperative matrix) are registered, reported in the startup banner, and
**never dispatched**. The 441 MB of f16 weights and 735 MB of widen scratch are allocated and consumed by nothing.

## Why this is the whole performance story

- Our GEMM runs on generic F32 ALU at **0.28-2.5 TFLOP/s** depending on whether its operands fit in VRAM.
- The card has f16 tensor cores (`f16/f16/f32` 16x16x16) and **INT8 tensor cores (`s8/s8/s32` 16x16x32)** sitting
  idle.
- Therefore the 11.87x gap to pi-H3-on-this-rig is not silicon, not API availability, and not a law of FLOPs. **It
  is a call site that hard-codes `33`.** Nine of them (`h3vk2_safetensors_v2.c:1850, 2656, 3245, 3305, 3308, 3552,
  3562, 3688, 3691, 3745`).

## The strongest available path, now that the formats are known

**`s8 x s8 -> s32` at 16x16x32 consumes our INT8 checkpoint directly.** No dequant, no F32 destination, no 1,540 MB
per block, and tensor-core throughput rather than ALU:

- weights are already `I8` in the checkpoint (`blocks.0.attn.out_proj.weight`, dtype I8)
- the card's INT8 CM shape is K=32, so the per-row scale is applied **once per output row** after the s32
  accumulate - which is exactly the quantisation contract the checkpoint already carries
- the ConvRot inverse remains a separate exact transform on the result, unchanged

That removes the memory problem and the speed problem with one kernel, instead of trading them against each other.

## Order of work, revised

1. Dispatch shader 58 (KHR CM, `f16/f16/f32` 16x16x16) at the **out_proj** site first - one call site, smallest
   blast radius, and it validates the binding + push layout against the F32 path under the cos >= 0.999 gate.
2. Then qkv. Then fc1/fc2.
3. Then the INT8 `s8/s8/s32` kernel, which is the one that also deletes the dequant.
4. Keep `H3_WEIGHT_F16` / a new switch default OFF so the default bytes never move.
