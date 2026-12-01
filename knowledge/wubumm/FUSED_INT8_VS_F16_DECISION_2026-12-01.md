# Fused INT8 vs the live f16 coopmat GEMM — measured on the 2080 SUPER

Date: 2026-12-01. Tools: `tools/bench_i8_vs_f16.c`, `tools/probe_int8_dot.c`.

## What was being decided

The live path (`h3vk2_safetensors_v2.c`) dequantises INT8 weights, rotates them, widens to f16 and calls
`wubumm_vk_gemm_coopmat_v6`. The proposed alternative keeps packed INT8 resident, folds ConvRot onto the activations
(see `CONVROT_ACTIVATION_FOLD_2026-12-01.md`) and calls the fused `gemm_i8_rb`. The question was whether that is
faster, and by how much, before wiring anything.

## Numbers (M=128, N=2048, K=2048, real VAE `ff.w1` INT8 ConvRot weights)

| path | rel_L2 vs `A·R(Wq)ᵀ` in double | latency | throughput |
|---|---|---|---|
| fused INT8 (`gemm_i8_rb`) | 8.14e-07 | 2.681 ms | 400 GFLOP/s |
| f16 coopmat (`gemm_coopmat_v6`) | 4.29e-04 | 0.314 ms | 3424 GFLOP/s |

cos(INT8, f16) = 0.999999959. Weight bytes held: INT8 4.2 MB, f16 8.4 MB, f32 16.8 MB.

**The f16 coopmat path is 8.5× faster, and the scalar INT8 path is the more accurate one.** INT8 loses on compute
because `gemm_i8_rb` does scalar int8→f32 multiplies; there is no packed dot in it.

## Hardware capability probe (`tools/probe_int8_dot.c`)

    [0] NVIDIA GeForce RTX 2080 SUPER
      VK_KHR_shader_integer_dot_product : YES
      4x8bit packed signed -> 32-bit acc: ACCELERATED
      VK_KHR_cooperative_matrix         : YES
      coopmat int8 shapes: M=16 N=16 K=32 C=sint32 sat=0
                          M=16 N=8  K=32 C=sint32 sat=0

So DP4A *and* int8 cooperative matrices exist on this card. Int8 can win here — but only through one of those, not
through a scalar kernel. `slangc` emits the instruction cleanly (verified: `OpSDot %int ... PackedVectorFormat4x8Bit`
with `DotProduct`/`DotProductInput4x8BitPacked` capabilities from `dot4add_i8packed`).

## Consequences

- **Do not wire `gemm_i8_rb` into the denoiser for speed.** It is an accuracy tool, not a fast path.
- The int8 win needs DP4A or int8 coopmat. DP4A requires quantising the *activations* to int8 as well (per-row scale),
  which is a precision trade the f16 path does not pay — and the f16 path is already 4e-4. Int8 coopmat with sint32
  accumulation would be exact *and* faster, but the tree has no int8-coopmat source: `src/vulkan/gemm_coopmat_i8_shader.h`
  is an orphaned blob (3 bindings, `CooperativeMatrixKHR` on `char` 16×16, push block) with no `.slang`/`.comp` source
  and no registration, so its buffer contract would have to be reverse-engineered from SPIR-V.
- Before rewriting anything: find out whether the f16 arm is compute- or bandwidth-bound at the token counts the
  denoiser actually uses. 3424 GFLOP/s is ~8% of this card's f16 tensor peak, so a better *f16* kernel may be the
  larger and precision-free win. An M sweep is running for that.

## A bug this bench had, and the lesson

The first run reported rel_L2 **1.376** for *both* arms while they agreed with each other at cos 0.99999996. The
reference loop dotted `A` with the raw INT8 weights, not with the rotated matrix both arms actually compute. A
rotated product compared against an unrotated one looks catastrophically wrong precisely when the code is right.

Rule: when two independent implementations disagree with a reference but agree with each other, suspect the reference
first — and always report a cross-arm cos, because it is invariant to a wrong reference.
