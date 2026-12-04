# Kernel coverage — what has a Vulkan shader and what does not

Scope: every op the block loop calls. Source of the cost column is the measured
`H3_HOSTGAP` attribution (19.04 s of host time per 50-block run).

## Ops with no shader (CPU only)

| op | host cost / run | notes |
|---|---|---|
| `convrot_i8_f16` | **4.93 s** | the single largest host path; i8 -> f16 expansion into the hive |
| `elementwise_mul_rows` | **2.55 s** | affine/scale per row |
| `swiglu` | **2.33 s** | FFN activation |

Total **9.81 s per run** of work with no kernel. These are the next three shaders.

## Ops that already have a shader

| op | shader | host cost still observed |
|---|---|---|
| `f32_to_f16` | `f32_to_f16.comp` (id 62), `h3_pack_f16.comp` (id 103) | 2.63 s — a host-side conversion path survives **in addition** to the kernel; find the caller, do not assume the kernel is used |
| `qknorm_rope` | `qknorm_rope_v1.comp` (id 100) | 1.96 s — same suspicion: the shader exists but a host path is still taken |
| attention | `flash_attn_cm1/cm2/cm3` | 1.14 s — this is host-side bookkeeping, not compute |

## Rule

A shader existing is not coverage. `f32_to_f16` and `qknorm_rope` both have kernels *and* still
show host time, so the conversion task is two-part:

1. Write the three missing kernels (`convrot_i8_f16`, `elementwise_mul_rows`, `swiglu`).
2. Then re-run `H3_HOSTGAP=1` and drive the remaining host time to zero — including for ops whose
   kernel already exists but is bypassed.

The ledger that proves it is the same one that found it: `H3_HOSTGAP=1`, which itemises host time
per op. Do not declare "everything on GPU" on the basis of a shader inventory; declare it when
`H3_HOSTGAP=1` has no rows left.
