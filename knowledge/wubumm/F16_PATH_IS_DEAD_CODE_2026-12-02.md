# H3_VK_F16=1 is a no-op on this checkpoint: the tensor-core GEMM never executes

Run: `H3_NBLOCKS=3 H3_VK_TIME=1 H3_VK_F16=1 H3_RESIDENT_IMAGE=1 H3_R2X=1 H3_TIMING=1` at T=32, against the
identical T=32 run without it.

| | H3_VK_F16 unset | H3_VK_F16=1 |
|---|---|---|
| compute blk2 / blk3 | 904.37 / 904.47 ms | 912.68 / 912.27 ms |
| `gemm_tiled_shader` | 96.0% | **96.1%** |
| `convrot_i8_f32_shader` | 2.8% | 2.8% |
| any f16/tensor-core shader in the 97 dispatches | none | **none** |
| latent md5 | `a2f7fd12...` | `a2f7fd12...` (identical) |

No `alloc failed` line and no `staying on the FP32` line either - so the flag is not falling back loudly, it is
simply **not changing anything**. Byte-identical latent and byte-identical ledger prove it.

## What this means

The engine has **no executing fast GEMM path**. The source describes one - `H3_VK_F16` "default ON", "the three big
FFN GEMMs on the tensor-core f16 kernel (v5)", "7.72 TFLOPS vs ~4.05 for shader 33", a quality gate at cos
0.999893010 - but on this INT8 checkpoint that path produces **zero dispatches**. Every GEMM in the block
(qkv, out, fc1, fc2) runs on the F32 `gemm_tiled_shader` at **0.28-2.5 TFLOP/s depending on whether its operands
fit in VRAM**.

That reframes the performance problem completely:

- It is **not** "our kernels are 13x slower than cuBLAS". It is "**the fast kernel we wrote is unreachable, so
  100% of the work runs on the slow one**".
- The 11.87x gap to pi-H3-on-this-rig (30.03 vs 2.53 s/Mpx-frame-step) and the ~13x gap per token are both
  consistent with running every GEMM at F32-tiled efficiency.
- `H3_VK_F16` presumably requires an f16 weight path (its buffers are described as "f16 tensor-core FFN buffers").
  With an INT8 ConvRot checkpoint the weights arrive int8 and are dequantised to F32 by `convrot_i8_f32`, so the
  f16 kernel has nothing in the format it expects and is never dispatched.

## The consequence for the plan

The wiring plan in `QKV_OUT_F16_WIRING_PLAN_2026-12-02.md` is not an optimisation any more - **it is the
difference between having a fast path and not having one.** And it is the SAME change that removes the 1,540 MB
F32 dequant: dequantise INT8 to **f16 slots** (verified, cos 1.0000000, `b5bd8fd`) and bind the GEMM that consumes
f16 (`gemm_tiled_f16_shader`, registered at `wubumm_vk2.c:3477`, 3 buffers / 6 push, identical dispatch shape).

One change fixes the memory AND turns on the speed, because they were the same bug seen from two directions.

## Next check

Confirm why the path is skipped: read the `H3_VK_F16` branch's dispatch condition (around `h3vk2_safetensors_v2.c:1668-1770`)
and print the reason when it declines, instead of silently continuing on F32. A silent decline is how a 7.72
TFLOP/s path sat unused through every measurement in this session.
