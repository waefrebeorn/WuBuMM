# Bisect: gemm_tiled_v7 is correct and does not hang. The engine-side failure is at the call site.

## The test

`tools/bench_f16cm.c` gained a `GEMM_V7=1` branch that dispatches `gemm_tiled_v7_shader` through the generic
`wubumm_vk_dispatch` path - same A/W/C tensors, same CPU reference, same cos gate as the cooperative-matrix bench -
so a hang there would have been the shader, and success would point at the call site.

    BUILD_EXIT=0, 0 error lines
    GEMM_V7: shader id=41 for 'gemm_tiled_v7_shader'
    GEMM_V7: dispatch returned 0
    numeric: 121 samples, 0 bad, worst rel 3.662e-06, cos 1.000000000
    GATE PASS

**At M=128, N=128, K=16 the kernel runs to completion and matches the CPU reference exactly (cos 1.000000000,
worst relative error 3.66e-06).**

## What that rules out

- barrier divergence in the 128x128 staging loops
- the groupshared half footprint (2 x 128 x 24 halves = 12,288 bytes)
- the 8x8 register blocking itself
- the push block layout `{M, N, K, offset_A, offset_B, offset_C}`
- the 128-tile grid arithmetic

None of those hang. The engine-side hang is therefore **a property of how the call site invokes it**, not of the
kernel.

## Where it differs from the passing bench

| | passing bench | hanging engine call |
|---|---|---|
| offsets | `0, 0, 0` | `offset_A=0, offset_B=g_out_src, offset_C=0` |
| B binding | dedicated `bW`, small | **`scratch_f16`, which holds every weight of the block (~770 MB)** |
| A binding | dedicated `bA` | `x16`, the widened attention output |
| grid | 1x1 | 42 x 29 |

**The most likely cause is the B binding size.** `scratch_f16` is the whole block's f16 weight scratch; binding it
whole and addressing into it with `offset_B` is exactly the `maxStorageBufferRange` hazard already recorded from
ncnn's tiling rules - a descriptor range larger than the device permits, or a dispatch that faults on it and leaves
the fence wait hanging forever. Note that shader 33 never does this: every one of its calls uses a **dedicated**
weight buffer.

## Next

1. Give out_proj a **dedicated** f16 buffer (77 MB: 5376 x 7168 halves) instead of a view into `scratch_f16`, and
   keep `offset_B = 0`. That makes the v7 call structurally identical to the bench that just passed.
2. If it runs, the offset-into-scratch convention is the bug and every f16 call site needs its own view or a
   verified-bounded descriptor range.
3. Then measure v7 against shader 33 at T=32 and gate on cos >= 0.999 against `a2f7fd12`.

Default path remains untouched and verified.
