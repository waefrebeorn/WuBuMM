# v7: sizes are all sufficient, the kernel is exact standalone, and the GPU work still never retires

## Measured at the call site

    GEMM16 T3 widen W done, dispatching 42x29 | bytes
      A=52297728 (need 52111360)
      W=77070336 (need 77070336)
      C=78446592 (need 78167040)
    GEMM16 T4 dispatch returned
    After out_proj: never printed

Every buffer is large enough. The out-of-bounds write hypothesis is dead.

## Everything now cleared by measurement

| hypothesis | how | result |
|---|---|---|
| shader wrong at small size | bench 128x128x16 | cos 1.000000000, rel 3.66e-06 |
| shader wrong at engine shape | bench 3712x5376x7168 | cos 1.000000000, rel 5.8e-05 |
| scratch binding over maxStorageBufferRange | dedicated 77 MB buffer, offset_B=0 | still hangs |
| alloc mid-record deadlock | moved to startup | still hangs |
| gpu_o / x16 / bo16 too small | sizes printed | all sufficient |
| offsets in wrong units | g_out_src = sc_elem, elements | correct |

## What that leaves

The dispatch submits, the fence in `wubumm_vk_buf_download` never signals, and the benchmark runs the same kernel at
the same shape to completion with correct numbers. The remaining difference is **the engine's command buffer state at
that point**: many prior dispatches, a CUDA-interop attention immediately before, and a widen writing `x16` earlier
in the same recording.

The one untested configuration is a **partial M tile**: the bench used M=3712, a multiple of 128, while the engine
uses M=3635. That is the only input difference left, and it is testable in one command:

    GEMM_V7=1 ./build/bench_f16cm.exe 3712 5376 7168     -> passes
    (add a 3635 case, or 3584+51)                          -> ?

If the partial tile reproduces the non-retirement, the bug is in the guard logic in the staging or store loops.
If it does not, the next instrument is Vulkan validation layers plus a bounded fence timeout so the failure is named
instead of waited on forever.

## Honest status

`gemm_tiled_v7_shader` is proven numerically exact on the shapes tested, and it is not yet usable in the engine. The
default path is untouched and still byte-identical at `a2f7fd129f165975995d1b5f907e9b4e`, and v7 remains opt-in, so
nothing regressed at any point in this work.
