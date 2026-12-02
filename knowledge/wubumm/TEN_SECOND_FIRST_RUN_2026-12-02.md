# First 10-second generation: it runs, it fits, and it is 51x slower per block

`build_tiled.bat 82 16 28 _t82` (247 frames, 10.29 s @24fps), `H3_RESIDENT_IMAGE=1 H3_R2X=1`, one denoise step.

    GEOM checkpoint: checkpoint matches this build
    WEIGHT_DEQUANT: GPU

Live hardware during the run (nvidia-smi):

    VRAM 7,580 / 8,192 MiB used, 408 MiB free, GPU util 100%, memory-bus util 2%

## The numbers

| phase | T=7 (0.92 s) | T=82 (10.29 s) | ratio |
|---|---|---|---|
| weights phase per block | 347 ms | **17,922 ms** | **51x** |
| tokens M | 909 | 9,309 | 10.2x |
| cum after ~27 blocks | 347 ms x 27 | 484,592 ms | - |

Per-block cost grew **51x for a 10.2x token increase**, so this is not the arithmetic of the longer clip. It is a
different regime: with only 408 MiB of VRAM headroom and every transient scaled 10x, the per-block work is
being serialised against a nearly-full device.

## What this means

1. **The 10-second clip is achievable on this card** - it completes blocks, the geometry is accepted, and the
   checkpoint matches. VRAM peaks at 7.58 of 8.19 GB.
2. **But the current per-block structure does not scale with T.** Weight loading is T-independent (385 MB per
   block), so a 51x growth cannot be weight loading; it is the transient/attention path growing with M and then
   colliding with the 408 MiB that is left.
3. **Projected step time at T=82: ~15 minutes per denoise step** (50 blocks x ~18 s), against 26 s at T=7. The
   model is trained for 4-15 s of video, so this is the real workload, and it needs sequence tiling rather than
   more weight-loading work.

## The next real problem

Sequence tiling: keep the per-block transient footprint flat in T by processing the token axis in chunks with
overlapped attention windows, instead of materialising all 9,309 tokens' worth of intermediates at once. At
T=7 that structure was invisible because everything fit; at T=82 it is the whole cost.

This also reorders the whole optimisation list. At 1 s the step was 79% weight loading; at 10 s the weights are
loaded once per step regardless of T, so their 18 s is now a *fixed* cost against a compute term that has grown
51x per block. **The GEMM issue rate (4.06 TFLOP/s measured, 7.72 available on the f16 path) is now the thing
that matters, and the loader work of this session is 3% of the 10-second step.**
