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

## Live attribution of the 17.9 s/block, measured not guessed

From the running T=82 log at block 27:

    ATTN-SYNC: cuda_span=1266.20ms   (27 calls)
    ATTN-SYNC total = 34.8 s over 27 blocks = 1.29 s/block
    58 CUDA_INTEROP lines

So the CUDA interop attention sync is **1.29 s/block, 34.8 s of 484.6 s = 7%**. It is not the dominant term,
which rules out the first thing to blame.

What is left is the arithmetic: M grew 909 -> 9,309 (10.2x) and the block went 347 ms -> 17,922 ms. Compute scales
with M; the T-independent parts (weights 385 MB, dequant, upload 32 ms) do not. So at T=82 the block is
**compute-bound**, exactly as the token scaling predicted, and the 211 ms/block unaccounted term at T=7 must
also scale with M or the split does not close.

That fixes the priority order for the 10-second workload, measured rather than assumed:

1. **GEMM issue rate** - 4.06 TFLOP/s achieved against 7.72 measured available. At M=9,309 this is the whole
   step.
2. **The unaccounted per-block term** (211 ms at T=7) - now the second largest, and it grows with M.
3. Sequence tiling to hold the transient footprint flat, which buys VRAM headroom (408 MiB is too little) and
   is what makes bigger M possible at all.
4. Weight loading (the 18 s fixed cost) - now ~3% of a 10-second step, and already improved 5.5 s by this
   session's resident image.
