# Ground truth for the 10-second step: compute 16.3 s/block at 0.40 TFLOP/s

The phase table lies. `PHASE blocks 21.3 s` is dispatch *recording*; the fence that waits for the GPU lands
after the next iteration's `phase_mark("weights")`, so 815 s of compute is billed to "weights".

The instrument that does not lie is `TIMING block`, whose stamp is taken *after* `wubumm_vk_record_flush` (one
submit, one fence, whole block) - so it includes real GPU execution:

    TIMING block 1 load+upload=2058.00ms compute=31842.88ms dispatches=33
    TIMING block 2 load+upload=1927.78ms compute=15982.86ms dispatches=64
    TIMING block 3 load+upload=1987.60ms compute=16000.88ms dispatches=95

Over all 50 blocks:

| term | per block | total |
|---|---|---|
| load + upload (solids) | 1.93 s | 96.3 s |
| **compute (GPU, fenced)** | **16.30 s** | **815.0 s** |
| | | 911.3 s of the 953.9 s step |

## The number that matters

Dense-equivalent work per block at M=9,309, H=5,376, IH=7,168, FD=14,336:

    MACs = 4H^2 + 2*H*IH + 2*H*FD      FLOPs = 2*M*MACs = 6.46 TFLOP per block

    6.46 TFLOP / 15.98 s = **0.40 TFLOP/s effective**

The same engine measured **7.72 TFLOP/s** on its f16 GEMM path. So at M=9,309 the GEMM is running at **5% of
its own measured ceiling - a 19x gap** - and that single gap is 12.6 minutes of a 15.9-minute step.

    815 s of compute -> 42 s at 7.72 TFLOP/s  ->  step ~15.9 min becomes ~2.3 min

## Why the flipping happened, so it cannot happen again

1. First claim: "compute-bound" - from token scaling, not measured. Right answer, wrong evidence.
2. Then: "97% weights" - from the phase table, which is wrong because of the fence placement. Wrong answer.
3. Now: "compute-bound, 16.3 s/block, 0.40 TFLOP/s" - from a fenced per-block timer. This is the ground truth.

Rule for this engine: **never attribute cost from `PHASE` lines. Use `TIMING block`, which is taken after the
fence.** The phase marks and the fence are not ordered together, so any async GPU work is billed to whichever
phase happens to be open when the host blocks.

## Where the next work is, concretely

A 19x shortfall at M=9,309 that does not exist at M=909 is a dispatch-geometry problem, not a maths problem. The
candidates, in order: workgroup count collapsing because 9,309 rows over a 128-row tile gives 73 M-tiles but the
kernel may cap or mis-tile them; occupancy destroyed by the transient footprint at 408 MiB free; or the tile
config in `src/vulkan/gemm_tiled.slang` being tuned for the short-M case it was measured on. Measuring
TFLOP/s as a function of M (909, 2,325, 4,650, 9,309) separates these in one run.
