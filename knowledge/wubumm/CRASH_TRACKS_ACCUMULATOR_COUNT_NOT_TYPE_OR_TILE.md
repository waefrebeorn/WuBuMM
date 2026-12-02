# Three kernels crash, one works, and only one variable tracks it: 64 accumulators per thread

## The 2x2 experiment matrix, all run at T=32 with 3 blocks

| kernel | tile | A/B storage | threads/block | acc/thread | FMA per shared load | exit |
|---|---|---|---|---|---|---|
| shader 33 (`gemm_tiled`) | 64x64 | float | 256 | 16 (4x4) | 2.0 | **0, works** |
| v8 | 64x64 | **half** | 64 | 64 (8x8) | 4.0 | **139** |
| v9 | 64x64 | **float** | 64 | 64 (8x8) | 4.0 | **139** |
| v7 | 128x128 | half | 256 | 64 (8x8) | 4.0 | **139** |

Every variant prints the same trace before dying:

    GEMM16 push M=3635 N=5376 K=7168 (IH=7168 tokens=3635 H=5376)
    GEMM16 T4b GEMM RETIRED
    GEMM16 T4 dispatch returned
    <exit 139>

## What this crosses out

- **tile size** - v8 and v9 use 33's exact 64x64 and the same launch geometry, and still crash
- **thread count** - v7 uses 256 (like 33), v8/v9 use 64; both crash
- **data type** - v9 is all-float with no widen and no f16 scratch at all, and still crashes
- **the widen / f16 path** - v9 skips both entirely
- **CUDA interop** - `H3_CUDA_ATTN=0` still crashes
- **buffer sizes, offsets, push constants** - all printed and correct

**The only variable that correlates with the crash is 64 accumulators per thread** (an 8x8 block), which every
failing kernel has and shader 33 does not.

## Why that mechanism is plausible at submit

`float acc[8][8]` is 64 registers per thread held across a barrier-containing loop. Under that pressure the compiler
either spills to Private memory or generates a much larger register file requirement than the pipeline's declared
workgroup size implies. A driver-level fault on submit for a pipeline whose actual resource use exceeds what the
layout requested is exactly the kind of thing that only appears when the recording is submitted, which is where this
dies - and it explains why the same kernel is fine in a standalone bench context and fatal in the engine's recording.

That last part is not yet proven either. It is the leading hypothesis, and it is testable by stepping the blocking
down rather than theorising further.

## Next test, one build

A 64x64 all-float kernel with **TM=8, TN=4 = 32 accumulators** (2.67 FMA per shared load):

- if 32 works and 64 crashes, the accumulator count is the threshold and the fix is to cap blocking at what the
  driver will submit, or restructure the block as 8x4 plus a second pass
- if 32 also crashes, the threshold is lower than expected and the next step is validation layers on the v7 path to
  get a VUID, because the crash is then structural rather than pressure-related

## Status

Nothing regressed: default path byte-identical at `a2f7fd129f165975995d1b5f907e9b4e` on every run, and all four
candidate kernels remain opt-in via `H3_GEMM_KERNEL` + `H3_GEMM_TILE` + `H3_GEMM_F32IN`. Also landed and kept
regardless of v-by-v: the bounds check in `wubumm_vk_buf_download` that turns a host crash into a diagnostic.
