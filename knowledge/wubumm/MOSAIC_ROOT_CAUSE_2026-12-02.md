# The 16-px mosaic was a 2x buffer under-allocation, not a sampler/adapter problem

Date: 2026-12-02. Commit: `FIX the 16-px mosaic regression: weight buffers were sized f16 while
every consumer is f32` (b09fa5c).

## Symptom

Takes produced a regular 16-px block mosaic. Every nearby explanation looked plausible —
sampler/adapter mismatch, the pi-Flow grid, VAE decode tiles, text conditioning — and the
neighbour-correlation of the latent was used as the health metric:

    healthy (build from d40ec4c~1) : dxcos 0.9049   rms 3.422   max 17.13
    mosaic  (build from 7f91972+)  : dxcos 0.5171   rms 2.834   max 15.19

## Cause

`dc0dc62` (12-01 03:40) resized the seven dequantised weight matrices `bq..bf2` from
`sizeof(float)` to `sizeof(uint16_t)`, reasoning only about `convrot_i8_f16`, whose output binding
is packed f16. Every other consumer of those buffers is 4 bytes per element:

| consumer | width |
|---|---|
| f32 checkpoint: `h3vk2_ub_add(ub, vk, bq, bw->qkv, IH*H*sizeof(float))` | 4 B |
| f16 checkpoint: `wubumm_vk_widen_f16(..., bq, ...)` — "Widen src_f16 into dst_f32" | 4 B (writes) |
| `gemm_tiled` (shader 33), `StructuredBuffer<float> B` | 4 B (reads) |

IH*H = 38,535,168 elements, so each matrix was **77 MB short** and every widen ran 77 MB past the
end of its buffer, on every block. The same commit pinned resident blocks in the same undersized
buffers, so the resident tier (`res_f32[][7]`) corrupted exactly the blocks it cached. The
`H3_RESIDENT=0` vs `3` A/B came out bit-identical (cos 1.000000) for the same reason: both were
corrupt in the same way.

`wubumm_vk_buf_upload()` had no bounds check, so `vkCmdCopyBuffer` with `dstOffset+size` past the
buffer was issued silently. That is why this survived a day of bisecting by value.

## Fix

1. `bq..bf2` and `res_f32[][7]` allocated at `sizeof(float)` again, with the reader/writer contract
   written at the allocation site.
2. `wubumm_vk_buf_upload()` refuses an oversize copy and prints `VK-UPLOAD-OVERRUN`, checked against
   `buf->alloc` (parent allocation) because `size` on a view is a length starting at `offset`.
3. Recorded the real outlier: the INT8 dequant writes packed f16, so that path must dequantise into
   f16 staging and then widen (or gain an f32 variant). It may never resize the GEMM's buffers.

## Verification

Same binary geometry (T=7 H=16 W=28, f16 checkpoint, 1 step, seed 4242):

    after fix            : dxcos 0.9049   rms 3.422   max 17.13
    vs pre-regression ref: cos 1.000000   maxdiff 0.00000
    VK-UPLOAD-OVERRUN    : 0

Full take (2 steps, prompt "red-haired guitarist ... rain-soaked neon street", `build/local/fix7.mp4.mp4`,
22 frames, 448x256): coherent image, correct subject, per-frame motion present (mean frame diff 5.79,
frame0 vs last 34.35). Frames: `build/_look/fix7_f6.png`, `build/_look/fix7_f21.png`.

## Rule for the next size/shape change

Enumerate EVERY writer and reader, take the width the reader binds. An A/B on one checkpoint
certifies only that checkpoint's branch.
