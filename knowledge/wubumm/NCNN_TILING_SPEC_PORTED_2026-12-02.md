# h3-ncnn-vulkan tiling: the exact rules, and how they map onto our engine

Cloned at `C:/Users/eman5/code/h3-ncnn-vulkan`, HEAD `999ff0f` "Tile DiT FFN, AdaLN and attention with full
sequence context". Constants in `src/h3_config.h` are **identical to ours** - 50 DiT blocks, width 5376, FFN 14336,
56 heads x 128, 24 video latent channels, 32 audio, 16x spatial, 24 fps, VAE tile 16 / overlap 4 / stride 12,
17 clip frames -> 5 clip latents, and `kMaxClipFrames = 345` (14.4 s) against our 362 (15.08 s). Our geometry was
right; the execution plan was not.

## Rule 1 - FFN and AdaLN are tiled by rows, capped by a memory bound

`src/h3ffn.h:16`

    inline int ffn_tile_rows(int rows, int cap, uint64_t width, uint64_t max_range)
    {
        if (rows <= 0 || cap <= 0 || width == 0) ...
        return rows <= cap ? rows : cap / 4 * 4;
    }

called as `ffn_tile_rows(rows, tile_rows_, max_width, limits.maxStorageBufferRange)`
(`h3ffn.cpp:453`, `shape_memory.cpp:1112`). So the working set is **a fixed row window**, rounded to a multiple of
4, bounded by the device's max storage-buffer range - **never `rows` itself**. Exactly the DMA window: the buffer
size is a constant of the device, not of the sequence.

## Rule 2 - attention tiles **queries**, never keys, and sizes the tile by a 128 MiB score budget

`src/attention_tiles.cpp:28`

    const uint64_t score_budget = 128 * kMiB;
    const uint64_t head_rows = score_budget / row_bytes;

`AttentionTile attention_tile(int queries, int keys, int heads, size_t scalar_bytes, bool flash, bool packed)`
returns `{ rows, heads }`. Keys stay **full** ("full sequence context" in the commit title - the mask and the
softmax see everything), while queries are processed in windows whose score matrix is at most 128 MiB. There is
also a `flash_attention_` path and a `packed` mode.

**128 MiB** is the number. Ours allocates full `M x M` scores in F32: at M=9,309 that is 9309*9309*4 = **347 MB**,
and at the standard M=102,158 it would be **41.7 GB**. That single allocation is impossible on this card and is a
large part of why our block needs 408 MiB of headroom it does not have.

## Rule 3 - a declared memory budget drives the layout, and the host checks headroom

`--ram-budget MiB (0=auto)`, `check_ram_headroom(...)` before image decode and reference inputs,
`allocation_layout.cpp` + `memory_budget.h` decide placement. Memory is a **first-class parameter of the run**, not
something discovered when an allocation fails. That is the structural difference from our engine, where the
allocation either succeeds or silently falls to WDDM-managed host memory and costs 10x.

## What to port, in order

1. **`ffn_tile_rows` equivalent**: replace every `M`-sized transient (x, fc1 out, rms_out, res, temp - 1,535 MB at
   M=9,309) with one fixed row window bounded by `maxStorageBufferRange`, rounded to 4. Removes the 534 MB
   allocation that forced the spill.
2. **Query-tiled attention with a 128 MiB score budget**: keys full, queries windowed. Removes the M^2 F32 score
   buffer (347 MB today; 41.7 GB at the standard - the single hardest blocker to the 15 s spec).
3. **Declared budgets**: make the transient budget a parameter (`H3_MEM_BUDGET`), checked before allocation, so a
   starved run fails loudly instead of degrading 10x silently.
4. Then the dtype and kernel work already queued (f16 slots, f16 GEMM binding, INT8/DP4A) against a working set
   that finally fits.

## The honest expectation

These three rules are what stand between 30.03 s/Mpx-frame and ncnn's 2.05 s/Mpx-frame on comparable hardware -
not a faster kernel. The kernel is already within reach; the working set is not.
