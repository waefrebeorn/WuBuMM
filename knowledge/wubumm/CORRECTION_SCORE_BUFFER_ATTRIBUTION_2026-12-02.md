# Correction: the M^2 score buffer is in the CUDA attention path, not in the Vulkan allocations I inspected

I wrote in `NCNN_TILING_SPEC_PORTED_2026-12-02.md` that "ours allocates full M x M F32 scores" and quoted
347 MB at M=9,309 and 41.7 GB at the standard. Checking the source before porting anything, the attribution is
**not** what that sentence implies:

- The Vulkan allocations are **M-sized, not M^2**: `gpu_attn_buf` is created with `qkv_bytes`
  (`h3vk2_safetensors_v2.c:1643`), i.e. `total_tokens * ...`, and the out-projection GEMM consumes it
  (`:3559-3561`).
- The attention itself is **not dispatched from this file**. `wubumm_vk_buf_download(vk, gpu_attn_buf, ...)` at
  `:3454` reads back what something else wrote, and the write comes from the **CUDA interop** path - the same one
  whose sync cost measured 34.8 s over 27 calls (`ATTN-SYNC`, 7% of the step).
- There is **no CUDA source in `src/`** for it (the only `scores` arithmetic in the tree is
  `src/_attn_avx2.frag:43`, an AVX2 CPU fragment), so the M^2 buffer, if it exists, lives in whatever binary or
  library that interop calls into.

**Status: UNVERIFIED.** The 41.7 GB figure is a *consequence of the assumption* that the attention materialises a
full F32 score matrix. If it is flash/tiled - which its own name and the ncnn `flash_attention_` option both make
plausible - then no such allocation exists and the number is wrong.

What remains true and measured, independent of this:

- `gemm_tiled_shader` is 88-96% of GPU time and the GEMM runs at **0.30 TFLOP/s when starved vs 2.5-3.06 when
  the working set fits** (`b7aaede`, bisect at T=32/T=82).
- The F32 weight dequant is **1,540 MB per block** vs 770 at f16 (`bab6cad`), and `convrot` grows **93x** with M
  for M-independent work (`bab6cad`).
- M-sized transients are **1,535 MB at M=9,309** against 408 MiB free (`5fa1102`).

Those three are sufficient to justify porting `ffn_tile_rows` and a declared memory budget. **The attention tiling
rule is the one that needs its code read first, not assumed.** Locate the CUDA attention entry point before
claiming anything about its memory.
