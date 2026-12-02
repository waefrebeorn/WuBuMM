# Wiring plan: move the qkv and out GEMMs onto the verified f16 path

Everything needed now exists and is verified. This is the mechanical plan, with the line numbers, so it is not
re-derived.

## What is already true

| piece | state |
|---|---|
| `gemm_tiled_f16_shader` registered | `src/wubumm_vk2.c:3477`, **3 buffers, 6 push** - identical dispatch shape to `gemm_tiled_shader` (33) |
| tensor-core f16 GEMM (v5, cooperative matrix) | `wubumm_vk_gemm_f16cm`, `src/wubumm_vk2.h:131` |
| f16 dequant | `wubumm_vk_convrot_i8_f16`, **ALL PASS** on real weights (`b5bd8fd`), every row written, cos 1.0000000, maxabs 8.686e-04 |
| f16 FFN path | `H3_VK_F16`, **default ON** (`h3vk2_safetensors_v2.c:1668-1679`), runs "the three big FFN GEMMs" on v5; allocates its buffers at `:1714` and falls back to FP32 with a loud message at `:1766` |
| f16 cast helper | `h3_cast_f16_shader`, `:3479`, 2 buffers 1 push |
| proof f16 is active in clean runs | no `H3_VK_F16 alloc failed` line in `_q_t82.log` or `_q_t32.log` |

So the FFN already runs f16 and the FFN is *not* the 88% - `gemm_tiled_shader` (33) still carries the **qkv** and
**out** GEMMs in F32. Those two are the remaining cost, and their weights are the ones dequantised to F32 at
1,540 MB per block.

## The change

1. **Allocate f16 destinations** for `dq` (qkv) and `bo` (out) at **half** the current bytes, beside the existing
   FFN f16 buffers (`:1714`).
2. **Dequantise into them** with `wubumm_vk_convrot_i8_f16(..., scale_row_offset, rot)` - note the qkv call needs
   the real `rot`, and out_proj `[5376, 7168]` needs `k=7168`, the tensor's true row length, not the first-pass
   value that silently misaligns rows (documented in `tools/extract_i8_parity.py`).
3. **Swap the dispatch** for those two GEMMs from shader 33 to `gemm_tiled_f16_shader` / `wubumm_vk_gemm_f16cm`,
   casting activations with `h3_cast_f16_shader` where the A operand is f32.
4. **Gate it behind `H3_WEIGHT_F16`** defaulting **OFF**, so the default bytes never move:
   - default path must keep latent **`a8e6515d77c290b2c0c50ffb11d8cdc0`** at T=7 (no silent change)
   - `H3_WEIGHT_F16=1` must reach **`cos >= 0.999`** against the default path at T=7, and be scored against
     `e9b53585c550c063e0cc8678d534065f` at T=82
5. **Expect**: VRAM peak falls ~770 MB from 7,580 MiB; `convrot` returns to single-digit ms per call (it is
   277.87 ms today because its F32 destinations spill); `gemm_tiled_shader` stops appearing at 88% of GPU time.

## Why this is the right next move rather than the row window

The row window (ncnn `ffn_tile_rows`) frees VRAM as a function of M. This frees **770 MB that is independent of
M** and is already verified end to end. Do the independent, verified one first; the window then has room to be
built and A/B'd instead of being built under pressure.

## Warning carried forward

Never run two engine instances: a second one silently disables `H3_R2X` staging and the f16 path
(`CONCURRENT_RUNS_CORRUPT_2026-12-02.md`), which would make this wiring look broken when it is not.
