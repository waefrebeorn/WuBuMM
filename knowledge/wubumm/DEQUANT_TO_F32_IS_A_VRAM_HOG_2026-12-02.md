# The weight dequant is dequantising to F32 - 1.54 GB per block - and it is why everything spills

Two independent ledger runs, shader names now printed:

| shader | T=32 (M=3,991) | T=82 (M=9,309) | growth |
|---|---|---|---|
| `gemm_tiled_shader` (33) | 92.03 ms/call, 96.0% | 1,914.42 ms/call, 88.0% | **20.8x** |
| `convrot_i8_f32_shader` (82) | 2.98 ms/call, 2.8% | 277.87 ms/call, 11.7% | **93x** |
| everything else | < 6 ms/call | < 20 ms/call | - |

`convrot` is the INT8 weight dequantiser. **Its cost must be independent of M** - it converts a fixed 385 MB of
block weights. It grew **93x**. That is only possible if its **destination buffers** are the problem, not its
arithmetic.

## The arithmetic

    per-block INT8 weights                                 385 MB
    dequantised to F32 (convrot_i8_f32)                1,540 MB   <- per block, per pass
    dequantised to F16 (convrot_i8_f16, exists)          770 MB
    transients at M=9,309 (5 x M*H*4 + M*FD*4)         1,535 MB
    ------------------------------------------------------------------
    F32 dequant + transients                           3,075 MB of a hard 8,192 MiB,
                                                       before attention/MoE scratch, the
                                                       import buffers, the pipeline cache
                                                       and every other resident buffer -
                                                       hence the measured 7,580 MiB peak
                                                       and 408 MiB of headroom.

The engine has a **`wubumm_vk_convrot_i8_f16` that was verified standalone and is never called** - memory of a
correct conversion with no engine path using it. Switching the seven dequant calls per block from F32 to F16
**frees 770 MB**, which is more than twice the 408 MiB of headroom that the GEMM has been fighting for.

## Why this is the right first move, ahead of the DMA window

- It is a change of dtype on an existing, already-verified function - not a new architecture.
- 770 MB is enough to move the 534 MB fc1 transient and the F32 weights back into VRAM, which is precisely the
  condition under which the shader measured **2.5 TFLOP/s at M=3,991** instead of 0.28 at M=9,309.
- It composes with the DMA window: the window makes VRAM flat in M, this makes the resident set smaller in the
  first place. Neither conflicts.
- And it is correct engineering regardless - storing a dequantised copy at double the necessary precision is
  waste whether or not it spills.

## Test

Switch the seven `wubumm_vk_convrot_i8_f32` call sites to the f16 variant, re-run the 3-block T=82 ledger, and
expect: `convrot` back to a few ms per call, `gemm_tiled_shader` from 1,914 ms toward 92-200 ms, VRAM peak from
7,580 MiB down by roughly 770 MB. **Gate: the latent must still be `e9b53585c550c063e0cc8678d534065f`** for the
full T=82 run (f16 intermediate precision will perturb it slightly, so the gate is `cos >= 0.999` against the
F32 path plus a documented delta - a dtype change is allowed to move bits, a default must never move them
silently).
