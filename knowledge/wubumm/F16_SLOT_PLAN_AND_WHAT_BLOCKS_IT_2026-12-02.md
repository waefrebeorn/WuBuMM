# Store the dequantised weights in f16 slots - what is already fixed, and what still blocks it

User's rule (skill `wubu-f16-bits`, rule 1): **"a cast is not a widening"**. Encoding f32 -> f16 then decoding
gives f32 *storage* holding f16 *precision*; that is a false claim about the data. True f32 must ride in a
**container-mode hi/lo slot pair** - the same 16-bit cell as pure payload - not in a wider scalar. And rule: f16
is not a compression, it removes a decode step and buys an instruction the accelerator has, at the cost of bytes.

Applied here: the dequantiser stores **F32 (1,540 MB per block)** for values the f16 tensor-core GEMM immediately
rounds back to f16. That is the anti-pattern the rule names. The right storage is **f16 slots (770 MB)**, with
hi/lo slot pairs only where more than f16 precision is genuinely carried (f64 in four cells, f128 in eight,
exact inverses - never a numeric f16 pretending to be f32).

## What is already fixed in `wubumm_vk_convrot_i8_f16`

The push block was wrong and has been corrected - the comment in the source says so:

    7 words now, matching convrot_i8_f32 and the shader's push block. With 4 the shader could not see k
    (so the store had no row stride) or the scale row offset, and the last three words of the push were
    silently dropped - the same failure mode as a register_shader push_size mismatch.

The historical cos 0.0376 came from exactly that: no `row*k` term meant every row stamped the same 256 floats.

## What still blocks using it

`wubumm_vk_convrot_i8_f16` builds its push as:

    uint32_t p[7] = { src_byte_offset, dst_elem_offset, row_stride_bytes, rows, k, 0u, 0u };
                                                                scale_row_offset ^^  ^^ rot

**`scale_row_offset` and `rot` are hardcoded zero.** The f32 kernel takes both as parameters. The call sites need
them:

- `fc1` is dequantised **twice** into the same scale (`i8_fc1, sc_fc1` -> `bfg` and -> `bf1`) with different
  destination element offsets
- the qkv call passes `rot`, which selects the ConvRot inverse (`H3_CONVROT_GPU`)

So the work is: add `scale_row_offset` and `rot` to the f16 signature and push block, mirror the f32 kernel's
range checks (input/output/scale overruns - the f32 version has all three and this one has none), and confirm the
shader honours the rotation.

## And the binding

`gemm_tiled_shader` binds `StructuredBuffer<float>`. f16 buffers need an f16 GEMM binding - the engine already has
one for the FFN path (`H3_VK_F16`, default ON: tensor-core v5 at **7.72 TFLOPS vs ~4.05 for shader 33**, quality
gate cos 0.999893010 already passed). So the destination is proven; what is missing is extending that binding to
the qkv/out GEMMs that currently go through shader 33.

## Order

1. Extend `convrot_i8_f16` with `scale_row_offset` + `rot` and the three range checks (mirror f32).
2. Point the seven dequant sites at it, allocating f16 weight buffers (770 MB instead of 1,540).
3. Bind the f16 GEMM to those buffers for qkv/out.
4. Gate: `cos >= 0.999` against the F32 path, delta documented; VRAM peak should fall by ~770 MB from 7,580 MiB;
   `convrot` should return to a few ms/call and `gemm_tiled_shader` should stop collapsing.
