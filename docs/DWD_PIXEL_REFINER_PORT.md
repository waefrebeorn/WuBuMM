# DWD pixel refiner — port spec (corrected against the reference implementation)

Supersedes `DWD_REFINER_SPEC.md` (which was written from tensor shapes alone and got the
architecture wrong).

**Correction:** the first pass inferred "a second transformer head". Wrong. The reference
(`reference/ComfyUI-piFlow/modules/architectures/sol_h3.py:18`, `SolH3DWDHead`) shows DWD
**is the tail of the Sol-H3 VAE decoder** — 8 of its layers, its final norm and its pixel
projection — reused with the latent embedder replaced by a full-rank linear expansion.
We already host that decoder block code, so this is a head re-use job, not a new
architecture. A shape table is not an architecture; read the code.

## Why this matters

"The decoder is skipped" is the marketing sentence. In the code the decoder's *last*
layers run, on denoiser tokens instead of latents, and emit pixels directly. DWD is
cheaper than a full VAE decode (fewer layers, no 3D conv stack) but it is not free and it
is not a linear head.

## Tensors (exact shapes from the safetensors header)

    H (H3 hidden)          5376
    refiner dim D          2048
    refiner blocks         8
    ff inner               8192      (w1 emits gate+up -> 16384 rows)
    PATCH                  16
    PATCH_T                4
    OUT_CH                 3
    register tokens        [1, 4, 2048]   (S = num_global = 4, plus 1 zero row)

    dwd_norm_out.linear.weight      F16 [10752, 8]   10752 = 2 x 5376 (shift+scale)
    dwd_norm_out.linear.bias        F16 [10752]
    dwd_pixel_refiner.feature_expand.weight  F16 [8192, 5376]
    dwd_pixel_refiner.feature_expand.bias    F16 [8192]
    dwd_pixel_refiner.register_tokens        F16 [1, 4, 2048]

    per block b in 0..7:
      norm1.weight  F16 [2048]   scale1 F16 [2048]
      attn.to_qkv.weight  I8 [6144, 2048] + .weight_scale
      attn.to_qkv.bias    F16 [6144]       (q,k,v fused)
      attn.to_out.weight  I8 [2048, 2048] + .weight_scale
      attn.to_out.bias    F16 [2048]
      norm2.weight  F16 [2048]   scale2 F16 [2048]
      ff.w1.weight  I8 [16384, 2048] + .weight_scale   (gate|up)
      ff.w1.bias    F16 [16384]
      ff.w2.weight  I8 [2048, 8192]  + .weight_scale
      ff.w2.bias    F16 [2048]

    dwd_pixel_refiner.norm_out.weight  F16 [2048]
    dwd_pixel_refiner.norm_out.bias    F16 [2048]
    dwd_pixel_refiner.proj_out.weight  F16 [3072, 2048]
    dwd_pixel_refiner.proj_out.bias    F16 [3072]
    dwd_pixel_refiner.first_frame_proj_out.weight  F16 [768, 2048]
    dwd_pixel_refiner.first_frame_proj_out.bias    F16 [768]

`norm1`/`scale1`/`norm2`/`scale2` are not used the way the first draft guessed: the
reference fuses the RMS norm into the qkv linear (`linear_input_act(attn.to_qkv, x,
"rms_norm", act_weight=blk.norm1)`) and applies `scale1`/`scale2` as per-block
modulation. Confirm each against `NonCausalViT3DDecoder.iter_decode` before coding.

## Structure (verbatim from `SolH3DWDHead`)

    expand(features [1, t*h*w, 5376], (t, h, w)):
        e_h, e_w = pixel_patch[0]//PATCH, pixel_patch[1]//PATCH      # = 2, 2  (8192 = 2048*2*2)
        T, H, W  = t, h*e_h, w*e_w                                   # Sol decoder latent grid
        x[block rows] = feature_expand(f).view(-1,h,w,e_h,e_w,D).permute(0,1,3,2,4,5).reshape(-1,D)
        x[global rows] = cat([register_tokens[0], zeros(1,D)]).repeat(num_blocks, 1)

    refine(x):
        for blk in 8 blocks:                      # NonCausalViT3DDecoder.iter_decode
            qkv = linear_input_act(attn.to_qkv, x, "rms_norm", act_weight=blk.norm1)
            q, k = attn.rms_rope(q, k, pos_embed(ids))
            attention over windows_at[b] pairs + global rows via gslot
            x = blk.post_attention(attn_out, x)
        y = norm_out(x[r0:r1-S]).view(n, H, W, D)
        first frame : first_frame_proj_out(y[:1])  -> (first_t, 3, H*16, W*16)
        later frames: proj_out(y[1:])              -> ((n-1)*PATCH_T, 3, H*16, W*16)
        pixels = pixels * COLOR_STD + COLOR_MEAN; clamp(-1, 1)

Numeric consequences: `PATCH_T - FRAMES_TO_TRIM = 768/(3*16*16) = 1`, so trim = 3 and the
**first frame of each block gets its own one-frame projection**; every later token emits
`PATCH_T = 4` frames. `proj_out` 3072 = 3*4*16*16 confirms 4 frames per token.

## What we already own

- Sol VAE decoder block kernels — the 8 layers are that code with these weights.
- int8 GEMM on the tiled register-stacked path (correct on Turing after the coopmat guard).
- New work: `feature_expand`, block-major row geometry, window/global attention scheduling,
  the two output projections, the colour denorm.

## Port order (each step verifiable alone)

1. Load the 169 `dwd_pixel_refiner.*` + 2 `dwd_norm_out.*` tensors into decoder block structs;
   assert every shape (the table above is the assertion).
2. `feature_expand` + reshape to (t, h, 2, 2, 2048); verify against numpy on one synthetic token.
3. Geometry tables: block-major rows, `slot_rows`, `gslot`, `windows_at` (ring of R slots).
4. Block loop over 8 layers reusing the verified block kernel.
5. `norm_out`, `first_frame_proj_out`, `proj_out`, COLOR_MEAN/STD, clamp.
6. Gate: DWD pixels vs VAE-decoded pixels of the *same* latent (PSNR + warping error).
   DWD-vs-DWD is a gate that cannot fail — the mistake that hid the coopmat divergence.

## Cost

    attention: 4x longer sequence (4 sub-tokens per denoiser token) at 2048 wide, 8 blocks
    ff:        11984*4 x 2048 x 8192 x 2 x 2 x 8  ~ 12.8 TFLOP

Budget it as "one more trunk pass", measure before promising; the windowed attention is
what keeps it from being O(n^2) over the whole frame.
