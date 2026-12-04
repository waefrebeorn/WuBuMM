# DWD pixel refiner — port spec (generated from the checkpoint)

Source model: `minimax_h3_pi2step_1_5_i8_v2.safetensors`
This module is what lets pi-H3 1.5 skip the video VAE decoder (DWD = Decoding Without a Decoder).

## Why it matters here

- The VAE decode is currently **uninstrumented** in this engine: no `TIMING vae` line exists.
- Upper bound on what DWD removes, from run `build/vkpure.log`: TOTAL **108.19 s** against
  **89.3 s** of summed block compute => decode + audio + IO is **<= 18.9 s (~17%)** of a run.
- The 1.5 sampling grid is already correct in-engine (`max_raw_t=1.0`, `fss=0.5`, auto-detected
  at `h3vk2_safetensors_v2.c:2968-2977`), so **the only missing piece is this refiner**.

## Shape

- 171 tensors, 8 transformer blocks, ~589.4M params
- int8 convrot: every big weight carries `weight_scale` and a `comfy_quant` U8 blob (same
  packing as the DiT blocks already ported in `src/wubumm_convrot.c`)

## Tensor inventory (exact, from the file)

| tensor | shape | dtype |
|---|---|---|
| `dwd_norm_out.linear.bias` | [10752] | F16 |
| `dwd_norm_out.linear.weight` | [10752, 8] | F16 |
| `dwd_pixel_refiner.blocks.0.attn.to_out.bias` | [2048] | F16 |
| `dwd_pixel_refiner.blocks.0.attn.to_out.comfy_quant` | [72] | U8 |
| `dwd_pixel_refiner.blocks.0.attn.to_out.weight` | [2048, 2048] | I8 |
| `dwd_pixel_refiner.blocks.0.attn.to_out.weight_scale` | [2048, 1] | F32 |
| `dwd_pixel_refiner.blocks.0.attn.to_qkv.bias` | [6144] | F16 |
| `dwd_pixel_refiner.blocks.0.attn.to_qkv.comfy_quant` | [72] | U8 |
| `dwd_pixel_refiner.blocks.0.attn.to_qkv.weight` | [6144, 2048] | I8 |
| `dwd_pixel_refiner.blocks.0.attn.to_qkv.weight_scale` | [6144, 1] | F32 |
| `dwd_pixel_refiner.blocks.0.ff.w1.bias` | [16384] | F16 |
| `dwd_pixel_refiner.blocks.0.ff.w1.comfy_quant` | [72] | U8 |
| `dwd_pixel_refiner.blocks.0.ff.w1.weight` | [16384, 2048] | I8 |
| `dwd_pixel_refiner.blocks.0.ff.w1.weight_scale` | [16384, 1] | F32 |
| `dwd_pixel_refiner.blocks.0.ff.w2.bias` | [2048] | F16 |
| `dwd_pixel_refiner.blocks.0.ff.w2.comfy_quant` | [72] | U8 |
| `dwd_pixel_refiner.blocks.0.ff.w2.weight` | [2048, 8192] | I8 |
| `dwd_pixel_refiner.blocks.0.ff.w2.weight_scale` | [2048, 1] | F32 |
| `dwd_pixel_refiner.blocks.0.norm1.weight` | [2048] | F16 |
| `dwd_pixel_refiner.blocks.0.norm2.weight` | [2048] | F16 |
| `dwd_pixel_refiner.blocks.0.scale1` | [2048] | F16 |
| `dwd_pixel_refiner.blocks.0.scale2` | [2048] | F16 |
| `dwd_pixel_refiner.blocks.1.attn.to_out.bias` | [2048] | F16 |
| `dwd_pixel_refiner.blocks.1.attn.to_out.comfy_quant` | [72] | U8 |
| `dwd_pixel_refiner.blocks.1.attn.to_out.weight` | [2048, 2048] | I8 |
| `dwd_pixel_refiner.blocks.1.attn.to_out.weight_scale` | [2048, 1] | F32 |
| `dwd_pixel_refiner.blocks.1.attn.to_qkv.bias` | [6144] | F16 |
| `dwd_pixel_refiner.blocks.1.attn.to_qkv.comfy_quant` | [72] | U8 |
| `dwd_pixel_refiner.blocks.1.attn.to_qkv.weight` | [6144, 2048] | I8 |
| `dwd_pixel_refiner.blocks.1.attn.to_qkv.weight_scale` | [6144, 1] | F32 |
| `dwd_pixel_refiner.blocks.1.ff.w1.bias` | [16384] | F16 |
| `dwd_pixel_refiner.blocks.1.ff.w1.comfy_quant` | [72] | U8 |
| `dwd_pixel_refiner.blocks.1.ff.w1.weight` | [16384, 2048] | I8 |
| `dwd_pixel_refiner.blocks.1.ff.w1.weight_scale` | [16384, 1] | F32 |
| `dwd_pixel_refiner.blocks.1.ff.w2.bias` | [2048] | F16 |
| `dwd_pixel_refiner.blocks.1.ff.w2.comfy_quant` | [72] | U8 |
| `dwd_pixel_refiner.blocks.1.ff.w2.weight` | [2048, 8192] | I8 |
| `dwd_pixel_refiner.blocks.1.ff.w2.weight_scale` | [2048, 1] | F32 |
| `dwd_pixel_refiner.blocks.1.norm1.weight` | [2048] | F16 |
| `dwd_pixel_refiner.blocks.1.norm2.weight` | [2048] | F16 |
| `dwd_pixel_refiner.blocks.1.scale1` | [2048] | F16 |
| `dwd_pixel_refiner.blocks.1.scale2` | [2048] | F16 |
| `dwd_pixel_refiner.blocks.2.attn.to_out.bias` | [2048] | F16 |
| `dwd_pixel_refiner.blocks.2.attn.to_out.comfy_quant` | [72] | U8 |
| `dwd_pixel_refiner.blocks.2.attn.to_out.weight` | [2048, 2048] | I8 |
| `dwd_pixel_refiner.blocks.2.attn.to_out.weight_scale` | [2048, 1] | F32 |
| `dwd_pixel_refiner.blocks.2.attn.to_qkv.bias` | [6144] | F16 |
| `dwd_pixel_refiner.blocks.2.attn.to_qkv.comfy_quant` | [72] | U8 |
| `dwd_pixel_refiner.blocks.2.attn.to_qkv.weight` | [6144, 2048] | I8 |
| `dwd_pixel_refiner.blocks.2.attn.to_qkv.weight_scale` | [6144, 1] | F32 |
| `dwd_pixel_refiner.blocks.2.ff.w1.bias` | [16384] | F16 |
| `dwd_pixel_refiner.blocks.2.ff.w1.comfy_quant` | [72] | U8 |
| `dwd_pixel_refiner.blocks.2.ff.w1.weight` | [16384, 2048] | I8 |
| `dwd_pixel_refiner.blocks.2.ff.w1.weight_scale` | [16384, 1] | F32 |
| `dwd_pixel_refiner.blocks.2.ff.w2.bias` | [2048] | F16 |
| `dwd_pixel_refiner.blocks.2.ff.w2.comfy_quant` | [72] | U8 |
| `dwd_pixel_refiner.blocks.2.ff.w2.weight` | [2048, 8192] | I8 |
| `dwd_pixel_refiner.blocks.2.ff.w2.weight_scale` | [2048, 1] | F32 |
| `dwd_pixel_refiner.blocks.2.norm1.weight` | [2048] | F16 |
| `dwd_pixel_refiner.blocks.2.norm2.weight` | [2048] | F16 |
| `dwd_pixel_refiner.blocks.2.scale1` | [2048] | F16 |
| `dwd_pixel_refiner.blocks.2.scale2` | [2048] | F16 |
| `dwd_pixel_refiner.blocks.3.attn.to_out.bias` | [2048] | F16 |
| `dwd_pixel_refiner.blocks.3.attn.to_out.comfy_quant` | [72] | U8 |
| `dwd_pixel_refiner.blocks.3.attn.to_out.weight` | [2048, 2048] | I8 |
| `dwd_pixel_refiner.blocks.3.attn.to_out.weight_scale` | [2048, 1] | F32 |
| `dwd_pixel_refiner.blocks.3.attn.to_qkv.bias` | [6144] | F16 |
| `dwd_pixel_refiner.blocks.3.attn.to_qkv.comfy_quant` | [72] | U8 |
| `dwd_pixel_refiner.blocks.3.attn.to_qkv.weight` | [6144, 2048] | I8 |
| `dwd_pixel_refiner.blocks.3.attn.to_qkv.weight_scale` | [6144, 1] | F32 |
| `dwd_pixel_refiner.blocks.3.ff.w1.bias` | [16384] | F16 |
| `dwd_pixel_refiner.blocks.3.ff.w1.comfy_quant` | [72] | U8 |
| `dwd_pixel_refiner.blocks.3.ff.w1.weight` | [16384, 2048] | I8 |
| `dwd_pixel_refiner.blocks.3.ff.w1.weight_scale` | [16384, 1] | F32 |
| `dwd_pixel_refiner.blocks.3.ff.w2.bias` | [2048] | F16 |
| `dwd_pixel_refiner.blocks.3.ff.w2.comfy_quant` | [72] | U8 |
| `dwd_pixel_refiner.blocks.3.ff.w2.weight` | [2048, 8192] | I8 |
| `dwd_pixel_refiner.blocks.3.ff.w2.weight_scale` | [2048, 1] | F32 |
| `dwd_pixel_refiner.blocks.3.norm1.weight` | [2048] | F16 |
| `dwd_pixel_refiner.blocks.3.norm2.weight` | [2048] | F16 |
| `dwd_pixel_refiner.blocks.3.scale1` | [2048] | F16 |
| `dwd_pixel_refiner.blocks.3.scale2` | [2048] | F16 |
| `dwd_pixel_refiner.blocks.4.attn.to_out.bias` | [2048] | F16 |
| `dwd_pixel_refiner.blocks.4.attn.to_out.comfy_quant` | [72] | U8 |
| `dwd_pixel_refiner.blocks.4.attn.to_out.weight` | [2048, 2048] | I8 |
| `dwd_pixel_refiner.blocks.4.attn.to_out.weight_scale` | [2048, 1] | F32 |
| `dwd_pixel_refiner.blocks.4.attn.to_qkv.bias` | [6144] | F16 |
| `dwd_pixel_refiner.blocks.4.attn.to_qkv.comfy_quant` | [72] | U8 |
| `dwd_pixel_refiner.blocks.4.attn.to_qkv.weight` | [6144, 2048] | I8 |
| `dwd_pixel_refiner.blocks.4.attn.to_qkv.weight_scale` | [6144, 1] | F32 |
| `dwd_pixel_refiner.blocks.4.ff.w1.bias` | [16384] | F16 |
| `dwd_pixel_refiner.blocks.4.ff.w1.comfy_quant` | [72] | U8 |
| `dwd_pixel_refiner.blocks.4.ff.w1.weight` | [16384, 2048] | I8 |
| `dwd_pixel_refiner.blocks.4.ff.w1.weight_scale` | [16384, 1] | F32 |
| `dwd_pixel_refiner.blocks.4.ff.w2.bias` | [2048] | F16 |
| `dwd_pixel_refiner.blocks.4.ff.w2.comfy_quant` | [72] | U8 |
| `dwd_pixel_refiner.blocks.4.ff.w2.weight` | [2048, 8192] | I8 |
| `dwd_pixel_refiner.blocks.4.ff.w2.weight_scale` | [2048, 1] | F32 |
| `dwd_pixel_refiner.blocks.4.norm1.weight` | [2048] | F16 |
| `dwd_pixel_refiner.blocks.4.norm2.weight` | [2048] | F16 |
| `dwd_pixel_refiner.blocks.4.scale1` | [2048] | F16 |
| `dwd_pixel_refiner.blocks.4.scale2` | [2048] | F16 |
| `dwd_pixel_refiner.blocks.5.attn.to_out.bias` | [2048] | F16 |
| `dwd_pixel_refiner.blocks.5.attn.to_out.comfy_quant` | [72] | U8 |
| `dwd_pixel_refiner.blocks.5.attn.to_out.weight` | [2048, 2048] | I8 |
| `dwd_pixel_refiner.blocks.5.attn.to_out.weight_scale` | [2048, 1] | F32 |
| `dwd_pixel_refiner.blocks.5.attn.to_qkv.bias` | [6144] | F16 |
| `dwd_pixel_refiner.blocks.5.attn.to_qkv.comfy_quant` | [72] | U8 |
| `dwd_pixel_refiner.blocks.5.attn.to_qkv.weight` | [6144, 2048] | I8 |
| `dwd_pixel_refiner.blocks.5.attn.to_qkv.weight_scale` | [6144, 1] | F32 |
| `dwd_pixel_refiner.blocks.5.ff.w1.bias` | [16384] | F16 |
| `dwd_pixel_refiner.blocks.5.ff.w1.comfy_quant` | [72] | U8 |
| `dwd_pixel_refiner.blocks.5.ff.w1.weight` | [16384, 2048] | I8 |
| `dwd_pixel_refiner.blocks.5.ff.w1.weight_scale` | [16384, 1] | F32 |
| `dwd_pixel_refiner.blocks.5.ff.w2.bias` | [2048] | F16 |
| `dwd_pixel_refiner.blocks.5.ff.w2.comfy_quant` | [72] | U8 |
| `dwd_pixel_refiner.blocks.5.ff.w2.weight` | [2048, 8192] | I8 |
| `dwd_pixel_refiner.blocks.5.ff.w2.weight_scale` | [2048, 1] | F32 |
| `dwd_pixel_refiner.blocks.5.norm1.weight` | [2048] | F16 |
| `dwd_pixel_refiner.blocks.5.norm2.weight` | [2048] | F16 |
| `dwd_pixel_refiner.blocks.5.scale1` | [2048] | F16 |
| `dwd_pixel_refiner.blocks.5.scale2` | [2048] | F16 |
| `dwd_pixel_refiner.blocks.6.attn.to_out.bias` | [2048] | F16 |
| `dwd_pixel_refiner.blocks.6.attn.to_out.comfy_quant` | [72] | U8 |
| `dwd_pixel_refiner.blocks.6.attn.to_out.weight` | [2048, 2048] | I8 |
| `dwd_pixel_refiner.blocks.6.attn.to_out.weight_scale` | [2048, 1] | F32 |
| `dwd_pixel_refiner.blocks.6.attn.to_qkv.bias` | [6144] | F16 |
| `dwd_pixel_refiner.blocks.6.attn.to_qkv.comfy_quant` | [72] | U8 |
| `dwd_pixel_refiner.blocks.6.attn.to_qkv.weight` | [6144, 2048] | I8 |
| `dwd_pixel_refiner.blocks.6.attn.to_qkv.weight_scale` | [6144, 1] | F32 |
| `dwd_pixel_refiner.blocks.6.ff.w1.bias` | [16384] | F16 |
| `dwd_pixel_refiner.blocks.6.ff.w1.comfy_quant` | [72] | U8 |
| `dwd_pixel_refiner.blocks.6.ff.w1.weight` | [16384, 2048] | I8 |
| `dwd_pixel_refiner.blocks.6.ff.w1.weight_scale` | [16384, 1] | F32 |
| `dwd_pixel_refiner.blocks.6.ff.w2.bias` | [2048] | F16 |
| `dwd_pixel_refiner.blocks.6.ff.w2.comfy_quant` | [72] | U8 |
| `dwd_pixel_refiner.blocks.6.ff.w2.weight` | [2048, 8192] | I8 |
| `dwd_pixel_refiner.blocks.6.ff.w2.weight_scale` | [2048, 1] | F32 |
| `dwd_pixel_refiner.blocks.6.norm1.weight` | [2048] | F16 |
| `dwd_pixel_refiner.blocks.6.norm2.weight` | [2048] | F16 |
| `dwd_pixel_refiner.blocks.6.scale1` | [2048] | F16 |
| `dwd_pixel_refiner.blocks.6.scale2` | [2048] | F16 |
| `dwd_pixel_refiner.blocks.7.attn.to_out.bias` | [2048] | F16 |
| `dwd_pixel_refiner.blocks.7.attn.to_out.comfy_quant` | [72] | U8 |
| `dwd_pixel_refiner.blocks.7.attn.to_out.weight` | [2048, 2048] | I8 |
| `dwd_pixel_refiner.blocks.7.attn.to_out.weight_scale` | [2048, 1] | F32 |
| `dwd_pixel_refiner.blocks.7.attn.to_qkv.bias` | [6144] | F16 |
| `dwd_pixel_refiner.blocks.7.attn.to_qkv.comfy_quant` | [72] | U8 |
| `dwd_pixel_refiner.blocks.7.attn.to_qkv.weight` | [6144, 2048] | I8 |
| `dwd_pixel_refiner.blocks.7.attn.to_qkv.weight_scale` | [6144, 1] | F32 |
| `dwd_pixel_refiner.blocks.7.ff.w1.bias` | [16384] | F16 |
| `dwd_pixel_refiner.blocks.7.ff.w1.comfy_quant` | [72] | U8 |
| `dwd_pixel_refiner.blocks.7.ff.w1.weight` | [16384, 2048] | I8 |
| `dwd_pixel_refiner.blocks.7.ff.w1.weight_scale` | [16384, 1] | F32 |
| `dwd_pixel_refiner.blocks.7.ff.w2.bias` | [2048] | F16 |
| `dwd_pixel_refiner.blocks.7.ff.w2.comfy_quant` | [72] | U8 |
| `dwd_pixel_refiner.blocks.7.ff.w2.weight` | [2048, 8192] | I8 |
| `dwd_pixel_refiner.blocks.7.ff.w2.weight_scale` | [2048, 1] | F32 |
| `dwd_pixel_refiner.blocks.7.norm1.weight` | [2048] | F16 |
| `dwd_pixel_refiner.blocks.7.norm2.weight` | [2048] | F16 |
| `dwd_pixel_refiner.blocks.7.scale1` | [2048] | F16 |
| `dwd_pixel_refiner.blocks.7.scale2` | [2048] | F16 |
| `dwd_pixel_refiner.feature_expand.bias` | [8192] | F16 |
| `dwd_pixel_refiner.feature_expand.weight` | [8192, 5376] | F16 |
| `dwd_pixel_refiner.first_frame_proj_out.bias` | [768] | F16 |
| `dwd_pixel_refiner.first_frame_proj_out.weight` | [768, 2048] | F16 |
| `dwd_pixel_refiner.norm_out.bias` | [2048] | F16 |
| `dwd_pixel_refiner.norm_out.weight` | [2048] | F16 |
| `dwd_pixel_refiner.proj_out.bias` | [3072] | F16 |
| `dwd_pixel_refiner.proj_out.weight` | [3072, 2048] | F16 |
| `dwd_pixel_refiner.register_tokens` | [1, 4, 2048] | F16 |

## Port order

1. Loader: register `dwd_*` tensors with the existing convrot int8 path; no new quant format.
2. `feature_expand` + `first_frame_proj_out` as plain GEMMs (reuse `h3_linear.c`).
3. One block = attn(to_qkv, to_out, q/k norm) + FFN(w1/w2/w3) - mirror the DiT block code.
4. `dwd_norm_out` (10752-wide) then the pixel head; the output is pixels, not latents, so the
   VAE call is *not* invoked when this path is active.
5. Gate with `H3_DWD=1` and compare against the VAE-decoded frames from the same latents.

## Verification gate

DWD frames vs VAE-decoded frames from identical latents: this is a *different* decoder, so
byte equality is NOT the gate. Use PSNR/SSIM against the reference decoder plus a visual check,
and state the metric explicitly - do not claim cos-sim here, it is meaningless across decoders.
