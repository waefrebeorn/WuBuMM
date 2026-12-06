# Wiring the pi-H3 DWD pixel head into the WuBuMM engine

Status: **norm-out ported and gated; head already gated; nothing wired into a run yet.**
Date: 2026-12-05. Basis: reference source read directly, not inferred.

## What DWD is, in the reference's own terms

`pi-H3 1.5` DWD adapters let the **last sampling step decode pixels directly** from the denoiser's
final hidden states, skipping the video VAE decoder (the stage that produced the anatomy artifact).
The chain is short and now fully known:

```
final hidden states h            [rows, 5376]        (video segment rows only, va:vb)
   |
   v  MiniMaxH3DWDNormOut        (minimax_h3_dwd.py:18-28)
x = layer_norm(h, eps) * (1 + scale[row]) + shift[row]
   (scale, shift) = linear(silu(t_emb)).chunk(2)     linear: 8 -> 2*5376
   row = mod_row // 3            (mod rows are timestep*3 + tag, minimax_h3_dwd.py:47)
   |
   v  SolH3DWDHead               (sol_h3.py:18 ..., ported in src/h3vk2_sol_head.c)
forward_dwd_head(x[None], (latent_t, latent_h/2, latent_w/2))[0]
   |
   v  pixels in [-1,1] -> (p + 1) * 0.5 -> (F, H, W, 3) half
```

Constants that matter:
- `PIXEL_PATCH_SIZE = (32, 32)` — **one H3 video token is 32x32 pixels** (a token is 1x2x2 latents of a 16x VAE).
- The head is called with `latent_h // 2, latent_w // 2` because the VAE patch is `eh = ew = 2`.
- Only the **video** segment decodes: `va, vb, _ = next(s for s in layout.segments if s[2] == "video")`.
- **Positive pass only**: the reference checks `cond_or_uncond == [0]` and fires exactly when the current
  sigma equals the last positive sample sigma.

## Tensor inventory (2-step adapter, `pi_h3_2step_dwd_adapter_int8_convrot.safetensors`)

171 `dwd_pixel_refiner.*` tensors total; 8 decoder blocks.

| tensor | dtype | shape | feeds |
|---|---|---|---|
| `dwd_norm_out.linear.weight` | **F16** | `[10752, 8]` | **new** `h3vk2_dwd_norm_out` (`linear_w`) |
| `dwd_norm_out.linear.bias` | F16 | `[10752]` | **new** `h3vk2_dwd_norm_out` (`linear_b`) |
| `dwd_pixel_refiner.feature_expand.weight` | I8 | `[8192, 5376]` | 2048 * (2*2) <- 5376 |
| ...`.feature_expand.weight_scale` | F32 | `[8192, 1]` | dequant |
| `register_tokens` | F16 | `[1, 4, 2048]` | `registers` |
| `blocks.N.attn.to_qkv.weight` | I8 | `[6144, 2048]` | `qkv_w` |
| `blocks.N.attn.to_out.weight` | I8 | `[2048, 2048]` | `out_w` |
| `blocks.N.ff.w1.weight` | I8 | `[16384, 2048]` | `w1` (2*ffn, ffn = 8192) |
| `blocks.N.ff.w2.weight` | I8 | `[2048, 8192]` | `w2` |
| `blocks.N.norm1/norm2/scale1/scale2` | F16 | `[2048]` | per-block modulation is **pre-baked** — no runtime adaln in the block |
| `norm_out.weight/bias` | F16 | `[2048]` | final LayerNorm |
| `proj_out.weight/bias` | F16 | `[3072, 2048]` / `[3072]` | `3 * (4 * 256)` = 3ch x 32x32 |
| `first_frame_proj_out` | F16 | `[768, 2048]` | `3 * (1 * 256)` |

Note the quantisation: weights are **I8 with a paired `.weight_scale`**; biases/scales/norms are F16.
The loader must dequantise `w[i] * scale[i]` to f32 before handing pointers to the head, which
takes `const float *`. f32 residency ≈ 2.5 GB RAM for the head, acceptable on this 64 GB box.

## What exists in the tree (verified)

| piece | file | state |
|---|---|---|
| Sol-H3 decoder tail (the actual head) | `src/h3vk2_sol_head.c/.h` | **gated: pixels rel_L2 1.699e-07, cos 1.000000000** (docs/PI_H3_RECIPE.md §8) |
| Older LakonLab ConvRefiner DWD | `src/h3vk2_dwd.c/.h` | *wrong variant for these adapters* — kept, not the path |
| Sol block / rope / rows | `src/h3vk2_sol_block.c`, `h3vk2_sol_rope.c`, `h3vk2_sol_rows.c` | gated at cos 1.0 each |
| **DWD output norm (wrapper)** | `src/h3vk2_dwd_norm_out.c/.h` | **new this session — gate 10/10, hand-derivable** |
| adapter weight loading | — | **missing** |
| engine call site | `src/wubumm_h3_engine.c` | engine dumps **latents**; VAE is a separate binary (`wubumm_h3_vae.c`) |

`h3vk2_dwd_norm_out` gate (`build/test_dwd_norm_out.exe`, C11, `-Wall -Wextra -Werror`):
silu(0)=0 ⇒ modulation == bias; row-major `[out][in]` + silu(1)=0.7310586 on all outputs;
unit-variance layer_norm identity then `*(1+scale)+shift`; out-of-range rows rejected.

## Remaining work, in order

1. **Safetensors → f32 loader** (`src/h3vk2_dwd_load.c`): parse the header, map names, dequantise I8
   by `weight_scale`, widen F16, fill `h3vk2_sol_head_w` + `h3vk2_dwd_norm_out_w`. Gate: numeric
   equality of a sample of dequantised tensors against an independent read.
2. **t_emb plumbing**: the engine already builds an 8-dim adaln vector for `final_layer.adaln_proj`
   — feed *that same* vector to `h3vk2_dwd_norm_out_build` (DWD has its own 8→10752 projection).
3. **Call site**: in the engine, at the final step and positive pass only, take the video-row hidden
   states and run norm-out → head → pixels, then emit RGB instead of the latent dump. `H3_DWD=1` env gate.
4. **End-to-end gate**: same seed/latents through (a) VAE decode and (b) DWD; compare perceptually
   *and* numerics where comparable (DWD is a learned decoder, so the gate is "artifact gone + finite +
   colour-correct", not cos-1.0 vs the VAE).
5. Only then: benchmark on the 2080 SUPER and compare against the 62.4 s 2-step baseline.

## Why this is the right path for an 8 GB card

The engine already streams the H3 transformer at 5.2 GB peak on this exact GPU. ComfyUI's dynamic
loading is what spilled 21.6 GB into shared memory and crashed the compositor. DWD shortens the
pipeline by an entire decoder stage, and the head is ~2.5 GB of f32 RAM. See
`research/h3-8gb-vram-2026-12-05/report.md` for the ComfyUI-side numbers.
