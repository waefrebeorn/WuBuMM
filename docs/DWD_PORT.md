# DWD head (Decoding Without a Decoder) — C11 port

Source of truth: `lakonlab/models/architectures/dwd_head.py` (DWDHeadMixin, ConvRefiner,
ConvRefinerResidualBlock), pulled to `code/ref/lakonlab/dwd_head.py`.

## What it removes
The last sampler step's post-norm features go straight to pixels. No video VAE decode. That is the
memory and time win that makes the pi-H3 recipe worth porting; it is a graph change, not a flag.

## Files
- `src/h3vk2_dwd.h` — opaque `h3vk2_dwd`, `dwd_cfg`, `dwd_wget` (borrowed weight callback), pure helpers.
- `src/h3vk2_dwd.c` — linear head(s), repatch, ConvRefiner (feature_down/expand, pixel_embed, N residual
  blocks, out conv), PixelShuffle, frame/channel transpose, RGBColorEncoder decode.
- `src/h3vk2_dwd_parity.c` — gate against a torch reference of the same composition.

## Geometry, taken from the reference (nothing assumed)
- `feature_scale = sqrt(in_channels / projection_channels)`
- `feature_down: Linear(in_channels -> 128, bias=False)`
- `feature_expand: Linear(128 -> channels * prod(expansion_shape), bias=False)`,
  `expansion_shape = (pt, ph // refiner_patch, pw // refiner_patch)`
- `pixel_embed: Conv2d(pixel_channels * refiner_patch^2, channels, 1)` (bias on)
- residual block: `conv3x3 -> SiLU -> conv3x3 -> +x`
- refiner: `pixel_embed(packed) + feature_map -> SiLU -> N blocks -> conv3x3 -> +packed`
- `PixelShuffle(refiner_patch)` then `(frames, C, H, W) -> (C, frames, H, W)`
- colour: `v = x * std + mean`, then `(v + 1) * 0.5` (RGB mean/std defaults `(-0.03,-0.088,-0.188)`,
  `(0.458,0.448,0.45)`)
- first-frame patch may differ only in its **temporal** extent; the reference asserts the spatial
  extent matches, and `dwd_init` refuses a config that violates it.

## Verification
Gate: `build/dwd_parity.exe` vs `C:/Users/eman5/code/Sana/gen_dwd_ref.py` (torch, synthetic weights,
t=2, h=w=2, patch (1,2,2), refiner patch 2, 1 residual block, 8-d features).

| stage | metric | value |
|---|---|---|
| packed pixels | rel_L2 | **7.583e-08** |
| packed pixels | cos | **1.000000000** |
| packed pixels | max_abs | 8.941e-08 (|ref| 3.762) |
| colour decode | rel_L2 | 3.122e-08 |
| colour decode | cos | 1.000000000 |

Status: ✅ Verified on the default (no first-frame patch) path. 🟡 The `first_patch` interleave path
compiles and follows `_first_frame_layout`, but has no gate yet — it needs a reference dump with a
temporal first-frame patch before it can be called verified.

## Two bugs this gate caught
1. `dwd_unpack_repatch` dropped the innermost `oc` factor of the source index — every pixel read from
   the wrong channel. Caught by index-level comparison, not by eyeballing the permute.
2. With no first-frame head the packed pixels were written to `raw` but never copied into the frame
   buffer the refiner reads, so the refiner ran on zeros (cos 0.42).
