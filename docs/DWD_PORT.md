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
Two independent torch references, both run through `build/dwd_parity.exe`:

| gate | reference | rel_L2 | cos | max_abs |
|---|---|---|---|---|
| default path | `gen_dwd_ref.py` (t=2, patch (1,2,2), refiner patch 2, 1 res block, 8-d features) | **7.583e-08** | **1.000000000** | 8.941e-08 |
| first-frame path | `gen_dwd_ref_first.py` (t=4, first patch (2,2,2), period 2) | **7.866e-08** | **1.000000000** | 8.941e-08 |
| colour decode | both | 3.122e-08 / 2.444e-08 | 1.000000000 | 5.960e-08 |

The first-frame reference deliberately uses `first_period=2` with `t=4`, so
`_first_frame_layout`'s order is **not** the identity (`[0,1,4,2,3,5]`) — the interleave is exercised,
not assumed.

Status: ✅ Verified on both paths.

## Bugs these gates caught (each would have shipped as plausible-looking noise)
1. `dwd_unpack_repatch` dropped the innermost `oc` factor of the source index — every pixel read from
   the wrong channel. Caught by index-level comparison, not by eyeballing the permute.
2. With no first-frame head the packed pixels were written to `raw` but never copied into the frame
   buffer the refiner reads, so the refiner ran on **zeros** (cos 0.42).
3. `first_patch` unset still matched `is_first_frame(0, 0)`, routing frame 0 through the empty
   first-frame geometry — integer division by zero (SIGFPE) at `oc = channels / prod(src_patch)`.
4. `feature_expand`'s width is `channels * prod(expansion_shape)` (temporal factor included) and the
   repacked feature map carries exactly `channels` per frame. Getting either wrong overflowed the
   buffer and corrupted the heap (rel_L2 7.5e+34 before the fix).

## Integration contract (from `pipeline_minimax_h3.py`, not inferred)
- The denoiser returns features **only on the last row-timestep-plan step**, and only when the
  transformer has `dwd_linear_head` (`return_features = i == len(row_timestep_plan) - 1 and hasattr(...)`).
- The DWD step then does:
  `features = block_state.features[:, num_condition_video_rows:]` — condition rows are sliced off
  before the head ever sees them.
- The token grid is derived from the latent shape and the transformer's `patch_size`:
  `(num_latent_frames // patch_t, latent_height // patch_h, latent_width // patch_w)`.
- So the engine call is: capture post-norm features at the final step, slice the condition rows,
  flatten to `(t*h*w, inner_dim)`, run `dwd_forward`, then `dwd_color_decode` into the video buffer.
  Nothing else in the sampler changes — the VAE decoder simply does not run.
