# MiniMax-H3 packed sequence layout — spec extracted from the reference (2026-12-01)

Source of truth: `diffusers/modular_pipelines/minimax_h3/before_denoise.py`
(`MiniMaxH3BeforeDenoiseStep.build_packed_sequence`, read at lines 267-371 in the vendored
`.venv_wubumm` copy). This is the layout the C11 engine has to reproduce row-for-row; our port has
no `text_token_tags` concept yet, so this note is the gap list.

## Row order

```
[ text | keyframe conditions | target audio | target video ]
```

- `rows_per_frame = (latent_height // patch_h) * (latent_width // patch_w)`
- `num_condition_rows = len(keyframe_anchors) * rows_per_frame`
- `num_audio_rows    = num_audio_latents * audio_channels`
- `num_video_rows    = num_latent_frames * rows_per_frame`
- offsets: `condition_start = num_text_tokens`, `audio_start = condition_start + num_condition_rows`,
  `video_start = audio_start + num_audio_rows`

## position_ids — float64, 3 components `(t, h, w)`

- Text rows: `t = arange(num_text_tokens)`, `h = w = 0`. **Text length shifts the whole media clock.**
- Keyframe condition rows: every row of one block gets one `anchor_time`; `h,w` come from
  `_frame_position_grid(latent_height, latent_width, patch_h, patch_w)`.
  - `"first"` → `anchor_time = float(num_text_tokens)`
  - `"last"` → `anchor_time = float(num_text_tokens) + float(spans.sum()) - _ROPE_FRAME_RESCALE`
    where `spans = ones(num_latent_frames) * _ROPE_FRAME_RESCALE` with
    `spans[offset::len(_ROPE_FRAMES_PER_LATENT)] *= _ROPE_FRAMES_PER_LATENT[offset]`.
- Audio rows: channel-major, `t = num_text_tokens + arange(num_audio_latents)` repeated per channel;
  `h = 0`; `w = width_grid[0]` for the first channel block and `width_grid[-1]` for the rest.
  40 latents/s equals 24 fps * 5/3, so audio and video share one clock.
- Video rows: `t = _temporal_position_grid(num_latent_frames, float(num_text_tokens))`, then the
  frame grid for `h,w`.

## Parity traps (these are why the port will drift if written naively)

1. **Summation order.** The `"last"` keyframe anchor uses numpy's **pairwise** summation
   (`spans.sum()`); the `ref2va` soundtrack span sums the same series **sequentially**. From 16
   latent frames onward the two differ in the last ulp, so the reference keeps both, one per call
   site. Reproduce per call site or bit-equality dies at long sequences.
2. **`text_token_tags`.** Every text row carries a modality tag: `1` (audio/text) normally, but `0`
   (video) for the rows of a keyframe's vision block. `token_tags[text_indices] =
   text_token_tags`. Our C11 packer must carry per-text-row tags, not one tag for the whole text run.
3. **Audio width pinning.** Audio rows are pinned to the two extremes of the width grid, not to a
   computed centre — `width_grid[0]` then `width_grid[-1]`.
4. Frame counts are `17 * n + 5` for `t2va` / `fl2va` (video VAE: `17n+5` pixel frames → `5n+2`
   latent frames), aligned by the caller before the blocks run.

## Consequence for WuBuMM

- `rg text_token_tags` over the C11 sources: **no hits** — the packed builder currently assumes a
  single tag for text. That is a correctness gap for any H3 conditioning that puts vision rows into
  the text block (ref2va keyframes, merged video frames).
- Next step: add `uint8_t* text_token_tags` to the pack input struct and assert row tags in a
  parity harness against `build_packed_sequence` (float64 position_ids compared bitwise, tags exactly).
