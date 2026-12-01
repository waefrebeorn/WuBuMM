# ComfyUI's H3 layout: the general (ref2va) reference (2026-12-01)

Fetched `comfy/ldm/minimax/model.py` from ComfyUI master (893 lines) into
`build/_comfy_minimax_model.py` after noticing our golden fixture's header says it was dumped from
that file. It is a **richer** reference than diffusers' `build_packed_sequence`: diffusers covers
`t2va`/`fl2va`, ComfyUI covers **`ref2va`** — reference image/audio/video blocks packed between the
text run and the targets.

## Packed order (module docstring, lines 4-7)

```
[text | cond rows | audio | video]        t2va / fl2va
[text | reference blocks | audio | video] ref2va
```
Image model: `[text | reference images | target image]` (no audio stream).

## Constants (lines 32-35)

`FRAME_PER_TOKEN = (1,4,4,4,4)`, `FRAME_RESCALE = 5/3`, `VISUAL_COND_TIMESTEP = 0.999`,
`AUDIO_COND_TIMESTEP = 1.0`. Timestep domain: the model gets the *video* sigma and derives per-token
`t = 1 - sigma`; audio runs its own shifted schedule (`time_shift_sigma`, video shift 12.0 → audio
3.0) in closed form.

## Semantics that differ from diffusers

| aspect | diffusers `build_packed_sequence` | ComfyUI `PackedLayout` |
|---|---|---|
| refs | absent | image / audio / video blocks, each advancing a `cursor` by `_ref_t_span` |
| keyframe anchor | `"first"` = `num_text`, `"last"` = `num_text + pairwise_sum(spans) - rescale` | `cursor + FRAME_RESCALE * resolved_frame_index` — **any pixel frame**, float64 |
| keyframe audio | absent | `cond_audio` rows via `_audio_grid(cond_t, rt, w_low, w_high)` |
| audio channels | `audio_channels` parameter | stereo hard-coded: `audio_t * 2` rows, `t` repeated twice, `w_low` for the first `t`, `w_high` for the rest |
| media origin | `num_text_tokens` | `cursor` = `text_len + Σ ref spans` (equal when there are no refs) |
| denoise masks | none | `img_update` / `audio_update`, ones only for target rows |

Anchor equivalence check: with no refs, ComfyUI's keyframe at pixels `17n` gives
`num_text + (5/3)·17n`, and diffusers' `"last"` gives `num_text + Σspans − 5/3` where
`Σspans = (5/3)(17n + 5)` ⇒ same value. The two agree at endpoints; ComfyUI generalises to interior
frames.

Temporal grid (`_video_t_grid`, lines 106-109) is `origin + exclusive cumsum(spans)` — sequential,
matching `src/wubumm_h3_pack.c`'s `wubumm_h3_pack_temporal_grid`. The pairwise/sequential split stays
a diffusers-only wrinkle (their `"last"` sums with `spans.sum()`), which our packer already models.

Audio grid (`_audio_grid`, 124-130) confirms our port: `t = cursor + arange(t)` repeated per channel,
`h = 0`, `w` pinned to `w_grid[0]` / `w_grid[-1]`.

Spatial grid (`_frame_grid`, 95-99) uses `_axis_from_sqrt_area(dim, 2, sqrt(h*w))` — area-normalised
and multiplied by 32 (per the fixture's `CANVAS_MULTIPLE`), matching both our packer and
`h3vk2_safetensors_v2.c`.

## Impact on the port

- `src/wubumm_h3_pack.c` is correct for the diffusers subset (verified 8/8 bit-exact) but has **no
  refs, no cond_audio rows and no denoise masks** — so it cannot express `ref2va`, the model's
  headline mode.
- `h3vk2_safetensors_v2.c` implements neither: it is `t2va` only.
- Next: add a general builder (refs + keyframe pixel anchors + cond-audio + `img/audio_update`
  masks) and A/B it against a transcription of `PackedLayout`, using the diffusers overlap as the
  cross-check between the two references.
- Rope detail worth carrying over: ComfyUI casts positions to **float32** before building the
  rotation table (line 560, `pos = position_ids.to(torch.float32)`), while the layout itself is
  float64. Our engine should keep the same cast point.
