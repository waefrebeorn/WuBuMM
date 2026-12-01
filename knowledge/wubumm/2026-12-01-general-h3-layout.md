# General H3 packed layout (ref2va / fl2va) in C — verified against ComfyUI's goldens

`src/wubumm_h3_pack_gen.c` implements ComfyUI's `PackedLayout` in C11: reference blocks, keyframe
condition rows with their cond-audio rows, pixel-frame anchors, and the two denoise masks.

```
$ bash tools/h3_gate.sh
build packers            OK
layout fixture           PASS (source-parsed)
golden packed layout     PASS (2 checked, 8 delegated, 0 failed)
golden ref layout        PASS (8 checked, 1 partial, 0 failed of 8)
pack AB vs reference     PASS  8/8 cases
H3 GATE: PASS
```

## What is verified, and against what

| check | reference | scope |
|---|---|---|
| `check_h3_packed_golden.py` | ComfyUI dump (`dev_t2va`, `spec_t2va`) | seq, segments, pos_first/last/sum, mask counts — 45,805 rows total |
| `check_h3_ref_golden.py` | ComfyUI dump (6 `ref_*`, 2 `fl2va_*`) | same aggregates — up to 9,491 rows per case |
| `ab_h3_pack.py` | diffusers `build_packed_sequence` | every row, float64 bit-exact, 8 geometries |
| `check_h3_layout_fixture.py` | golden constants | parses the C, not the JSON |

The two references agree on the overlap (no refs), which is why passing both is meaningful: diffusers
pins the arithmetic exactly (pairwise sum, per-row text tags), ComfyUI pins the general structure
(refs, cond audio, masks) at production geometries.

## Semantics worth remembering

- Row order is `[text | keyframe cond rows | reference blocks | target audio | target video]`, but
  the keyframe anchor cursor is `text_len + Σ ref_t_span(ref)` — refs are *reserved* before keyframe
  rows are placed even though they pack after them.
- `ref_t_span`: image `1.0`, audio `ref_audio_t`, video `max(ref_audio_t, Σ video_t_spans(latent_t))`.
- Keyframe anchor: `cursor + FRAME_RESCALE * frame_index` (float64 pixel frame).
- Ref audio uses **its own** width extremes (`r_w_grid[0]`, `r_w_grid[-1]`), while target audio uses
  the target grid's extremes.
- Target audio and target video share one cursor; audio rows are `audio_t * 2` (stereo), `t` repeated
  per channel, `h = 0`, `w` pinned low then high.
- `img_update` / `audio_update` are 1 only for target rows; cond and ref rows are 0.

## Fixture limitation found

`dev_fl2va_both` records two cond segments but only the *first* anchor's time (`seg_first_pos[1]`), so
the second keyframe's pixel index cannot be recovered from the fixture. The checker emits `PARTIAL`
for it — structure and both target-stream aggregates are still compared (neither depends on
anchors) — rather than inventing a value and calling it a pass.

## Still open

- `h3vk2_safetensors_v2.c` remains t2va-only: it has no keyframe rows, no refs and no masks. The
  builder now exists; wiring it into the safetensors path is the next step, and it needs the ref
  latent packing (image/video latents → per-ref frame grids) on the loader side.
- `src/wubumm_h3_engine.c:386-389` still fabricates tags and uses `pos = i`; that demo has no audio
  rows at all, so it cannot adopt this layout without gaining the audio stream.
