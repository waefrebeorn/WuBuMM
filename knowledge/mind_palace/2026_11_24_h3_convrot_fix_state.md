# H3 native: state after the ConvRot fix (2026-11-24 ~16:40)

## What the mosaic was
`dequant_i8_rows()` in `h3vk2_safetensors_v2.c` applies a ConvRot un-rotation that
does **not** match the reference dequant of the same int8 + per-row scales:
block-0 qkv came out with **cos 0.785** against comfy_kitchen's dequant and its row
norms moved, so it is neither a permutation nor a scale. Every block GEMM ran on
those weights.

Evidence that isolated it:
* `tools/test_gemm33.c` (shader 33 = `gemm_tiled`) gives cos 1.00000000 and ratio
  1.0000 at the real shape M=944 N=7168 K=5376 — the GEMM shader and its push
  constants were always correct.
* The same GEMM in the engine, same input, same weights, produced cos 0.901 with
  0.58x the magnitude.
* Feeding the engine's own input + numpy's dequant through the vendor block gives
  cos 0.99954, so numpy's dequant is the correct one.

## The fix
`tools/export_checkpoint_f16.py` writes an F16 checkpoint with the INT8 weights
dequantised by that numpy path (optionally folding a pi-H3 LoRA in the same pass),
and `load_block_weights()` takes a float path when a matrix is not I8, skipping
ConvRot entirely. Checkpoints produced:
* `D:/models/h3/minimax_h3_pi2step_f16.safetensors` (37.48 GB)
* `D:/models/h3/minimax_h3_pi4step_f16.safetensors` (37.47 GB, LoRA folded in)

## Verified after the fix
```
engine qkv RMS            0.094057 == numpy 0.094057   (was 0.073852)
V projection              cos 1.00000000, rms 3.0995 vs 3.0995  (was 0.901, 0.58x)
block  0 vs vendor block  cos 0.999346  video 0.983809 @ 7.52 vs 7.41
block 10 (out vs in+1)    cos 0.999998  video 0.999998
block 20                  cos 0.999979  video 0.999982
block 30                  cos 0.999663  video 0.999655
block 40                  cos 0.999788  video 0.999789
2-step latent             dw 0.951 dh 0.965 dt 0.908   spatial std 1.507
4-step latent             dw 0.977 dh 0.971 dt 0.929
```
(The block N test compares the vendor block's output with the engine's block N+1
input — they must be identical, and after F16 rounding they agree to 1e-4.)

## Decode
ComfyUI's H3 VAE is a *chunked* decoder (clip_length 17, token_drop 3, vae_ratio_t
4 → 5 tokens/chunk, 2-token overlap, 3-frame pre-padding): T=7 yields **22 frames**,
not the 28 the C decoder and `vae_ref_decode.py` produce. `tools/comfy_vae_decode.py`
uses the reference implementation and writes frames + MP4 via ffmpeg.
Seam-16 ratio on the 4-step latent: **1.471** (clean 1.15–1.19, broken 2.28); the
28-frame assembly scored 2.6–2.9 on the same latent.

`build/pi4s4_av.mp4`: H.264 448x256, 22 frames @ 24 fps + AAC 32 kHz stereo.

## Open
The renders are coherent scenes but only loosely follow the prompt (a server-room
prompt produced a portrait), and a faint 16-px per-token seam grid remains. Ruled
out so far: block stack (matches to 1e-4), patch packing (channel-major, cells
inner — matches `patchify_video_latent`'s `nctrhpwq->nthwcrpq`), text embeddings
(byte-identical to the prompt), VAE decode frame count, GEMM.
Next suspects: the prompt *format* (`integrated_multimodal_description: [Shot 1] …`
prefix is not used by the reference), and the final layer / audio rows.
