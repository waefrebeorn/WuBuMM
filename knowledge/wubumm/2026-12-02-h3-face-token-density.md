# H3 faces: a token-density problem, not a resolution problem

Source: <https://x.com/plasm0/status/2127916301268210057> -> PixelAI Labs' H3 Face Fix for ComfyUI, plus the
two packs it builds on (Carasibana's H3-FaceRefine, tazmannner's H3-FaceDetail). Read from their READMEs;
the arithmetic below was re-derived against our own engine constants rather than taken on trust.

## The load-bearing fact

> "H3's video VAE compresses 16x spatially, and the DiT then patches 2x2 latents, so **every DiT token
> covers 32x32 pixels**. At 1024x576 the model draws on a 32x18 grid." -- H3-FaceDetail README

Checked against our engine, and it holds:

    H3_LATENT_CH      24      (src/wubumm_h3_engine.c:38)
    H3_VIDEO_PATCH    96 = 24 * 1 * 2 * 2   (patch T=1, H=2, W=2)      :34-37
    VAE spatial stride 16     (our VAE verification decoded a 16x16 spatial latent tile to a 256x256 frame)
    => 2 latent * 16 px = 32 px per token,  96 numbers per video token

1024/32 = 32 and 576/32 = 18, which is exactly the 32x18 grid they quote. Two independent statements and
our own constants agree, so this is settled hardware truth, not a vendor claim.

### What it means for output quality

A 35 px face in a 1344x768 wide shot occupies about **1.5 x 1.5 tokens**. There is nowhere to put eyes,
brows and mouth, so the model paints a blob -- and it stays a blob at 1 MP because the face keeps the same
*share* of the frame (~2 tokens at 1376x768). **Raising resolution does not fix faces; raising the face's
token count does.** Re-rendering a frame 4x bigger costs ~10x attention for the same face tokens.

## The recipe everyone converged on (and we have none of it)

1. Detect + track the face per frame, split at hard cuts (PySceneDetect), one track per character per shot.
2. Crop to a **normalised 512 px canvas** so the face is ~60 tokens instead of ~2, and paste back.
   tazmannner packs *every* character's face into ONE atlas canvas with the whole frame above it at half
   size and its regen mask **0** (pinned, never redrawn) so the tiles attend to the real scene: "tiles-only
   redraws pasted stray effects (fireflies) onto faces and boiled more frame to frame".
3. Run **H3 V2V Init with a regen mask** over the tiles only, **pass-1 audio pinned** so mouths keep the
   dialogue, sampled with a **DMAD / Pika Flex turbo LoRA for 4 steps**.
4. Depth of redraw from magnification: 55 px face (~3x) -> sigma **0.70**; 35 px (~5x) -> **0.80**;
   20 px (~10x) -> **0.95** (a shallow redraw keeps the starting blob).
5. Stitch back under a feathered ellipse, one **colour match per shot** (avoids flicker), a **fidelity
   gate** (if the redraw reinvented the head -- more than ~2x the track's usual difference -- keep the
   original frame), and a **geometry lock** (heavily smoothed optical flow, corrects regional drift only,
   keeps the new detail). Their measured win: neck-band shimmer 1.06 -> 0.22.
6. Close-ups are skipped entirely; a clip with no small faces costs only detection.

Frame-skipping matters as much as the rest: "redraw only the frames that hold a face tile" took a 10 s
1 MP fight from 147 s to 92 s with 95 of 260 frames having no small face.

## Cost references (their numbers)

* RTX 5090, 1024x576/124f: **pass 1 (20 steps) = 84 s => 4.2 s/step**; face pass ~45 s of which 24 s is
  sampling (4 steps at magnified tile resolution).
* 1344x768 (1 MP), 2 faces: pass 1 166-172 s.
* Overheads: detection ~5 s CPU every 2nd frame, VAE encode of the canvas 10-15 s, decode ~5 s, stitch ~2 s.

## What this changes for WuBuMM

1. **We have no V2V / partial-denoise path at all.** Every one of these packs needs H3 to accept a video
   latent + a regen mask + a start sigma and keep the rest. Our engine can only start from noise plus text.
   That is a concrete, high-value capability gap -- second pass over a finished clip is *the* quality lever
   the whole community uses, and it is cheaper than a 4x resolution render.
2. **Pinned audio across a second pass** (the audio rows keep pass 1's latents rather than being resampled)
   is part of that path, not a separate feature.
3. **Turbo LoRA is assumed everywhere**: 4-step DMAD, Pika Flex Turbo 8-step HD (3.9 GB adapter),
   pi-H3 2/4-step. Confirms the LoRA priority from the h3-ncnn-vulkan note.
4. **Convrot is the official VAE/text-encoder format too**, not just our DiT experiment: Comfy-Org ships
   `minimax_h3_video_vae_int8_convrot` (2.8 GB) and `qwen3vl_32b_minimax_h3_int8_convrot` (27 GB). Our
   convrot DiT path losing to plain int8 over the full stack (0.9939 vs 0.9987) is therefore an
   implementation gap on our side, not evidence that the format is wrong.
5. **Quality policy for our own takes**: budget faces as tokens, not pixels. A 320 px-wide take at 32 px per
   token gives a 10-token-wide frame; a walk-on character at 40 px is 1.25 tokens and will melt no matter
   what the sampler does.
