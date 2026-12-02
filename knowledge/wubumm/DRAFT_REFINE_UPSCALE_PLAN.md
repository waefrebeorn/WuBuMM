# Draft → refine → upscale: the three-rung take pipeline

Status: **spec** (2026-12-02). Rung 1 and rung 2 are implemented in the engine line already
(`H3_INIT_LATENT` in `src/wubumm_h3_engine.c` reads a z0 and starts the schedule at step *k*);
what this document fixes is what each rung is for and how it is verified.

## Why three rungs instead of one long run

Measured today on the 672x384 / 6-step take: **257 s** total, ~43 s per step. A 2-step 448x256
draft costs a fraction of that (the cheaper geometry and fewer steps both scale the cost). The
expensive thing is not pixels, it is transformer steps — so spend them where they buy the most:
a draft step decides composition, a refine step decides detail, an upscale step decides pixels.

Straight 6 steps at 672x384 spends all six steps doing all three jobs at full cost. The ladder
does the first job at a quarter of the geometry.

## Rung 1 — draft (compose)

`7x16x28` (448x256), 2 steps, seed S. Output: `build/draft_x0.bin` = the final latent
(7,16,28,24 floats, header 8 bytes — same layout as `_abx_before.bin`).

Accept criteria: the draft must contain the right *composition* — subject present, camera move in
the right direction. It need not be sharp. Judged on the decoded frames, not on the latent.

## Rung 2 — refine (detail) at draft resolution

Flow matching resume: the draft latent is an estimate of x0 (it is at sigma = 0), so re-noising it
to sigma_k and running the schedule from k is exact SDEdit:

    z_k = x0_draft + sigma_k * eps        (eps from the same seeded stream, NOT fresh noise)
    run steps k .. N with the normal schedule

Note the eps must be the *same* stream the sampler would have used, otherwise the refine cannot be
compared against a straight N-step run and the seed no longer means anything.

`H3_INIT_LATENT=<path>` + a start-step argument. sigma_k ~ 0.35-0.45 for a 2-step refine: high
enough to erase the mush, low enough to keep the composition the draft paid for.

## Rung 3 — upscale (pixels)

Latent-space upsample, not an external model: the latent is `[24, T, H, W]`, so resampling H,W
(bilinear or Lanczos in (H,W) only — never across T, the temporal axis is already the frame rate)
from 16x28 to 24x42 gives the 672x384 geometry directly. Then re-noise at sigma ~0.45 and run 2-4
steps at the new geometry so the model renders detail that matches the larger pixel grid instead
of magnifying the draft's softness.

Accept criteria: sharpness (mean |grad|) and p99 edge must both beat the draft at the same
resolution, and the face region must show structure (eyes, fingers) at 100% crop.

## Expected cost

    rung 1   2 steps @ 448x256   (cheap)
    rung 2   2 steps @ 448x256   (cheap)
    rung 3   2-4 steps @ 672x384 (~43 s/step today)

Target: better than the 257 s straight run and visibly sharper. If it is slower AND sharper, the
speed work (INT8 GPU dequant) has to land first — that is the current blocker: 3 of the 7 INT8
matrices per block were never reaching VRAM (`VK-UPLOAD: BATCH OVERFLOW ... refusing to grow
mid-batch`, i8_out 0/4096 nonzero bytes), so every block ran against empty out_proj/fc1/fc2 and the
latent was independent of the weights.

## Verification (no claim without an artefact)

1. draft vs straight-6-step: composition agreement (dxcos of the first 4 temporal slices) and
   sharpness ratio.
2. refine: latent cos against a straight N-step run at the same seed must be **>= 0.999** if the
   renoise is exact — anything lower means the noise stream or the schedule index is wrong, and
   that is a bug to find, not a tolerance to widen.
3. upscale: sharpness + p99 at 672x384 vs the same-resolution draft; 100% face crop by eye.

## Open questions

- Does the sampler's noise come from a per-step RNG or one seeded stream? Rung 2 depends on it and
  the answer decides whether `eps` is reproducible across geometries.
- Audio: 74 rows = 74 time steps at 40 fps -> 800 samples/frame at 32 kHz, so 22 video frames at
  24 fps = 37 audio frames = 0.925 s. Any other row count in the latent file is stale and must be
  refused (AUDIO_EXPECT_ROWS guard added).
