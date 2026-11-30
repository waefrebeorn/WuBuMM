# H3 anchored take breaks in the tail — the experiment that settles it (queued 2026-11-29)

## What is known

| observation | evidence |
|---|---|
| The break is content, not plumbing | the same latent reproduces the break when decoded standalone; disabling VAE spatial tiling changes nothing (`build/obama/qa/S01_notile_*`) |
| The latent is numerically healthy | `tools/latent_stats.py`: cv 0.10-0.13, no NaN, no flat frames |
| It is not the mux or the audio path | reproduced with and without `--audio` |
| Unanchored T=37 at seed 42 was coherent to frame 123 | `build/obama/takes_unanchored/S01.mp4` (pass 1) |
| Anchored runs broke at seed 42 (tail slab), 43 (kaleidoscope from frame 40), 142 (tail slab) | sheets in `build/obama/takes_eng/qa/` |
| Anchored seed 44 was coherent at 0/40/80/110/123 | `build/ab_anchor2_video.mp4` |
| Unanchored seed 44 was coherent | `build/ab_noanch_castlock_video.mp4` |

So the failures correlate with the anchor *and* with the seed, and one anchored run did not fail.
That is not enough to blame the anchor, and it is not enough to clear it.

## The two runs that settle it (same text, same seed, keep latents)

1. `H3_SEED=142`, **no** `H3_ANCHOR`, 2 steps, T=37 -> decode. If it breaks: the seed is the
   variable and the anchor is innocent.
2. `H3_SEED=142`, **with** `H3_ANCHOR=build/obama/anchors_v2/S01.bin`, 2 steps -> decode. Compare
   against the take that just broke at 142.

Gate: the tail of run 1 either holds to frame 123 or it does not. Both outcomes are informative and
both are cheap (2 × ~4 min + decode).

## If the anchor is implicated

The reference does not overwrite frame-0 rows in place. In H3 packing the keyframe/conditioning
latents are a **separate segment** with a mask, re-injected every step. Our `H3_ANCHOR` overwrites
the first frame's rows inside the same tensor the sampler is denoising. The difference is invisible
at step 0 (frame 0 is identical either way) and can accumulate over a 37-frame trajectory.

Fix to try, cheapest first:
- re-inject the anchor **before the patch projection only on step 0**, then leave frame 0 to the
  sampler and re-pin it at save (tests "in-place pinning is the instability");
- append the anchor as extra rows after the video tokens with a per-row mask (the reference's
  actual layout) — needs the pack order and attention mask handling, i.e. the forward refactor.

## If the seed is implicated

Then the 2-step distilled sampler has low-probability degenerate modes and the answer is what
WanGP already ships: Self Refiner (`knowledge/wubumm/sauce_wangp_v20_30_2026-11-29.md`) or Ralston
2S, both of which need the 50-block forward callable more than once per step
(`.hermes/plans/2026-11-29_self-refiner-c11.md`). The forward extraction is the real work, and it
also unlocks two-phase generation for 480x864.
