# Masked V2V in our engine, and the exact semantics the ecosystem uses

Sources read this pass: `kustomzone/ComfyUI-H3-MAINodes` (`h3_repair.py`, the `H3 V2V Init` node
documentation), `panghea/ComfyUI-MiniMax-H3-Inpaint-Tools` (README), plus the earlier face packs. The
implementation below was then verified against our own engine by three exactness tests, not by inspection.

## The semantic, in one line of ComfyUI

```python
out = out * denoise_mask + latent_image * (1 - denoise_mask)
```

`out` is the model's clean prediction, applied **at every step** — not a composite at the end. That is why
"untouched areas come back identical instead of similar". Our sampler is `x_s = x0 + s*eps`
(Euler: `x_{s2} = (s2/s1)*x_{s1} + (1 - s2/s1)*x0`), so replacing `x0` with
`mask*x0 + (1-mask)*z0` before the Euler step is the same thing in our parameterisation.

## What is now in the engine

    H3_INIT_LATENT=<file>   z0, raw [24,T,H,W] f32, with or without our 4-int header
    H3_START_STEP=<k>       entry index into the shifted schedule (work proportional to what is left)
    H3_MASK=<file>          one f32 per VIDEO TOKEN CELL, [T][H][W] in token order
                            1 = regenerate, 0 = pin; requires H3_INIT_LATENT

A token cell is 32x32 px (2x2 latents at the VAE's 16x stride) — the same "~16 px cell" granularity the
node docs describe, except H3's grid makes it 32. A mask may not be finer than a token: MAINodes says the
same thing from the other side, "H3 V2V Init max-pools any mask onto the token clock".

### Verified (32x32 smoke, 13 token cells, 3-step schedule)

    mask all 0  -> output bit-identical to z0           max|d| 0.0
    mask all 1  -> output bit-identical to unmasked run max|d| 0.0
    half mask   -> pinned 7 cells bit-identical to z0   max|d| 0.0
                   live 6 cells differ from the unmasked run (max|d| 0.95)  <- expected, not a bug

The live region legitimately changes when neighbours are pinned: a pinned token's noised state differs from
the unmasked run's, so attention over the sequence sees different values. Masking is a whole-trajectory
edit, not a crop.

### A bug this caught in my own earlier work

The first "V2V verified" run was reading the wrong bytes: saved latents start with a 4-int header
`[C,T,H,W]` (16 bytes), and the reader was taking `latent_n` floats from offset 0 — silently consuming the
header as 4 floats and dropping the last four latent values. It still "worked" and still produced
proportional timing, which is exactly how a wrong result passes a loose test. The reader now detects the
header and validates the geometry, and the tests above are exact equality, so it cannot pass that way again.

## The rest of the recipe, with their numbers

**Audio rides the mask, not the sigma schedule.** H3 denoises video and audio as ONE joint latent
(`comfy.nested_tensor.NestedTensor` wrapping `[video, audio]`), so a schedule cannot set per-modality
behaviour; a nested mask of `[zeros(video), ones(audio)]` holds the picture still and re-rolls only sound.
Their measured cost: 845 s for a full generation vs **360 s for an audio-only re-roll** at 1664x928/107f on
a 3090, picture bit-preserved, and the new take is written against the mouths already on screen because the
pinned video is attended at every step. **We cannot do this yet**: our engine has no audio latent state in
the loop (the audio rows are predicted and read for parity, never Euler-updated), so audio pinning needs
that state first.

**Schedule facts worth not re-learning:**

* `BasicScheduler` with `denoise < 1` still runs `steps` iterations — it shortens the sigma range, not the
  step count. (Our `H3_START_STEP` + `H3_SIGMA_POINTS` split is the same distinction, correctly.)
* A shortened schedule lands off the trained grid: "not a trained PDD block boundary".
* **A masked pass needs real noise** — `DisableNoise` collapses the inpaint term and the region comes back
  as coloured blocks.
* 25 steps came back worse than 8 on a masked repair; the distilled pass was worse than the plain model at
  equal step count.
* Encoding a clip into a latent needs `length % 17 == 5`; an invalid length silently comes back shorter.
* "Generate small, upscale the latent, finish at full size does not pay off" — H3's sample depends on
  resolution, so you get a *different* clip, not a cheaper one (0.4 → 1.5 MP took 705 s against 845 s
  direct, and never formed legible Japanese).
* Latent geometry is `pixels / 16` spatially; 107 frames → `T = 32`; one latent frame ≈ 3.3 rendered frames
  ≈ 0.14 s at 24 fps. Audio latent is `(1, 32, 2, 178)` and does not scale with resolution.

**MAINodes' V2V Init dials**, for the same feature set in our terms: `mask` (1 = regenerate), `invert_mask`,
`mask_feather` (0 = hard token cells), `time_varying` (our per-token mask keeps its time axis; the default
there unions the mask over time so the boundary never moves — a moving boundary can pop), `freeze_threshold`
+ `oracle_samples` (freeze the background to a baseline by motion heat), and `audio_strength` /
`audio_prefix_ticks` / `audio_prefix_release_ticks` (0.5 "follow the original performance", 0.0 "pin the
track outright"), where a 39-frame carried handle is exactly 65 audio ticks.

**Repair doctrine (worth adopting wholesale):** *regeneration masks snap to latent tokens; splices are
free.* Extend the mask where the grid forces it, then choose splice points for picture reasons — enter in
quiet motion, exit ON a shot cut whenever one is near, leave every untouched frame as original pixels.
Their measured seams: snapping a mask across a cut and letting the model invent the next shot's first frames
popped at **2.6x** the clip's median frame delta (2.3x after extending the mask through the cut), while
handing back to the original AT its own cut gave entry **0.21x** and exit within 1.8% of the source's own cut
delta, with outside-splice difference **exactly 0**. Token spans: frames group in 17s, each group is 5
tokens covering (1,4,4,4,4) frames, so every fifth token is a singleton on a 17-multiple — "frames 45-47"
becomes "regenerate 43..50".

## The audio half was frozen — a real correctness bug, now fixed

Reading the Inpaint Tools note ("H3 denoises video and audio as one joint latent, so a schedule cannot set
per-modality behaviour") made me look at the audio path, and it was wrong in a way parity could never catch:
`audio_lat` was allocated, patched into the audio rows **once before the step loop**, and never updated. Every
step after the first conditioned on the step-0 (zero) audio embedding, and the audio output was whatever the
last step predicted from it. Single-forward parity is blind to this by construction — it compares one forward.

Now, in lockstep with video:

    audio latent noised at the same sigma (H3_AUDIO_INIT=noise; default stays zero so the oracle gate is
    unaffected), re-patched into the audio rows every step, Euler-stepped with the same (sigma, sigma_next),
    and pinnable with H3_AUDIO_MASK=0

Verified (32x32, 3-step schedule, final sigma_next = 0):

    H3_AUDIO_MASK=0, 3 steps -> final audio latent bit-identical to the entry latent   max|d| 0.0
    no pin,          3 steps -> audio latent moves                                  max|d| 4.22

So the joint AV denoise is now symmetric, and `H3_AUDIO_MASK=0` gives us the engine side of the node's
"audio-only re-roll against a fixed picture" (their cost: 845 s full vs 360 s audio-only, picture
bit-preserved).

**Known deviation, recorded deliberately:** real generations must pass `H3_AUDIO_INIT=noise`. The oracle was
built with zero audio rows, so parity keeps zeros by default; flipping the default (and re-basing the oracle)
is a one-line change plus a gate rebase, not a design question.
