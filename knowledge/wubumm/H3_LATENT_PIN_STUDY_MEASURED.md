# H3 latent pinning: studied from the actual media, not the tweet

Source: `github.com/LucianoCirino/h3-side-by-side-chain` (linked by @wildmindai). Character swap with **no
LoRA, no mask network, no fine-tune** - only prompting and latent pinning. This document records what was
**measured from the downloaded video**, plus the C11 implementation and its test.

## 1. The canvas, measured frame-exact (not eyeballed)

Downloaded `docs/2_piece1_full_canvas.mp4`, decoded frame 0 to 8-bit gray and scanned row by row:

| band | rows | height | content x-extent | mean luma |
|---|---|---|---|---|
| **pinned strip** | 0..447 | 448 | 344..1128 (785 wide) | 53.35 |
| **black separator** | 448..465 | 18 | none | 0.11 |
| **generated region** | 466..1279 | 814 | 0..1468 (full width) | 96.46 |

Canvas is **1472x1280 @ 24 fps, 192 frames, 8.000 s**. Source video is **1280x722 @ 24 fps, 532 frames**.

So at latent resolution (v8) the canvas is **184x160**, with the pin covering latent rows **0..55**, a 2-row
separator, and the generated region covering latent rows **58..159** - **63.6 % of the canvas area**.

Three things this proves that a description cannot:

1. The pinned source is **not** the same size as the generated side (785x448 vs 1472x814). Most of the
   resolution budget goes to the new video, which is why the swap looks sharp.
2. There is an explicit **18-row pure-black separator** between the bands. The mask is not a simple half-split;
   a deliberate gap keeps the pinned pixels from bleeding into the generated ones.
3. The pinned strip is **letterboxed with black bars** on both sides. Those bars are part of the pinned region
   and are kept too - the pin is a full-width band, not a floating rectangle.

## 2. The mask and the sampler, stated exactly

- Noise mask: **0 (black) on the pinned band, 1 (white) on the generated band.**
- Sampling starts with the generated band as **pure noise**.
- **At every step the pinned band is restored to the source.** Pinning once at t=0 does not work - the sampler
  drifts it. This is the single load-bearing rule.
- Prompt describes the **whole frame** with timestamps: top = source, bottom = swapped character doing the same
  thing. The README says getting this right is most of the work.
- Chaining: each piece begins with the **last 22 frames** of the previous piece, and those 22 are dropped on
  assembly. 3 runs x 192 frames = 22 s of output.

## 3. Motion measured, not asserted

Frame-to-frame difference energy (luma, `tblend=difference` + `signalstats`, whole canvas):

| clip | diffs | mean | min | max |
|---|---|---|---|---|
| H3 generated canvas | 191 | **12.894** | 0.338 | 34.575 |
| original source | 531 | **12.658** | - | - |

**The generated side reproduces the source's motion magnitude to within 1.9 %.** That is the quantitative
evidence that pinning transfers motion and timing, not merely style - the generated band is not idling, it is
moving as much as the footage it is copying.

Profile of the generated piece, per second: `0.00s 0.95 | 1.00s 0.71 | 2.00s 24.31 | 3.00s 15.88 | 4.00s 16.24 |
5.00s 25.84 | 6.00s 17.92 | 7.00s 8.87`. The first ~2 s are near-static, then the scene activates - useful for
picking which segment of a source to feed the model.

## 4. C11 implementation, verified

`src/h3_latent_pin.{h,c}` - opaque struct, no globals, no I/O:

    h3_pin_t *h3_pin_create(size_t t, size_t h, size_t w, size_t r0, size_t r1);
    size_t    h3_pin_apply(const h3_pin_t *p, float *lat, const float *pinned);
    double    h3_pin_generated_fraction(const h3_pin_t *p);

`tools/test_latent_pin.c` - **PIN TEST: ALL PASS**, and the checks are bit-exact rather than approximate:

- pinned region is **byte-identical** to the source (`memcmp` on the row spans)
- generated region is **untouched** - no bleed across the boundary
- re-pin after a solver step restores the pinned strip **exactly**
- a **NaN** in the generated region does not contaminate the pinned strip
- generated fraction is exactly 5/8 for a 3-of-8 pin
- an inverted row range is **rejected**, not silently ignored

The first version of this test failed and the fault was **in the test**, not the module: it compared the whole
buffer after a solver step, when only the pinned strip is supposed to be restored. Fixed, then passed.

## 5. Why this matters for WuBuMM

This is a **sampling-loop operation on latents**, which means it needs no model change and no new weights - it
fits the engine we already have. Concretely:

- the sampler gains a mask + pin-restore after each solver step, which is exactly `h3_pin_apply`
- one canvas is generated and cropped at the end, so a swap run costs one full-canvas generation, not two
- the canvas is 184x160 latent, i.e. **larger than a 256 px decode tile**, which the VAE tiling work already
  anticipated: decoding must stay tiled

## 6. Next steps

1. Wire `h3_pin_apply` into the sampler loop behind `H3_PIN`, default OFF, so the default path's bytes cannot
   change.
2. Connect it to a real mask source: build the mask from the pinned band geometry above (rows 0..55 pinned,
   separator, generated below) rather than a hand-typed range.
3. Study the second link's subject (Roblox animation) separately - the motion-energy method here measures
   *magnitude*, not *pose*; learning motions for a rigged character needs joint tracking, which is a different
   toolchain and belongs in its own study.
