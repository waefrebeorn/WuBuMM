# Infinite-length H3 takes: the reference recipe (comfyui-AICG3D, workflow 13)

Source: `github.com/JGRFW/comfyui-AICG3D` (README read 2026-12-02). Not a dependency — it is the
field-proven answer to two problems we have: takes longer than one window, and the soft look of a
low-step / low-resolution decode.

## The five H3 task modes (the API surface worth matching)

| mode | conditioning | what we have today |
|---|---|---|
| T2VA | text only | yes (current takes) |
| I2VA | first-frame image | partial (`H3_ANCHOR` pins frame 0) |
| L2VA | last-frame image | no |
| FL2VA | first + last frame | no |
| Ref2VA | omni reference (subject/photo/video/audio) | partial (anchor) |

Their recommended mode is **Ref2VA**, and the infinite workflow runs a **FL2VA + Ref2VA hybrid**:
each new segment is conditioned on the *previous segment's final frame* as its first frame (FL2VA)
while Ref2VA keeps the subject identity. That is the whole trick — there is no cross-attention to
the previous segment's latents, just first-frame conditioning plus an identity reference.

## Seam handling (the numbers that matter)

- Additive brightness window at the seam is **12 frames**.
- Global brightness alignment is **capped at 0.04** and matches the *low-frequency* colour/light of
  the previous segment's tail frame (this kills the light/dark jump between segments).
- Their changelog records a real bug worth not repeating: fixing the exposure by smoothing the
  brightness transition *in the wrong order* blurred the whole picture. Order: match low-frequency
  gain first, then apply the short window — never blur the frame to hide the seam.
- Audio is carried through unchanged (no re-synthesis per segment).

## Second-pass refinement chain ("二采无限修复")

Segments can be refined after generation by SeedVR2 / RTX VSR / VOSR2, processing segment N after
N-1, writing the result back into the H3 latent, audio untouched, and it works even at `1.0x` (no
scale change). This is the same role as the PixelAI H3 Face Fix pass: **the sharpness of the delivered
frames is a pipeline stage, not a property of the sampler.** Their answer to "mushy decode" is a
restoration pass over the decoded frames, not more sampling steps.

## What we adopt

1. **FL2VA before anything else** — it is the prerequisite for chained takes and it is a
   conditioning change, not a model change (tail latent pins the last frame, same mechanism as our
   frame-0 anchor). This is the next engine feature after the INT8 GPU path is honest.
2. **Seam pass** in C11: low-frequency gain match to the tail frame, cap 0.04, 12-frame window,
   applied to the decoded RGB, never to the latent. Cheap, deterministic, testable — compare seam
   frame-to-frame brightness delta before/after on a two-segment take.
3. **A restoration stage** is the honest fix for the painterly look at low step counts. We already
   own the VAE (verified 1:1), so a detail pass is our own model to train later, not a dependency.

## Not adopted

ComfyUI node graphs, the drag-and-drop workflow JSON, and the RTX VSR path (Windows/DirectML only,
no C11). The mechanism is what we take; the implementation stays ours.
