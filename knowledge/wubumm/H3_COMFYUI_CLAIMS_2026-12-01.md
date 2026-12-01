# MiniMax-H3 in ComfyUI: seven claims, 21 controls (third-party results, not ours)

Source: 方知微 @superfang119, X article (2026-12). 21 controlled runs on a **96 GB** card, one seed (20261201), one
character sheet + one rain-night-cafe keyframe. **Not reproduced on our 8 GB Turing rig** — timings do not transfer, the
mechanisms are what we take.

Their verdict on the circulating claims: 4 stand up, 3 are half-true with a fatal missing precondition.

## What transfers to our pipeline

1. **ref_image_size = max is a 480p crutch, harmful at 768p with a multi-view sheet.**
   - The switch exists only on the full-reference node (`MiniMaxH3ReferenceToVideo`), NOT on the first/last-frame node
     (`MiniMaxH3ImageToVideo`).
   - `match` scales the reference to the target video's pixel area; `max` keeps up to 2048 px short side.
   - 864x480: match 28.2 s -> max 36.3 s (+29%), face detail returns, background doubles vanish. Good.
   - 1344x768 with a 4-view sheet: match 44.3 s clean -> max 70.4 s (**1.59x slower**) and it *invents* a full-body
     figure at back-left plus a hair ghost on the light box, because the unused front/back views ride along at 2K into
     every denoising step.
   - Working alternative for face fidelity: crop the frontal close-up as the main reference, or stay at 768p with `match`
     and state the sheet layout in the prompt (e.g. "<Picture 1>" is a 2x2 grid, use only the right-most chest-up crop).

2. **Character sheets: neutral grey #808080, not white #FFFFFF.** White backgrounds make light collars and hair strands
   bleed together. Keep hands empty and naturally down.

3. **Do not generate at 1080p. Generate at the 0.98 MP baseline, then upscale.**
   - Baseline ladder: 1344x768 (landscape), 768x1344 (portrait), 1536x640 (scope); both dimensions multiples of 32.
   - 1920x1088, 124 frames: 213.2 s, face sharpness 127.94, hard dark patch on the cheek.
   - 1344x768 (78.5 s) + RelayVSR 2x, 1-step diffusion upscale (22.6 s, no cache) = 101.1 s total (**2.11x faster**),
     delivering 2688x1536 with sharpness 144.35 (+12.8%) and clean glass/steam detail.
   - For us this is the interesting one: an upscale pass is *cheaper than native high-res* and, on their numbers, better.
     Worth testing on 8 GB where the native-res path is the one that OOMs.

4. **Duration: the "4 to 15 s" rule is wrong; the real limits are the frame grid.**
   - Under 4 s is allowed.
   - The grid is 17k+5 frames; 362 frames is the hard ceiling.

5. **Negative prompts backfire on the audio/talking branch.** Telling it "Do not speak" made the subject actually speak
   (fake Chinese) — the model attends to the mentioned concept. Their capture is on video with sound. Rewrite as a
   positive constraint on what should happen, not a negation of what should not.

## What we should do with this

- Add to the H3 retake sweep: `ref_image_size` match/max at our working resolution, measured for ghosting, not only face
  score. Their result predicts max is a net loss above the baseline canvas.
- Test the RelayVSR-style 2x upscale path against native high-res **on the 8 GB card**, since that is where the two paths
  diverge in feasibility, not just speed.
- Keep frame counts on 17k+5 and below 362; do not encode a 4 s floor anywhere.
- Rewrite negative prompts that name the unwanted behaviour.

Status: claims only. Nothing here is verified by us; the numbers are theirs, the mechanisms are what we adopt.
