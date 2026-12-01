# How people actually drive H3: character sheets + scene plates as reference images

Source: @SD_Tutorial, 1 Dec 2026, "Teletubbies on Fire" made with MiniMax H3.

The post describes the input set, not the sampler:

- a **3-column sheet per character**: front close-up, front full body, side view
- **two scene plates**: outdoor and indoor
- **props** as separate references: car, helicopter, rocket launcher

That is a reference-image conditioning workflow, and it tells us what the model is actually used for:
identity and set consistency across shots, fed as reference images.

## Why this matters to the port

It ranks our remaining work. The engine today accepts text + a video latent. The workflow above is
impossible with it, no matter how numerically perfect the sampler is, because reference images enter
through the packed sequence (seg kinds 3/4 in our own `seg_name()`, the same segments H3-Ref2V uses
and VMEdit builds on). So:

1. **ref-image / ref-video segments** -- required for the main real-world use case, and the base of
   every editing feature (VMEdit, local motion edit, continuation).
2. **audio branch** -- required by the reference forward contract itself (audio rows are always in the
   sequence), so it is also required for any parity measurement.
3. sampler exotica, distillation, speed -- after those two.

Both 1 and 2 are "the sequence is bigger than text+video", which is the single structural gap of the
whole port. Treat any plan that skips them as a plan to make a text-only toy.
