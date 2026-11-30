# Obama SlopCannon MV — engine path, 2026-11-29

## Where the project actually is

| artifact | what it is | verdict |
|---|---|---|
| `build/obama/obama_maxxing_MV_v8.mp4` | 59.93 s, 720x1280, 30 fps | **a still-crop edit**, not generated motion: 42 cuts from 3 source photos, 8 crop/zoom variants (`build/obama/shots.tsv`), ASS captions (`tools/mv_type.py`), song master muxed |
| `build/obama/SONG_WORDS_FINAL.json` | 59 words, 6 phrases, CTC-Viterbi on the vocal stem, snapped to audible frames | real measurement; the edit grid |
| `build/obama/track_master.m4a` | 59.906 s, 48 kHz stereo | the master audio |
| `build/obama/refs/R01..R09` | 8 reference stills, 480x864 | identity pack |
| `build/obama/SCENES_LOCAL.json` | 6 scenes, 480x864, len 124, 2 steps, engine :8189 | written for the **ComfyUI** take loop; `takes/` was never produced |
| `build/take_ref2.mp4`, `build/take_local.mp4` | 448x256, **22 frames, 0.917 s** | the only real engine picture to date |

So: the MV exists as an edit of stills. The engine has never contributed a frame to it.
That is the gap this plan closes.

## The engine's hard limit, stated plainly

`h3vk2_safetensors_v2.c` compiles `LATENT_T=7`, `LATENT_H=16`, `LATENT_W=28`:
44.8 by 25.6 latents of a 448x256 picture, **22 frames = 0.917 s at 24 fps**, 784 video patches.
A 60 s song cannot be cut from 0.92 s takes without it reading as a flipbook.

`LATENT_T 7 -> 13` was tried once (commit `fe207fc`) and reverted, recorded as
"out of distribution: the same prompt+seed decodes to a coherent ANIME PORTRAIT".
**That experiment ran while the text encoder was at cos 0.0009 with the reference** —
i.e. while the prompt did not steer at all and the seed wrote the picture. The rejection
is therefore not evidence. It is a suspect claim, and re-testing it is step 1.

## Ladder (each rung is a gate, not a wish)

- **G0 — path is live.** A take through our own binaries today, at the shipped geometry.
  Gate: mp4 exists, 22 frames, frames are not noise, prompt moves it.
- **G1 — geometry is build-time.** `-DLATENT_T=13` compiles, the T=7 golden latent is
  byte-identical after the refactor (negative control: the old binary's `eebe29c5…`).
- **G2 — T=13 actually works.** 2-step T=13 take with the *verified* encoder.
  Gate: prompt-swap sensitivity (two prompts, same seed -> different picture) and a
  decoded take a human would call a shot, not a hallucination.
- **G3 — portrait.** `LATENT_H=28, LATENT_W=16` -> 256x448 native vertical, same token
  count as G2, so the cost is already known.
- **G4 — 5.17 s in one take (optional, expensive).** T=32 at 480x864 = 12,960 patches
  (~13k rows, ~8x the rows, ~66x the attention work). Only after G2/G3, and only with
  the tiled attention path measured first.
- **G5 — the film.** N takes -> cut on the word grid -> song master -> captions ->
  delivery gate (fps, duration, no text collisions).

Decode note: `tools/make_take.py` uses the **reference** torch VAE, which handles any T
via ComfyUI's own chunking. The C11 frame assembler (`h3_vae_frames_c11.c`) refuses
multi-chunk (`T<=7`), so engine-side decode of T>7 is separate work — it is a speed task,
not a blocker for the film.

## Why this ordering

The film needs shots. The shots need T>7. T>7 needs the claim re-tested now that the
conditioner is right. Everything else (captions, song grid, refs, assembly) already
works and is proven by v8.
