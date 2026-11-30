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

- **G0 — path is live.** ✅ `build/obama/takes_eng/S01_probe.mp4` — 448x256, 22 frames, white
  studio, hands seating a dark crown, prompt steered it. TE 136 s, probe 43.9 s, 2-step 46.5 s.
- **G1 — geometry is build-time.** ✅ `-DLATENT_T` compiles; T=7 old vs new build, same text,
  1 step: both `sha256 6c4a9073…`. Negative control: T=13 refuses to compile (`C1189`).
- **G2 — T=12 actually works.** ✅ 39 frames, 1.63 s, 1344 patches, 2 steps in 47.4 s.
  Latent 1344x24 mean -0.2277 std 2.5567 nan 0; decoded `T12_probe_video.mp4` shows a man in a
  white studio lowering a crown onto his head across all 39 frames — coherent, photographic,
  no drift. **The 0.92 s ceiling is gone.**
  Also found here: `H3_AUDIO_ROWS` was being silently clamped to the compiled value, which
  built a 1493-token rope table while claiming 1549. Fixed and announced (commit `7b568a1`).
- **G3 — portrait.** `build/h3vk2_pi_tiled_p37.exe` = T=37, latent 28x16 → 256x448, 124 frames,
  4144 patches, 414 audio rows. In flight.
- **G4 — 5.17 s in one take.** T=37 native; 480x864 (latent 30x54) is 14,985 patches and is
  **not** attempted yet — measure G3's step time first.
- **G5 — the film.** 12 takes → `tools/slopcannon_assemble.py` (slot warp, concat, song master,
  gate table) → captions from `tools/mv_type.py`.

Decode: CPU fp32 vs GPU fp16 of the same T=12 latent agree to mean |Δ| 0.06/255, p99 1 LSB,
max 12/255 (cos 0.99899 on 8-bit pixels). GPU fp16 is what the reference itself runs, so that
is the delivery path; CPU fp32 stays available as the slow oracle.

## Known gap that will show in the film

The engine has **no image conditioning**: `src/wubumm_h3_control.h` defines a ControlNet branch
whose forward pass returns -1 (deliberately unimplemented), and nothing injects a first-frame
latent. So identity cannot come from the 8 refs yet. Until fl2va lands, the cut mixes engine
takes (world, motion, the chair ring, the basement) with the reference stills for likeness.

## Why this ordering

The film needs shots. The shots need T>7. T>7 needs the claim re-tested now that the
conditioner is right. Everything else (captions, song grid, refs, assembly) already
works and is proven by v8.
