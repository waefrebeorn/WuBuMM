# Brainrot asset index — taking what already exists instead of rebuilding it

Research 2026-11-29. The brief was right: the field is pre-built. This index records what exists, what
it is, and what we actually take. Nothing here is a plan to invent; it is a shopping list with sources.

## 1. Reference assets — 24 canonical characters + their audio (taken)

**`huggingface.co/spaces/NeuralFalcon/Italian-Brainrot`** — 48 files, ~39.6 MB, mirrored to
`D:/engines/ComfyUI/models/brainrot_refs/italian_brainrot/`.

Each character ships a **PNG reference and a matching WAV** of the catchphrase — i.e. the exact pair an
identity pipeline needs: a clean reference to condition on, and the audio signature to lip-sync to.
`character.json` is the index: `{"<Name>": {"image_path": ..., "audio_path": ...}}`.

Characters present (24): Bombardiro Crocodilo · Tralalero Tralala · Tung Tung Tung Sahur · Brr Brr
Patapim · Cappuccino Assassino · Lirili Larila · Trulimero Trulichina · Boneca Ambalabu · Bombombini
Gusini · Chimpanzini Bananini · Chimpanzini Cocosini · Chimpanzini Ananasini · Bananita Dolfinita ·
Bluberini Octopusini · Bobrito Bandito · Brri Brri Bicus Dicus · Burbaloni Luliloli · Cocofanto Elefanto ·
Frigo Camello Buffo Fardelo · Giraffe Celeste · Glorbo Fruttodrillo · Il Cacto Hipopotoma ·
La Vaca Saturno Saturnita · Trippi Troppi Troppa Trippa.

Why this matters: it removes the hardest step (getting a consistent, on-model reference per character).
The WAVs also give us a free audio-likeness target for the TTS clone.

## 2. Encyclopedias (context + naming + lore)

- `brainrot.cyou/character` — character encyclopedia with descriptions.
- `italianbrainrotcharacters.com` — full list with visual descriptions ("a shark with three legs in Nike sneakers").
- `github.com/getitalianbrainrot/awesome-italian-brainrot` — community repo, per-character pages and images.
- `cgtrader.com` **Italian Brainrot MEGAPACK, 103 assets** (FBX/GLB/BLEND, VOL.1–6, AI-generated) — paid, but this is the 3D route if we ever go beyond 2D.

Note on canon: the descriptions online are inconsistent and some are crude. Treat the **PNG on the Hub
space** as the visual canon and the JSON key as the name canon. Do not inherit the crude lore text.

## 3. Pipelines already written (study, do not re-derive)

- **`github.com/gallowaysoftware/brainrot`** — a serialized short-form content mill: `ideate → score →
  plan → make`. Uses **ComfyUI :8188 for Qwen-Image stills + Wan2.2 image-to-video + Kokoro voiceover**,
  with both workflow graphs bundled under `internal/pipeline/workflows/`. This is architecturally the
  same machine WuBuMM is, minus our C11 engine. Its `series.json` "bible" (cast, arc, beats, scores) is
  the same idea as our SlopCannon Producer plan.
- **`github.com/HarshiPatel2006/ComfyUI-Workflows`** — **461 ready-to-run workflows**, and category
  **"09 · AI Short Film Pipeline — Krea 2 storyboard + MiniMax H3 short-film director pipeline (48
  workflows)"** is directly ours. Also 125 AI-video, 13 SeedVR2 upscale, 17 audio, 44 batch/automation.
  These are `.json` graphs to drag into ComfyUI — reference implementations for nodes we have not wired.
- **`brainrotshorts.com`** — REST API shape for a render pipeline (`POST project → start render → poll
  for 9:16 MP4`). Useful as an API contract model, not as a dependency.
- **`viralmint.net`** — batch-production / split-screen pipeline writeups; the "render a day's uploads
  in one pass" loop matches our batch ambitions.

## 4. The consensus stack (and how much of it we already own)

The facelessgenie model table independently recommends the same components we have been verifying:

| stage | their default | ours | status |
|---|---|---|---|
| script / lore | Claude Sonnet-class | any LLM | external |
| character stills | FLUX locked reference | FLUX.2 Klein Q4 / Qwen-Image-Edit | acquired |
| scene stills, consistency | GPT Image 2 / Nano Banana Pro | Qwen-Image-Edit + reference-latent | acquired |
| animation i2v + lip sync | Genie Motion / Seedance | **H3 fl2va/ref2va** | verified |
| TTS | **Kokoro 82M** | **Kokoro 82M, verified 1:1** | ✅ done |
| captions | **WhisperX** | whisper-large-v3-turbo | acquired |
| music | **ACE-Step** | ACE-Step v1.5 turbo | acquired |
| upscale | — | SeedVR2 7B nvfp4 | acquired |

The one thing they have that we do not is a *hosted* everything. The one thing we have that they do not
is the renders happening on our own silicon with no refusal layer and no metering.

## 5. The brainrot format, as actually operated

Three layers, universally: **looping background (often muted gameplay) + AI voice reading a story +
word-by-word hard captions** in 1080×1920. Operationally:

- 22–38 s for fruit-drama/talking-object shorts; 40–90 s for story-driven.
- Script 90–200 words; **cut the first half-second** — frame one is the hook.
- 4-beat structure: hook → escalation → twist → payoff.
- Captions: 1–2 words, upper-middle third, heavy font, dark stroke.
- Export 1080×1920 30 fps; post the same file to TikTok/Shorts/Reels.
- Lock 2–3 characters on day one and never re-describe them — reuse the reference.

## 6. What we take, in order

1. ✅ **24 character PNG+WAV pairs** (done) — the reference canon.
2. 🔄 **gallowaysoftware/brainrot** + **HarshiPatel2006/ComfyUI-Workflows** — cloned for study; the H3
   short-film workflows are the immediate read.
3. Per-character **LoRA or reference-latent lock** built from the PNGs, scored with ArcFace.
4. The **beat template** (hook/escalation/twist/payoff, 22–38 s) as a render spec, not prose.

## 7. Rights note (short)

The Italian Brainrot characters are themselves AI-generated community memes with murky provenance, and
the MEGAPACK is a paid AI-generated asset pack. Take the *reference images* as conditioning input;
do not redistribute the packs as our own. Original cast for publication remains the safer footing, and
parody labelling stays in the pipeline as established in `LIKENESS_AND_REFUSALS.md`.
