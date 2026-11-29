# Production playbook: what "not slop" means, and the Shape Store teardown

Written 2026-11-29. The brief: be the local replacement for Grok Imagine / SlopCannon / funny shows,
and **bad slop is unusable**. So this file defines quality as measurable properties, then takes apart the
best recent example of the form.

## 1. The quality contract (what separates good from slop)

From Grok Imagine reviews that compare it against Kling/Sora/Veo/Wan, the properties that read as
"professional" rather than "AI" are specific and checkable:

| property | pass looks like | slop looks like |
|---|---|---|
| body language | expression tracks the emotional beat | stiff, or uncanny grin held for the whole clip |
| lighting | consistent, motivated, no flicker | exposure pumping, random light shifts |
| depth of field | behaves like a lens, focus pulls land | everything equally sharp, or mush |
| camera | smooth pan / slow push / tracking | jittery drift, unrequested movement |
| temporal stability | subjects hold shape, skin tones stable | faces morph, backgrounds "breathe" with shimmer |
| motion blur | intentional | compression-artifact smear |
| lip sync | tracks the dialogue | flap that ignores phonemes |
| prompt adherence | one clear subject per shot | multi-subject soup, ignored clauses |

Known failure modes of even the best hosted model: characters morph across generations, adherence
degrades on intricate multi-subject scenes, and long prompts hallucinate. **Design around those, do not
prompt against them.**

Hard-won rule from the reviews: *simple, focused prompts; one subject; specify lighting directly; never
stack competing actions in one sentence.* Iteration is cheaper than cleverness.

## 2. Case study — "The Shape Store" (The Infinite Archive, 1 Mar 2026)

A surreal found-footage video: the grand opening of a fictional shop/amusement park built around
coloured geometric shapes, presented as degraded 1997 camcorder footage, captioned
`[ archived footage from the grand opening of the shape store ]`. Posted by `infinite_archive_`
(Instagram) / `a.i.solation` (TikTok), followed by several sequels expanding the universe.

### Why it works — the actual mechanism

1. **The aesthetic is diegetic cover for AI artifacts.** VHS/fisheye/low-res degradation makes glitches
   read as *analog decay* instead of *computational failure*. This is the single highest-leverage trick in
   the whole genre: pick a format whose defects are indistinguishable from your defects. Same move Lynch
   made shooting consumer video — the "inferior" medium becomes the expressive tool.
2. **It never claims realism.** Skeletons firing guns, things randomly exploding, carnival rides inside a
   shop — the impossibility is the point, so nothing has to pass a realism test.
3. **Subject matter is form, not product.** People are absorbed in *shapes*, with childlike purposeless
   joy. Nobody is performing for camera; it reads as communal life from another era.
4. **The human supplied the meaning.** Found-footage framing, VHS grade, absurdist concept, subcultural
   casting, music choice — none of that comes from a model. The AI produced imagery; the creator produced
   intent. Any of these videos that work are working because of that division of labour.
5. **Assembly, not one prompt.** Community analysis concluded it is *not* a single generation: a set of
   carefully selected/edited stills used as the basis for many short video segments — and the artist had
   posted many of those micro-clips individually before cutting them into one piece. Music carries the
   emotional through-line.

### Reconstructed workflow (what we would actually do)

```
1. CONCEIT         pick one impossible-but-innocent premise, phrased as one sentence
                   ("a store that sells nothing but coloured shapes")
2. DIEGETIC SKIN   choose the format whose artifacts hide AI artifacts:
                   VHS camcorder / found footage / Super-8 / 90s local-TV ad / security cam
                   -> this is a STYLE LOCK, applied to every frame, non-negotiable
3. STILLS          generate 20-40 key frames of the world (shapes, crowds, signage, rides)
                   with a locked look prompt + reference image; reject off-model frames
4. MICRO-CLIPS     6-12 clips of 2-5 s each, ONE subject and ONE action per clip
                   (this is where slop is avoided: never two competing actions)
5. CAST MOMENTS    a handful of direct-to-camera "interview" beats — these sell found footage
6. VOICE/DIEGETIC  camcorder audio character: room tone, mic handling, distant PA, no clean studio voice
7. MUSIC           one loop with an emotional arc; it carries the meaning the images cannot
8. ASSEMBLE        cut micro-clips on the music, put the caption card at the top, keep the
                   "archived footage" framing in the text overlay
9. GRADE            crush, chroma bleed, tracking wobble, timestamp — apply LAST, globally,
                   so all artifacts share one signature
```

Step 2 and step 9 are the load-bearing ones. Without a diegetic skin, AI artifacts are the content and
the piece is slop. With it, they are texture.

### The criticism, recorded honestly

The video drew serious pushback: because the people depicted were Black and shown as rowdy, indulgent,
and violent without consequence, critics read it as stereotyping, and the discourse was substantial
(Newsweek, Know Your Meme both cover it). Two lessons for us:

- A **default cast** carries meaning whether intended or not. Choose it deliberately per piece.
- "Impossible things happen with no consequences" is only harmless when the cast is not a real
  demographic being characterised. Original characters and clearly-parody framing keep that line clean
  (see `LIKENESS_AND_REFUSALS.md`).

## 3. Needs analysis — what WuBuMM must be able to do

| capability | why the format needs it | our status |
|---|---|---|
| locked-look stills (style + cast references) | every frame must share one signature | FLUX.2 Klein Q4 / Qwen-Image-Edit acquired; reference-latent path verified in docs |
| image→video, 2-5 s, first/last-frame | micro-clips, one action each | **H3 fl2va/ref2va** verified |
| identity lock across clips | cast must survive the cut | ArcFace scoring + IP-Adapter/InstantID; buffalo_l downloading |
| shot-level prompt discipline | multi-subject prompts are the #1 slop cause | needs a render spec that rejects >1 action per clip |
| diegetic grade (VHS/Super-8) | hides artifacts | **missing** — needs a filter/LUT pass in the pipeline |
| diegetic audio (room tone, handling noise) | sells found footage | **missing** — needs an audio-bed generator |
| music loop with arc | carries meaning | ACE-Step v1.5 turbo acquired |
| voice + lip sync | interview beats | Kokoro 1:1 verified; H3 native audio; HyperSwap/inswapper for identity pass |
| captions (the framing text) | *is* the genre convention | trivial, ffmpeg |
| assembly on the beat | rhythm is the craft | **missing** — needs a timeline/EDL step |

Gaps in priority order: **(1) diegetic grade, (2) EDL/assembly on beat, (3) diegetic audio bed,
(4) multi-action prompt rejection.** The models are not the bottleneck; the *finishing* is.

## 4. Format recipes worth having (all use the same skeleton)

- **Found footage / VHS archive** — Shape Store's formula; caption as recovered tape.
- **90s local TV ad** — products that cannot exist, deadpan announcer, tape dropouts.
- **Security camera** — fixed angle, timestamp, incidental absurdity in the background.
- **Public-access / community channel** — interview framing, low-budget graphics.
- **Super-8 home movie** — warm gate weave, no sound, music only.
- **Liminal real-estate tour** — Backrooms-adjacent; smooth dolly through impossible interiors.

Each one is a *style lock + audio bed + framing overlay*, not a prompt.

## 5. Sources

- After Image (Federico Donelli), "A Little AI Masterpiece" — the best analysis of why Shape Store works.
- Newsweek, "What is Shape Store? The AI Video Taking Over the Internet".
- Know Your Meme, "The Shape Store (AI Video)" + the AI Stories entry for genre context.
- r/aivideo thread (4.5k points) — the assembly-not-one-prompt analysis.
- Grok Imagine reviews (kompozy, onvid, gisuser, aitoolblaze) — the quality-property table and the
  documented failure modes.
