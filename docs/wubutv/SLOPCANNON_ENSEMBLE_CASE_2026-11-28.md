# Case study: scaling a SlopCannon video to an ensemble cast

Read 2026-11-28 from an X long-form article by **@AirBuddDwyer**, "How to Scale a SlopCannon
Video to an Ensemble Cast (Case Study: Gilbert Gottfried – SexyBack)", published
2026-11-28T15:14:20Z. Verbatim body archived at
`docs/wubutv/cases/slopcannon_ensemble_sexyback_article.md` (retrieved through the fxtwitter API,
which serves X articles in `article.content.blocks` — the article URL itself is login-walled).

This is the **second** case study in their series: the first ("In our *Ironic* breakdown") was the
single-set version — one character, one car, 13 stills, zero rerolls. This one is the scale-up, and
it is the most useful document we have for the music-video lane because it is a *failure report*
with a priced fix, not a showcase.

Provenance: every number below is `[web]` — their measurement, on their service. Nothing here is a
measurement of ours.

## The numbers, as published

| quantity | value |
|---|---|
| runtime | **4:02** (242.8 s) |
| format | **2K widescreen, 2560×1440 @ 24 fps** |
| scenes | **29** (⇒ 8.37 s average) |
| reference stills | **26** = 5 named cast ×2 (full body + face closeup) + 1 cameo + 4 crowd sheets + 3 hero props + 10 empty location plates |
| first pass | **26 of 29 clean on Take 1** — 1,953 credits |
| rerolls | **3** (S16, S20, S25) — 195 credits |
| settled spend | **2,148 credits** (≈ 8.8 per output second; their list is 8/output second) |

Cross-check against the machine contract we pulled (`LINKS_AND_SAUCE.md` §1): 29 scenes × 8.37 s
fits the 5,000–15,000 ms scene window, and 2,148 credits ≈ 8.8 credits/output second matches the
published 8/second + minimums. Their workflow is consistent with their contract, which is why the
numbers are believable.

## The seven mechanics worth stealing

1. **Lead-only vocal stem for generation, full mix for the master.** `SexyBack` is full of Timbaland
   ad-libs and call-and-response; feeding the full mix made every non-singer "flap their mouth
   whenever an ad-lib hits". They generate against `Vocals_lead_only.wav` and swap the full mix back
   at assembly.
   → **Ours:** we already generate silent and score under the Suno master, but whenever we drive
   lips from audio we must slice the **lead stem**, not the mix. This is a one-line rule on
   `tools/scene_audio.py` when it exists (`GAP_REGISTER.md` A2).
2. **Two stills per recurring character: full-body + a hi-res FACE closeup.** Five cast members ×2,
   plus a cameo. The face closeup is what holds identity at 2K.
3. **Crowd sheets as their own stills.** PLAYERS / GUESTS / GUARDS / DANCERS attached as *photoreal
   extras* "so crowds matched the exact 2006 spy-film wardrobe without stealing character slots".
   → That last clause is the real insight: the per-scene reference budget is finite (their contract
   says **9 image refs per scene**), so crowd dressing competes with cast identity. Separate sheets
   buy wardrobe consistency for free.
4. **Hero props and empty location plates.** 3 props (car, bowler hat, gold chip) + **10 empty
   location plates** for 10 sets. Empty plates are how a 29-scene film holds continuity without a
   text description carrying the set.
5. **The Creative Bible is three sentences and names nobody.** It carries film stock, grain,
   anamorphic 16:9, and three colour worlds (warm gold-amber casino / cold cyan-teal corridors with
   white light slats / saturated magenta nightclub) — **zero character names**. Their stated reason:
   "because the bible never mentions Gilbert, Hank, Emiry, or Bone, none of them leak into scenes
   they aren't cast in."
   → This is the cheapest anti-cast-leak device in the document. It belongs in our prompt template
   as an explicit rule: *the shared bible describes light, stock and palette only.*
6. **Per-scene CAST LIMIT + mouth rules + "NOT beautified" face locks.** Every scene carries who may
   appear, an exact mouth state ("Lips pressed together" for non-singers), and — on distinctive real
   people — an explicit do-not-beautify instruction.
7. **Depth staging instead of a line-up** (the fix, see below).

## The failure worth remembering: the grey-studio dissolve

Out of 29 scenes, **all three failures (S16, S20, S25) failed the same way**:

> Every solo scene and two-shot worked. Every scene with **three named characters whose refs sat on
> plain grey studio backdrops** started inside the real casino or surveillance room — and then
> **dissolved halfway through the take** into a plain grey studio mugshot line-up, everyone staring
> into camera like their reference photos.

**Their diagnosis:** attach six plain-grey portrait refs (3 full-body + 3 face closeups) to one wide
shot and *the grey background outvotes the single location plate*. Once the camera settles, the model
drifts back toward the neutral studio that dominates its reference inputs.

**Their fix, three parts, all three landed on Take 2 (195 credits):**

1. **Stage in depth** — one character foreground (waist-up / MCU), others pushed 15–60 ft into the
   set. Their rewritten S16: *"Gilbert and Emiry sit side by side on stools at the mahogany bar,
   filling the foreground from the waist up; he sings. Far behind them, small, on the upstairs
   gallery balustrade about 60 feet away, Hank watches through cigar smoke, lips closed."*
2. **An explicit negative lock** — `NO GREY STUDIO: the location fills every frame; no fade, no
   dissolve, no line-up facing camera.`
3. **Inspect the END of every take, not frame 1** — "S16, S20 and S25 all looked fine at 0:01 and
   only dissolved at 0:04–0:06."

Part 3 is the general lesson and it is the same class of bug as our own O-7 QC note: *a still frame
is not a verdict.* Our QC must sample the last second of every take, not the first.

## The checklist we adopt

**Adopt into `MUSIC_VIDEO_WORKFLOW.md` (this is the checklist):**

- [ ] Creative bible ≤ 4 sentences: stock, grain, aspect, colour worlds. **No character names.**
- [ ] Reference pack per recurring character: 1 full-body + 1 hi-res face closeup.
- [ ] One crowd sheet per crowd type; crowd never consumes a cast reference slot.
- [ ] Hero props as their own stills (the object the plot turns on).
- [ ] One empty plate per location, shot with the light the scene will use.
- [ ] Per scene: CAST LIMIT (who may appear), mouth state per character, motion of the hero prop.
- [ ] Multi-character scenes staged in depth (foreground / mid / deep background), never a line-up.
- [ ] Negative lock on every 3+ character scene: `NO GREY STUDIO…` plus the set's own name.
- [ ] QC reads the **final second** of each take as well as frame 1.
- [ ] Generation audio = lead vocal stem only; master = full mix (when lips are driven by audio).

## Cast policy — your lane's rule, quoted (corrected 2026-11-28)

**What I got wrong, on the record:** I first wrote here that we "refuse the specific cast" because
the video "runs on a dead comedian's likeness and a copyrighted cartoon character." That was me
inventing a refusal. You never said it, and your own doctrine says the opposite. That sentence is
deleted; what follows is quoted from your files, not paraphrased by me.

**The lane — `docs/LIKENESS_AND_REFUSALS.md` §3:**

> "parody with famous figures and cartoon characters is *protected*, not contraband. SlopCannon's
> brief is famous figures and cartoon characters — deliberately. That is a real, occupied lane in US
> law, not a grey area to apologise for: transformative parody is fair use… Referencing a famous face
> or a cartoon character is not itself the violation."

> "The operative variable is **whether the audience understands it is a joke about the figure, versus
> being sold something by the figure.** Label and framing carry the legal weight; the pixels don't."

**The only hard no's, same document:** presenting the figure as real or as endorsing a product;
merch/ads/packaging using the mark as a brand identifier; **deceptively realistic depiction intended
to be believed**; and sexual or degrading content of a real person — "never, illegal regardless of any
parody label."

**Scope, so I don't conflate them again:** `rules/STANDING_RULES.md` #3 ("No licensed footage or
characters… any franchise face") and `CEO_MEMO_NEW_ERA.md` §5 ("Not a mascot licence, a meme
likeness, or a meme template. Ever.") govern **canon / network cuts** — the WuBuTV slate's own frames.
They are not a ban on the parody lane, and they were never grounds to refuse this case study's cast.

**So:** that video is a labelled parody inside a lane you already occupy deliberately. What transfers
is the craft, and if a famous figure is cast, the pipeline discipline is already written in §3b: a
character sheet + trigger word as the identity source of truth, **ArcFace cosine measured** rather
than eyeballed, parody kept legible in the cut itself (label + framing), and two LoRAs per cast — one
for the figure, one for the show's look.

## Why this matters for our cost model (honest limit)

Their 2,148 credits buy 4 minutes because their service keeps the model resident and bills per
output second. **Ours is wall time, and residency is our open problem** (`docs/STATUS.md`: every run
is a fresh process that loads 38 GB). A 29-scene video locally is 29 H3 jobs; until model residency
is solved, our cost per scene is dominated by load, not by denoise. That is exactly why
`GAP_REGISTER.md` §E1–E3 sit above more content work — this case study is the clearest statement of
what a *served* engine is worth.
