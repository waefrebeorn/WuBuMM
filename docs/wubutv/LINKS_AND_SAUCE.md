# WUBU TV — the link list, and the sauce

Aggregation of the four content lanes the boss named (2026-11-28): **slopcannon**,
**brainrot**, **fruit soap opera**, **AI-generated stories like "number on head"**.
For each lane: the links worth keeping, and the sauce — the actual mechanic that makes
it work, reduced to something our factory can execute.

Every link below was HTTP-checked on **2026-11-28 22:2x EST** (`urllib`, UA
`wubudesk-linkcheck`): **20/20 returned 200**. Anything not checked is marked ❓.
Sauce claims are tagged with where they came from — `[web]` (cited page, read),
`[live]` (endpoint hit this session), `[local]` (our own artefact), `[inference]`.

Companions: `docs/brainrot/BRAINROT_FORMAT_2026.md` (retention spec),
`docs/PRODUCTION_PLAYBOOK.md` (quality contract + Shape Store teardown),
`docs/slerm/SLERM_LIST.md` (weights + assembly recipes),
`~/code/wubutv-network/notes/SERIAL_FORM.md` (our own fruit-soap form).

---

## 0. Our own end of the list (the canon the lanes plug into)

| What | Where |
|---|---|
| Network canon (conceit, motifs, characters) | `~/code/wubutv-network/notes/CANON.md` |
| Channel grid, one spec per channel | `~/code/wubutv-network/CHANNEL_GRID.md` |
| Fruit-soap FORM (7 rules + refusals) | `~/code/wubutv-network/notes/SERIAL_FORM.md` |
| SLOPCANNON slerm study (what we take/refuse) | `~/code/wubutv-network/notes/SLOPCANNON_SLERM_STUDY.md` |
| Music-video staff playbook | `~/code/wubutv-network/notes/MUSIC_VIDEO_WORKFLOW.md` |
| Current slate (5 shows) + transplant annex | `~/code/wubutv-network/new-era/NEW_SLATE_PACKET_2026-11-25.md` |
| Fruit-soap ship state (3 accepted / 5 unfired units) | `~/code/wubutv-network/serials/SERIAL-001_SHIP_STATE.md` |
| Upstream repo | `github.com/waefrebeorn/wubutv-network` (cloned to `~/code/wubutv-network`) |

---

## 1. SLOPCANNON — the music-video lane

### Links

| URL | What it is | Status |
|---|---|---|
| `https://slop.cc/` | the product: song + cast refs + idea → timed, editable music video | 200 |
| `https://slop.cc/faq` | plain-language "what is the Cannon" | 200 |
| `https://slop.cc/for-agents` | **the agent surface**: MCP, skills, supported hosts (Hermes is listed, beta) | 200 |
| `https://slop.cc/.well-known/skills/slopcannon-music-video/SKILL.md` | **their full operating skill**, public, 31 KB — the production loop written out | 200 |
| `https://api.slop.cc/v1/capabilities` | live machine contract: endpoints, limits, prices, MCP tool names | 200 `[live]` |
| `https://sloptoberfest.slop.cc/` | their film contest (the market signal, not a route for us) | 200 |
| `https://starbelo.com/use-case/ai-music-video-slopcannon-alexandr-wang/` | third-party case: 35 scene prompts + one still + a song = finished video | 200 |
| `https://x.com/airbudddwyer/status/2125693905689825491` | **"How to Make a SlopCannon Music Video"** — 3 components, 4 instruction layers, 22 scenes / 0 rerolls | login-walled; body retrieved via `api.fxtwitter.com` → `docs/wubutv/cases/slopcannon_2125693905689825491.md` |
| `https://x.com/airbudddwyer/status/2125706963908542960` | **"SlopCannon Video Pitfalls"** — the 75-video "never again" file | login-walled; archived as `docs/wubutv/cases/slopcannon_2125706963908542960.md` |
| `https://x.com/airbudddwyer/status/2126696198840992074` | **ensemble-cast case study** (29 scenes, 26 stills, grey-studio dissolve fix) | login-walled; `docs/wubutv/SLOPCANNON_ENSEMBLE_CASE_2026-11-28.md` |

**Reading X articles without an account:** the page itself redirects to login, but
`https://api.fxtwitter.com/<user>/status/<id>` returns the full long-form body in
`article.content.blocks` (plus `article.title`). That is how every article above was archived
verbatim; the block list is printed in order and keeps the original heading/bullet types.

### The sauce (what the live contract actually says) `[live]`

Pulled from `api.slop.cc/v1/capabilities` this session (8,542 bytes, HTTP 200,
`hostedRuntime.status=available`, `submissionReady=true`):

- **Model = "MiniMax Hailuo 3 via a configured provider adapter"** — i.e. **H3**, the same
  model we own and have ported to C11. Their 2K output is our local model, rented.
- Scene unit: **5,000–15,000 ms**, **2K**, aspect from `21:9 / 16:9 / 4:3 / 1:1 / 3:4 / 9:16`,
  up to **9 image references per scene**, `maximumScenesPerQuote: 1`.
- Scene audio they accept/slice: **24,000 Hz mono**, 5–15 s, complete-source-asset,
  server-side slicing (`sceneAudioSampleRate: 24000`, `channels: 1`).
- Money: **8 Cannon Credits per output second**, **minimum 40 per generation**, assembly
  **0 credits per output minute**. Quote must be echoed exactly; planning debits nothing.
- Production envelope: **max 120 scenes / 1,800,000 ms (30 min)**, concurrency default 4
  (max 16 in-flight is 48 on the account), **first scene must be reviewed before the rest**,
  **a total credit ceiling is mandatory**.
- Discipline worth copying verbatim: `Idempotency-Key` required and *accepted submissions
  are recovered, never blindly repeated*; rights attestation header binds the exact asset
  SHA-256; media never travels in MCP arguments, only as uploaded managed asset IDs;
  download URLs expire in **900 s**; workspace cap **1,000 scenes / 1.5 MB**.
- Their MCP exposes **30 tools** (`slopcannon_capabilities`, `..._create_quote`,
  `..._submit_generation`, `..._select_take`, `..._plan_cuts`, `..._direct_scenes`,
  `..._slice_scene_audio`, `..._start_assembly`, …) at `https://api.slop.cc/api/mcp`.
- CLI shape: `slopcannon video run --production production.json --ledger production-ledger.json`.

### The sauce (the directing loop) `[web]`

Five stages, from their own skill + our slerm study: **load → direct → fire → keep the hits
→ finish**. The parts that are actually the product:

1. **One scene = one take**, bound to a timestamp range on the song. A 3:00 track ≈ 15–20 scenes.
2. **Identity locks restated per prompt**; 2–3 refs per scene, not a mood board.
3. **Reroll only the miss**, earlier takes stay. QC per take before it can land.
4. **Lyric direction is emotional, never literal** ("drowning in memory" → photographs
   floating, not a drowning man).
5. **Cut to the song's sections, not every beat** — too many cuts exhaust the eye.
6. **Mouth sync and soundtrack sync are two separate gates.** Ours is stricter than theirs:
   sample-accurate in `big-mac`, one timeline object for beats/captions/SFX.

**What we refuse** (already recorded in `SLOPCANNON_SLERM_STUDY.md`): the product UI shape,
their community aesthetics, contests, and volume-without-QC.

---

## 2. Brainrot — the volume lane

### Links

| URL | What it is | Status |
|---|---|---|
| `https://en.wikipedia.org/wiki/Italian_brainrot` | the sourced origin + genre definition | 200 |
| `https://www.revid.ai/blog/italian-brainrot-names` | 20-character list with real origins | 200 |
| `https://brainrothub.com/blog/all-brainrot-names-complete-list-2026` | 126-name A–Z roster | 200 |

### The sauce `[web]` + `[local]`

- **Recipe for a character:** animal/object hybrid + one absurd accessory + an
  Italianised name using `-ini` / `-ello` suffixes + garbled Italian TTS. Origin credited to
  TikTok `@eZburger401`, January 2025 (Tralalero Tralala: three-legged shark in Nike
  sneakers; the phrase itself predates it, from 2023 Dwayne-Johnson rhyme memes).
- **Why it spreads:** "sloppy aesthetics + synthesized Italian voiceover + grotesque
  visuals + nonsense narrative" (Wikipedia's own summary). The sloppiness is the format,
  not a defect — which is the *opposite* of our quality contract, so brainrot is a
  **lane we execute cleanly or not at all** (see `BRAINROT_FORMAT_2026.md`).
- **The retention spec is already ours and measured** `[local]`: three layers
  (continuous left-right muted gameplay bed / one fast narrator / 1–2-word captions in the
  upper-middle third), 1080×1920 @ 30 fps, cut the first half-second, 22–45 s,
  beat skeleton 0–3 hook / 3–15 escalate / 15–25 twist / 25–38 payoff+CTA, retention cliff
  ≈ 38 s, meme reaction every 3–5 s, bed at 15–25 %.
- **Timeline artefact** `[local]`: `tools/brainrot_timeline.py` emits the single
  `{video, beats, voice, words, sfx, bed, bg, inserts}` object that both the mixer and the
  compositor read. The `words` array is load-bearing — captions, voice and SFX hang off it.

**Gap that matters:** the spec exists, the emitter exists, the 24-character PNG+WAV canon
exists (`docs/BRAINROT_ASSET_INDEX.md`) — no published 1080×1920 end-to-end test video yet.

---

## 3. Fruit soap opera — the serial lane

### Links

| URL | What it is | Status |
|---|---|---|
| `https://knowyourmeme.com/memes/cheating-ai-fruit` | the origin entry | 200 |
| `https://en.wikipedia.org/wiki/Fruit_Love_Island` | the biggest series, sourced | 200 |
| `https://slice.video/research/ai-fruit-drama-trend` | **the data study**: 568 fruit dramas analysed | 200 |
| `https://creatvid.com/blog/ai-fruit-drama` | the how-to: cast sheet, 30 s three-beat episode | 200 |
| `https://www.beehiiv.casestudied.com/p/fruit` | Fruit Love Island case study (200M+ views) | 200 |
| `https://www.nationthailand.com/life/art-culture/40068802` | the Thai "cheating fruits" localisation | 200 |
| `https://dailydot.com/ai-slop-videos-of-cheating-fruit-are-taking-over-tiktok` | the press framing ("AI slop") | 200 |

### The sauce (measured, not vibes) `[web]`

- Timeline: **28 Feb 2026** `@trombonechef` posts part 1 (strawberry wife cheats with her
  eggplant boss); part 2 passes **24M views**; the series runs 12 parts. **13 Mar 2026**
  `Fruit Love Island` (`@ai.cinema021`) launches: **3M+ followers in ~9 days**, 300M+ views,
  then TikTok removes episodes on 28 Mar — the format outlives the account.
- **Slice's study of 568 fruit dramas** (548 people, 92 countries): fruit drama = **14 % of
  all videos made on the platform, 19 % of last week's and rising**; **47 % are about
  betrayal** (cheating 35 %, love triangle 16 %, best-friend betrayal 15 %);
  **strawberry appears in 64 %**, **banana in 61 %**, **together in 49 %**; **28 % are
  numbered episodes**, **19 % end on a cliffhanger**; biggest in **Spanish (42 %)** and
  **French (31 %)** markets against **7 % English** — the lane is a *telenovela* lane.
- **Episode engine** `[web]`: cast of 3–4 fruits, each fixed by **colour + shape + one
  accessory** (that's all a model needs to repeat, all a viewer needs to recognise);
  **30 s = cold open 0–3 s (drop mid-argument, no setup) → build 3–20 s (one reveal) →
  cliffhanger 20–30 s (new problem, cut on a reaction)**; 60 s only for premiere/finale with
  two reveals; **one voice per character forever**; post as numbered parts.
- **Why it beats the copycats:** not the model — **a cast you can follow + one clear twist
  per episode**. The copycats that fizzled had neither.

### Our end of it `[local]`

`notes/SERIAL_FORM.md` already turns the lane into OUR form: 8–9 units, one fixed cast,
**one withheld fact per unit paid by the next**, a status object (paperwork) instead of a
secret, deadpan inversion as the comedy, one bed + one sting per serial, native audio
inviolable. Refusals: no synthetic misogyny, no cheating-as-twist, no licensed characters,
no talking heads. **SERIAL-001 "THE PRODUCE CLAIM" is HELD** with 3 accepted / 5 unfired
units; the form is banked to SERIAL-2; the current slate carries the lane as
**SHE TOOK MY FACE** (fruit-soap body-ledger serial, 6×10 s, 16:9).

---

## 4. "Number on head" — the story-series lane (Forehead Numbers)

### Links

| URL | What it is | Status |
|---|---|---|
| `https://www.aicut.pro/ai-video-story/forehead-numbers` | the format page: one-rule world, 30 series presets | 200 |
| `https://www.aicut.pro/blog/how-to-make-number-on-forehead-ai-videos-twist-guide` | **the craft guide**: what the number counts, why it must lie, hook formula | 200 |
| `https://knowyourmeme.com/memes/ai-stories-ai-storytelling` | the ancestor: 2023 AI storytime accounts, 5 named pages | 200 |

### The sauce `[web]`

- **One-rule world.** Every person wears a readable number; you pick *what it counts*
  (years left, a compatibility score, a rank, lies told, a body count) and *who the episode
  follows*. Society sorts by it: strangers stare, doors open or close, friends do the maths.
- **The number must be lying.** The reveal is the whole format — the audience thinks it
  understands the number, then discovers it reframed the story. Three buckets: **emotional**
  (regret, hidden truth), **social** (status/compatibility), **mystery** (meaningless until
  the last beat). Consistency is the gate: change it randomly and the world stops being
  believable; keep it predictable and nobody cares.
- **Hook formula:** *visual shock + implied consequence + open question*, inside 3 s.
  "His forehead number dropped to zero, and everyone in the room went silent."
- **Series template (5 beats):** introduce the number → character reacts → others
  **interpret it wrong** → reveal the truth → end on a new question. 15–40 s per episode.
- **The world is sold by reaction shots**, not by the number: a shopkeeper steps back, a
  friend won't make eye contact, a crowd whispers when it changes. Casting decides the
  ending (nervous student = countdown; confident influencer = status; parent = regret;
  stranger = mystery).
- **Adjacent pipeline, cheap** `[web]`: the "What If" version is made as *Claude plans 3
  episodes and writes each script → one ElevenLabs voice → one look held across episodes →
  cliffhanger every episode*, measured at **$0.41 for 2+ minutes of finished video**.
  That is the same shape as a serial and it is a floor, not a ceiling, for what we can do.

### Our end of it `[local]`

**This lane is already banked as our slate's #1 device.** `NEW_SLATE_PACKET_2026-11-25.md`,
DEVICE INDEX item 1 — **WORN NUMBER** ("a value/status written on a body, readable in any
frame"), canonical entry `Part A FACE #4` (forehead price), with variants across
FACE / BIG JAR / PETALS / LANDLORD. What we do **not** have is a show that owns the lane
outright: no bible, no cast, no printed rule. That is the gap (see `GAP_REGISTER.md` §D).

---

## 5. The sauce that is identical in all four lanes

Strip the genre and the same six rules are underneath every one of them:

1. **One rule, printed in frame 1** — a number on a forehead, a jar's fill line, a villa
   vote, a title card. The viewer referees; no narration explains it.
2. **Hook inside 3 s** — contradiction or visual shock + consequence + open question.
3. **Exactly one reveal per unit.** Two reveals = a finale, not an episode.
4. **Numbered parts + a cliff paid by the next unit.** A withheld fact, not a withheld mood.
5. **A fixed cast with a readable silhouette** (colour + shape + one accessory), one voice
   each, never grown mid-arc.
6. **Cut on a reaction, end on a picture.** The last frame is a face or an object changing
   state — never a line of explanation.

All four lanes are vertical-first (9:16) except our own slate, which is 16:9 6×10 s.
**For our own music videos the standing format rule is ONE 16:9 master only — no 9:16 reel, no chat copy**
(user, 2026-11-05, recorded in `~/code/WUBUMV/skills/slopcannon/SKILL.md`); the older
"both cuts generated, never cropped" line in `SLOPCANNON_SLERM_STUDY.md` is **stale** and superseded.
The 9:16 study material in the fruit-soap and forehead-numbers lanes is still valid for those lanes.

---

## 6. How this list stays honest

- Re-check the links before quoting them: `python -c "…urllib…"` loop, or
  `curl -sI -o /dev/null -w '%{http_code} %{url_effective}\n' <url>` for one-offs.
- The capabilities numbers above are a **snapshot**, not a spec: their contract is versioned
  (`schemaVersion 1.0`, service `0.1.0`) and may move. Re-pull before spending.
- Numbers with no citation in this file belong to the cited page in the row above them;
  numbers with `[live]` were read from the endpoint this session.
