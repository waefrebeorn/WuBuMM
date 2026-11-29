# SlopCannon, locally true — the creators, how they make it, and what we build

Study pass 2026-11-29. Sources, all read this session:
- **@slopcannontv** — "song in, music video out: slop.cc | 24/7: tv.slop.cc | merch: shop.slop.cc | built by
  @boneGPT" (1,131 followers, 3,297 posts).
- **SLOPCannonTV on YouTube** — channel `UC3khsdIQXknK-FDWdOI_mAg`; SLOPTV compilations Vol. 1–6 (Vol. 3 and 4
  each credit ~20–27 creators; Vol. 6 = "Anime Cannon, a Shrimp Isekai and 24 More AI Films").
- **`github.com/AirBuddDwyer/slopcannon-quickstart`** (cloned to `~/code/slopcannon-quickstart`) — the community's
  production bible: `docs/playbook.md`, `docs/never-again.md`, `docs/slopcannon-mistakes.md`,
  `docs/cinematography-brief.md`, `examples/`, and the agent skill's `references/timed-plan.md`.
- **`bricaud.github.io/blog/slopcore`** — the genre's six-step workflow with per-artist stacks and exact numbers.
- **`javiexmachina.com/making-of/machine-accent`** — a full making-of from inside the Cannon.
- **`slophits.com/songs`** — a ranked catalogue of slopcore songs with creators.
- Our own `wubutv-network/musicvideo/slopcannon-learning/` (the 2026-11-01 scraped product wiki) and
  `research/link-registry-20261127/EVERY_LINK_REGISTRY.md` (315 links, 77 handles).

## 1. The roster (this is an open set, not a list)

Harvested mechanically from **80 SlopCannonTV uploads** (credits parsed out of the descriptions —
`tools/slopcannon_harvest.py`): **61 credited handles** (14 uploads carry no parseable credit line, mostly the
24/7 loop and shorts without a "film by"). By credit count: **Roll1er (16)**, **Devon8zzh (11)**,
**AirBuddDwyer (10)**, shpeegleboop (8), jbro_1776 (7), flutterwhat (6), kiss4bliss / saintsofthesage (5 each),
AkaWhacked / Cryptonic_1200 / dogsnfishing / LapreAndrew (4 each), then burnzzz0 / cube__lol / DBug0o /
thenealpollack (3 each), plus ~45 more. The compilations carry the widest credit lists: **Vol. 4 = 27 creators,
Vol. 5 = 24, Vol. 3 = 17, Vol. 6 = 14, Vol. 2 = 13.**

Outside the Cannon's own credit lines (the genre around it): **anabology** (Claudia — the open character),
**Extraltodeus**, **javiexmachina**, **StructOps**, **Telosapien (@telsopian)**, **Obie Fernandez**, **ROKturnal**,
**DannyLabsX**, **sappyalien**, and **Marc Andreessen** (public posts about making them with his bots).

The honest count: SlopTV Vol. 3 and Vol. 4 alone credit **~45 distinct handles**, Vol. 1–6 plus the shorts feed is
several hundred films. "All the creators" is a moving set — the roster is a *live harvest*, not a document.

## 2. How they are made — the six-step genre workflow

From the slopcore breakdown, and it is the same shape at every scale:

1. **Song** — Suno v6, custom mode, often a cloned voice. (Anabology: 3 rounds, 16 agent takes, final take by the
   human.) Every video starts from a song the director has *called finished*.
2. **Concept / lyrics** — a coding agent (Claude Opus 5.5 in Claude Code, 1M context) writes lyrics, storyboard,
   prompts and the code that glues it all. Bliss cost **2.25 B tokens ≈ $714 at API list**.
3. **Stills ("plates")** — Midjourney v8.2 `--raw --hd`: Bliss **138 prompts → 315 images**; Machine Accent
   **214 prompts → 243 photos**. One still per shot; the still is the shot's first frame.
4. **Moving shots + lip sync** — Seedance 2.5 via Higgsfield (Bliss: **54 submissions → 50 clips → 43 in the cut,
   $182**) or the Cannon itself (Machine Accent: **108 clips = 56 Slopcannon + 34 Hailuo + 15 Kling + 3 OmniHuman**).
   For singing shots the model gets **the still plus the exact slice of the vocal**.
5. **Assembly** — deterministic trims to the plan's ranges, clip audio dropped, the master track muxed; agent-written
   scripts for the sidesteps (Bliss: headless Chromium + ffmpeg, **4,351 frames at 1080p in 4.7 min**).
6. **Finishing** — captions/lyrics/graphics added **in post**, never generated in-clip; mattes (BiRefNet, SAM 2) and
   word-level alignment (htdemucs stems + wav2vec2 forced alignment) where the picture needs them.

**The single most important sentence in the whole genre** (javiexmachina, inside the Cannon): *"You give it a photo
and the exact slice of the song, and the character sings it."* Sync is not a post effect there — the audio slice is a
**generation input**. That is exactly what our H3 Ref2VA path gives us locally (see
`AUDIO_DRIVEN_TIMING.md`).

## 3. The product's own method (what "the Cannon" actually does)

From the scraped 2026-11-01 wiki (`slopcannon-learning/05-project-machine.md`):

- **Inputs:** one song + people/visual references + an idea; rights confirmed once per project.
- **Plan:** the Producer turns it into a **scene timeline** — "the song laid out as a film: numbered scenes, each tied
  to a passage of the track, with its own direction, references, words and takes." Each scene keeps **its own audio
  excerpt, which is what the Cannon uses when it renders that scene**.
- **Plan rule:** *"A good scene asks for one clear action in one place, with the camera doing one thing. If a scene's
  direction needs the word 'then' more than once, it is probably two scenes."*
- **Generate:** one coordinated volley; finished clips attach to the timeline as they land; jobs survive a closed
  browser and recover.
- **Review:** keep the hits — every scene keeps its take history; reroll only what missed; earlier takes stay.
- **Assemble:** active takes trimmed into timeline order with the original song, optional captions, MP4 out.
- **Cost:** 8 credits per finished second at 2K ≈ **$0.222/second ≈ $13.33/minute**. *"Most of a film's cost is
  decided by the plan, not the rerolls."*
- **Captions:** added at preview/assembly, **never drawn into generated footage** — twelve looks, word-timed, karaoke
  sweep to one big word.

## 4. The laws (what the community learned the hard way)

`docs/playbook.md` — the **ten commandments**: use the agent workflow; banger songs; no cursed covers; *unmistakably
that character from voice + visuals alone*; the singing character actually appears; one idea; don't stall — buy
credits; respect character ownership (flag every unlicensed character; parody is usually fine but **flag it anyway**);
keep it non-explicit.

**The tier list (what gets made):** S-tier = **remake a music video the viewer already knows** (Juicy, Tonight
Tonight, Black Hole Sun, Gimme Some More, Barbie Girl); original concepts land in D. A stranger must get the joke in
**3 seconds** (SpongeBob videos drew 3–4 K vs same-week Hank videos 16–57 K). There is a **niche tax** on song, band,
character *and* cast: 4,000+ credit plans need a mainstream song and a recognisable cast.

**The rules that bite** (condensed from `never-again.md`, ~70 lines, each with the video that paid for it):

- **Space:** never "distant"/"silhouettes" — give feet; never "gym" without "small, cramped, packed, no empty floor";
  inspect every location plate for geometry (backwards backboards cost 27 scenes); cages/doors need an explicit SPACE
  line; a stranded car needs "stays stuck and never moves"; never write a tunnel; never put people in a plate.
- **Cast:** never name or describe a character outside their own scenes (**including the bible**); multi-person rooms
  need a **BLOCKING MAP**; raising one arm means stating where both hands are; crowds need "exactly two arms, each
  character exactly once"; transformation across refs with different spots/rooms fails.
- **Refs:** every concept still/prop/set gets a ref (text-only locations come out generic); **dedicated hi-res face
  close-up for every recurring character**; real people need 2–3 face refs (front, 3/4, profile); never a ref on a
  studio backdrop; a close-up needs a **BACKGROUND LOCK** naming the plate; a new look is a new ref, not a prompt.
- **Vocals:** **lead-only stem**, never the full mix; mouths closed until the first lyric, timed from data not memory;
  **the mouth follows whatever audio plays** — so the singer must be on screen for every lyric and every other
  character gets an explicit closed-mouth sentence (the validator *requires* it); stand-in words inside `<d>` tags when
  a word is refused (the tag steers the mouth, the audio is untouched); lighting words on a character scene glitch
  the skin; duration comes from the server's slicing, not the local file.
- **Dance:** name the signature move once with one mechanical definition, repeat it, attach a **pose ref**, put exact
  local timestamps on the lyric, give directions ("at the camera, never up"); a held pose is not a move; spins need
  "one full turn every ~2 s".
- **Crowds/bands:** nobody idle while someone sings; crowds react individually, never in unison; decide who plays what
  **before** refs (each member's ref carries the instrument); the whole band is on stage whenever the stage is shown.
- **Money:** never fire before storyboard sign-off **and** a test of the **riskiest** beat; never re-quote on an error —
  replay the same idempotency key; try the free fixes (trim stray frames, slide a clip, reverse a take, crop an edge)
  before paying for a reroll.

## 5. The contract our local engine must satisfy (the timed plan)

`references/timed-plan.md` is a machine-checkable plan, and it is worth adopting almost verbatim because every rule
in it exists to make sync deterministic:

```json
{"schemaVersion":1,"durationMs":20000,"scenes":[
  {"startMs":0,"endMs":10000,"cast":["LEAD","FRIEND"],
   "beat":"[Shot 1] LEAD (toward camera; static) … At 00:00.000, LEAD (S1) sings, <d>[English]We carry the morning home.</d> FRIEND listens and FRIEND's mouth remains closed for the full line. …"}]}
```

Hard constraints: contiguous integer-ms scenes, each **5,000–15,000 ms**; final `endMs == durationMs` (±250 ms decoder
slop); ≤512 scenes, ≤9 cast/scene, ≤2,800 chars/beat; cast names must match the loaded cast; **each singer gets one
immutable speaker ID forever**; every visible sing/rap/whisper/lip-sync verb requires a `<d>[Language]…</d>` span;
off-screen voices get **no span** and close the visible mouths; every scene states who stays silent.

**Two independent sync checks, never conflated:** *mouth sync* (did the named singer follow the local timestamped line
in the take?) is a **generation** check; *soundtrack sync* (does the assembler trim video to every exact range, drop
clip audio, and mux the unshifted master from PTS 0?) is an **export** check. Provider padding beyond
`endMs − startMs` must be trimmed, never accumulated, and arbitrary millisecond boundaries quantize **once** onto the
global output frame grid, within half a frame.

## 6. What we build to make "SlopCannon local" true

| Cannon ingredient | Ours, today | Gap / action |
|---|---|---|
| Song intake + word grid | `c11_mir` beat tracker + word snapper (median 0.052 s), faster-whisper config in `WUBUMV/tools/lyrics` | ✅ owned; add the timed-plan JSON as the interchange format |
| Per-scene audio slice | none | **build `tools/scene_audio.py`** — 24 kHz mono, cut at word gaps, slice ↔ song range map |
| Audio-driven singing shot | H3 fl2va (text/frames only) | **wire Ref2VA**: audio VAE → 32-ch latent + reference-audio tokens (weights public; int8 hybrid needed for 8 GB) |
| Stills bank | local image gen + our ref pack discipline | formalise **bank rows + variants** (per-scene subset, never edit the original) |
| Identity lock | ArcFace scoring (`buffalo_l`), 2–3 refs for real people | add **LoRA per figure** + a face-centroid gate; drift → refire once |
| Timed plan validator | — | **port the constraints** (contiguity, 5–15 s, speaker IDs, `<d>` spans, silent-mouth phrasing) |
| Volley + take ledger | WUBUMV `TAKE_HISTORY` / `VOLLEY_PROGRESS` | ✅ owned; add idempotent re-fire and "never a third reroll" |
| Assembly | ffmpeg + `big-mac` | trim to exact ranges, drop clip audio, mux master at PTS 0, quantize once |
| QC | `sync_gate.py` (calibrated this session), G7 wrong-lyric, mouth-state gate | wire `sync_gate.py` into the take gate; add the black-void lint and ref lint |
| Captions/graphics | post-only by law | ✅ matches the product exactly |
| Cost model | wall time + model residency | residency is the open problem (`STATUS.md`) |

## 7. The meme and likeness bank (what he actually asked for)

"The based memes and likenesses" is a **bank**, not a prompt library. Design:

1. **One row per figure** — `{name, canon_refs[], outfit_refs[], face_closeup, trigger_word, lora, arcface_centroid,
   refuses: [words/framings], label_required: true}`.
   - Real people: **2–3 face refs (front, ¾, profile) + a full-body ref + a hi-res close-up**, never a studio backdrop.
   - Cartoon/brainrot characters: one clean sheet + a consistent silhouette rule (colour + shape + one accessory).
2. **Identity gate:** ArcFace cosine vs the row's centroid on every take; drift = refire once, then the piece does not
   ship. (We already own `buffalo_l`; the client note in `LIKENESS_AND_REFUSALS.md` §3b is the policy.)
3. **Refusal map, pre-recorded:** provider refusals seen in the wild — Hailuo refuses **Xi Jinping's face**; Codex
   refuses **Pooh-in-a-suit**; drug words and "kill" get rejected inside `<d>` tags (use sound-alikes); "toddler" reads
   as age, use "miniature"; lighting words on character scenes glitch skin. Store the refusal per row so the prompt
   builder never re-learns it.
4. **Legality lives in label + framing** (`~/WuBuMM/docs/LIKENESS_AND_REFUSALS.md` §3): parody with famous figures and
   cartoon characters is the protected lane — *"label and framing carry the legal weight; the pixels don't."* Hard
   no's stay hard: presented as real, presented as endorsement, engineered to be believed, or sexual/degrading content
   of a real person. Every row carries `label_required: true` and the cut carries the parody label.
5. **First rows to build** (the ones the genre actually runs on): a propane-and-suburbia everyman, a one-eyed
   short-statured villain, a shrimp emperor, pigs, the Italian-brainrot 126 (we hold **24 PNG+WAV** at
   `D:/engines/ComfyUI/models/brainrot_refs/italian_brainrot`), plus our own WuBuTV cast. Original re-creations in our
   style — never a copy of someone else's still.

## 8. The blunt summary

They are not better because of a model. They are better because the **audio slice is a generation input**, the **plan
is a validated data structure**, and **every mistake becomes a line in a never-again file** that is read before the
next plan. We already own the data structures, the ledger discipline and the failure taxonomy; we are missing exactly
one mechanical piece — audio-conditioned generation — and one social piece: a real bank of figures with verified
identity instead of prompt descriptions.
