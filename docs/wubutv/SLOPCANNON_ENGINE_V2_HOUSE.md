# Slopcannon Engine v2 — the house method, as WUBUMV actually states it

Study pass 2026-11-29. **Source of truth: `~/code/WUBUMV/skills/slopcannon/SKILL.md`** (945 lines,
77 KB, "Slopcannon Engine v2 — song in, music video out"). Repo:
`github.com/waefrebeorn/WUBUMV` — "the music room", created 2026-11-12, pushed 2026-11-29T02:55Z,
**code and text only** (no audio/video; media stays on the machines/HF dataset).

Read this as a map. The skill governs; where this file and the skill disagree, the skill wins.

## What WUBUMV is, and what is old

- **WUBUMV is live.** 3,615 files, 45 MB, 1,397 text docs. `projects/` 3,331 files · `tools/` 188 ·
  `research/` 70 · `skills/` 17 · `studio/` 5. Three skills: `slopcannon`, `video-api-mastery`,
  `visual-mv-forms`.
- **Legacy:** `wubutv-network/musicvideo/` still holds MV-2 … MV-34 (30 delivered projects, 847 scene
  rows) and its own older playbook. `MIGRATION.md` says the MV histories move "only once the live
  pipeline is quiet". The in-tree `musicvideo/notes/MUSIC_VIDEO_WORKFLOW.md` is a **30-line stale
  duplicate** — do not work from it.
- **The AirBuddDwyer corpus** (three X articles archived in `docs/wubutv/cases/`) is a **benchmark**,
  not our law. It describes someone else's service. Where the two collide, the house engine wins.

## The one rule

> "The song is the timing authority. The story, the cuts, and the captions follow the song, never the
> other way around. The user's track is muxed untouched as the sole master audio; generated audio is
> dropped, never a soundtrack and never a timing source."

Two delivery laws hide inside "untouched", and both were paid for with a shipped bug:

- **The master's audio stream must be AAC** (48 kHz stereo ~192k, faststart). *"NEVER stream-copy an MP3
  track into an MP4: ffmpeg decodes it fine (so a PCM-identity gate passes), but phone players render
  the file silent — this exact bug shipped on MV-2 (2026-11-02) and again on MV-6 (2026-11-06)."*
  The gate ffprobes `codec_name`.
- **Video is CRF 18**, libx264 medium, yuv420p, 1280×720, 24 fps. MV-6 shipped at CRF 15 (150 MB) and
  the user's phone would not play it; the CRF-18 re-encode (111 MB) is the master. The gate reads the
  x264 SEI from the delivered file, not the encode command.

**Format law (user, 2026-11-05): ONE 16:9 master only — no 9:16 reel, no chat copy.** This supersedes
the "both cuts" language in the older slerm study.

## Word-sync — "the whole game"

- Measure **both sides**: song word times from `LYRIC_TIMELINE.md` / `SONG_WORDS.json`; each take's sung
  word times from transcribing the take's own generated audio.
- **Slot alignment is not word alignment.** A take placed by its window with words sitting elsewhere in
  that window is not synced and never ships as sync.
- Per-word data **places** phrases; the warp that ships is **phrase-level and smooth** — one factor (or
  one linear ramp) per sung phrase, never per-word `setpts` steps (those lurch and read as jumps).
- **Anchors are visible mouth events**, not audio words: audio-word anchors preserve the mouth lag
  (~0.5–1 s in some takes). Every hook occurrence gets its **own** mouth-verified anchor — hooks are the
  weakest anchors (ASR may hear the hook zero times).
- **Speed-up is fine; slow-down is capped** — never slower than 2× slow (playback < 0.5×) on any
  interval. A slot that cannot fit inside the caps is **STRUCTURAL** → montage or cover, never a long slow
  stretch.
- Gates re-run on the warped output; the master gate reads **mouth state at every line onset and every
  hook onset** (open / transitional / closed at onset and +0.15 s). **Any hook onset closed = GATE FAIL.**
  Pixel-diff placement evidence is *not* a sync gate — donor frames on an onset pass placement with the
  mouth shut.
- Measured proof: MV-5 v4 took hooks from 6/30 open to **29/29 open-or-transitional**, and in-phrase
  judder steps **89 → 0**.

## Continuity — made at fire time, not in the edit

MV-11 v1 passed every internal gate and was rejected on playback: *"the same image and then some 4
seconds of splash gen."* Every take opened on the same anchor still and burst late. The fix is a
generation method:

- **Last frame → first frame chaining:** take N+1's first image = take N's last frame, second image = the
  scene's own reference. Fresh starts are allowed for cuts, but a fresh frame must still line up with the
  outgoing world (light, framing, subject position).
- **`resume_from_snapshot_id` is the first-choice chain** for continuations (probe P1: frame-0 MAE 45.24
  vs the resumed ending); the two-image chain is the fallback.
- **Portal-chain transitions** (arrival-from-above → exit through a visible portal) survive world changes
  that frame matching does not; universal joint heads/tails make any take able to follow any take.
- **Per-project reference stack** written before volley 1 (`REFERENCE_STACK.md` + `work/stills/stack/`),
  never one anchor still reused across scenes.
- **Plan the full 10 s of motion** (0–3 / 3–7 / 7–10 keyed to song events). A prompt that only describes
  an opening image is not a vehicle.
- **Cuts land only on frames already in motion**; trim the anchor-still head off every take.
  **Stop-start flow is a QC fail** even when every word lands.

## The eight stages, each gated

0. **Receipt** — copy the track, md5, log it, keep lyrics verbatim, measure duration; ask the rights
   question once and log the answer. Never send a track back for a timing miss.
1. **Timeline** — `LYRIC_TIMELINE.md` before any scene: section boundaries, per-line times, confidence
   tags `[confirmed]` / `[inferred]` / `[assumed]`. Gate: no plan from a uniform grid.
2. **Bank** — `ASSET_BOARD.md` + `POSE_CARDS.md`; identity is selected from the bank, never re-described.
   Gate: no vehicle may name a character, outfit, prop or place with no bank row.
3. **Plan** — `MV_PREPRO_MV-<n>.md`, one machine-readable row per scene (song in/out, lyric lines,
   SINGING or CUTAWAY, setting, characters + bank refs, one beat, one camera move, motif, transition).
   Frame 0 is the peak image; the plan must pass the **banger test**.
4. **Fire** — volleys, capped, **one variable per reroll**; a third reroll of the same vehicle is refused
   (retire + restage).
5. **QC** — scored gates G1…G7 (character consistency, zero unwanted on-screen text, no licensed material,
   performance window for SINGING, audio-sync placement, banger check, **G7 wrong-lyric**), each
   pass/flag/fail with confidence. No take enters the cut without a QC row; no master assembles with a
   failed gate open. **G6 counted rules:** no single vantage >10 s without a cutaway · every montage span
   ≥5 s carries ≥3 distinct collision types per 10 s · a **mouth-lie cut** fails · rule-of-six triage read
   (any section ≤2 on emotion fails even if every number passes — "MV-5 class") · **grain-toggle test**
   (toggle the grain off: if the frame does not suddenly look plastic, the grain was too light).
   **G7** = take-ASR word overlap vs the slot's planned words (`|A∩P|/|P|`), <0.5 REJECT, validated on
   MV-14's 65 KEEP takes (43/43 own-pairs ≥0.5, median 1.0; both real wrong-segment takes caught).
6. **Assembly** — window-first section timing; never the peak-tween method (it produced fake alignment on
   MV-2 v1 and was rejected by the user).
7. **Delivery + provenance** — one 16:9 AAC/CRF-18 master, `MUSIC_VIDEO_LEDGER.md` with scene/take/QC/
   rights per master.

## Hard stops (the engine's refusal list)

No plan from an unmeasured timeline · no SINGING vehicle without performance-window staging · no take
without a QC row · no third reroll · no generated audio as soundtrack/timing · no song time-stretch · **no
MP4 whose audio is not AAC** · no captions burned into generated footage · no licensed characters/plots/
dialogue/logos or real-person likeness for commercial use · **the peak-tween method forever** · no
slow-down past 2× · no frozen frame while words play · no reused take covering vocal words at a different
song position · no stop-start flow · no hard jump cut inside a lyrical passage, no closed-mouth cover
under a sung line · and **none of SlopCannon's name, branding, contest/merch mechanics, wiki text, prompts
or UI** — "the workflow is rebuilt, the brand is not."

## The research engine behind it

`research/slopcannon-improvement-loop/loop-01…06` — a recursive Kevin Bacon loop on the engine's core,
plus `slopcannon-deep-research-20261101-0452`, `taste-slerm-research-2026-11-13`,
`esoteric-ai-video-attention-20261115`. The headline measured findings worth carrying:

- **The anchor is ~150 ms early and the mouth leads by ~120 ms** (loop 1, hop 2–3: Whisper drifts;
  anticipatory coarticulation; ITU-R BT.1359 detects audio-lead at +45 ms / lag at −125 ms; McGurk window
  30 ms lead → 170 ms lag). The snapper's median 0.052 s correction is the pipeline paying that tax
  empirically. Consequence: **hand-check plosive-initial words** (silent closure before the burst).
- **No unsung-word flag** — a line the model decided not to sing still gets a lipsync scene unless the
  author notices. (Same family as the G7 gate, which came later.)
- **A voicing gate failed structurally** (12.5 % vs an 80 % bar; pYIN voiced fraction inverted): the mix's
  periodicity is dominated by the accompaniment, so **Demucs stays the segmenter** and the bar was held,
  not lowered. That is the house standard in miniature: a failed bar is a finding, not a prompt to lower
  it.
- Detectors that would not build were **rebuilt in C11** rather than abandoned (`c11_mir`, `c11_sep`,
  `c11_tsm`, `c11_flow`, `c11_voice`, `c11_vibrato`, `c11_casa`, `mdx_stemact`, `g7_wrong_lyric`), each
  with a measured verdict in `MIGRATION.md` — including the ones that **FAILED**, kept as evidence.

## How this changes what we do

1. The `music-video-direction` skill is the *general* craft (any model, any service). **This engine is
   the law for our MVs** — load `~/code/WUBUMV/skills/slopcannon/SKILL.md` before building one.
2. The AirBuddDwyer ref-pack/bible/depth-staging material is still useful at **plan** stage; it does not
   override the word-sync, continuity, QC-gate or delivery law above.
3. One master, 16:9, AAC, CRF 18. No 9:16, no chat copy — the user's standing format rule.
