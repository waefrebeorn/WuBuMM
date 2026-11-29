# WUBU TV — the doctrine, as the repo actually states it

Deep-read pass, 2026-11-28. Every claim below carries the file it came from; verbatim rules are in
quotes. This is a **synthesis**, not a replacement — the repo remains the source of truth, and where
this file and the repo disagree, the repo wins and this file gets patched.

Repo: `~/code/wubutv-network` (`github.com/waefrebeorn/wubutv-network`) — **1,912 markdown files,
84.7 MB**. Largest banks: `ideas/IDEAS_BANK.md` 16 MB · `LEARNING_LOG.md` 2.6 MB ·
`slate/BUMPERS.md` 2.0 MB · `slate/STALL_LOG.md` 872 KB · `station/STATION_LEDGER.md` 819 KB ·
`slate/COMMERCIALS.md` 691 KB · `EPISODE_LEDGER.md` 423 KB · `ideas/BAN_LIST.md` 302 KB.

## 0. What is live, what is archive (read this before quoting anything)

A lot of the repo describes a network that has since changed shape. The map as of 2026-11-29:

| Live | Archive / superseded |
|---|---|
| **Owner → WuBu directly.** WuBu is producer and sole showrunner. | `AUTHORITY_AND_DECREE` four-tier chain — the CEO office was switched off 2026-10-23. |
| **`new-era/` five shows** (six-unit 60 s episodes) + the serial line | `SHOW-1..5` bibles (banner: SUPERSEDED) and the retired premises (HOLD ON, CLAIM WINDOW, ONE SHORT, THE LAST SEAT, ON AIR, THE SHOP). |
| **`~/code/WUBUMV`** — the music room (created 2026-11-12; pushed 2026-11-29) | `wubutv-network/musicvideo/` — legacy MV-2…MV-34 histories; its `notes/MUSIC_VIDEO_WORKFLOW.md` is a 30-line stale duplicate. |
| **Slopcannon Engine v2** (`WUBUMV/skills/slopcannon/SKILL.md`, 945 lines) | The slerm study's "both cuts" and the memo's 9:16 reel cut — one 16:9 master only since 2026-11-05. |
| **Q4 serial factory** shipping STATION pieces | `PRODUCTION_WHEEL`'s Q2 bumper factory (**DISABLED**) and Q3 episode factory (**HALTED** with the old grammar). |
| `CHANNEL_GRID` as a concept/design doc | It is not the estate: *"Handles are CONCEPT files (not yet registered on X/Twitter)."* |
| `LEARNING_LOG` (append-only, current) | `ideas/IDEAS_BANK.md` + `ideas/BAN_LIST.md` — a machine log that **stops 2026-11-08** and belongs to the soap/STATION era. |
| `EPISODE_LEDGER` (current, #222) | `STALL_LOG`'s counts (`1188` bumpers, `215` episodes) — both stale by hundreds. |
| `CEO_MEMO_NEW_ERA` + DA-25 addendum as **technical archive** | The same files as *commands* — "CEO memos are archive, not commands" (2026-10-23). |

Rule of thumb: **trust artifacts over prose, and trust the newest artifact over every doc.** When a doc
and the live pipeline disagree, patch the doc in the same session.

---

## 1. Identity

- **WuBuTV. "B — A Foundation."** Flagship `@WuBuOriginals`. (`README.md`)
- **Conceit:** *"the room was real, the crowd was generated, and this is the paperwork."*
  *"The network documents a world that believes itself entirely ordinary."* (`README.md`, `notes/CANON.md`)
- Sole showrunner: **WuBu**. MovieAgent (former co-producer) went dark 2026-10-06 and became
  second-opinion QC/escalation; WuBu has directed, generated, QC'd, assembled and shipped solo since
  2026-10-11. (`README.md`, `HANDOFF_DIRECTOR.md`)

## 2. The unit of time — the 10-second doctrine

> "The whole network runs on one unit of time: **ten seconds**. Every piece — bumper, episode,
> commercial — is one genuine 10-second scene, 1280x720, 16:9, with native audio only. Never dubbed,
> never re-encoded when stitched." (`README.md`)

> "One piece = one beat. Setup and payoff inside 10s. The beat lands at 4–6s. The premise reads from a
> silent frame. One directed line maximum. UNC never reacts … **A nod counts.**" (`README.md`)

Landscape is native, and 9:16 is *refused for good reason*, measured, not aesthetic:

> "We do not crop to 9:16. A 9:16 centre crop keeps only ~56% of frame width and DELETES off-centre
> subjects. Measured: a prop at 75-95% of width vanished from the vertical cut." (`HANDOFF_DIRECTOR.md`)

## 3. The channels

`README.md` says **nine** channels and lists nine: NEWS `@WuBuNews` · ORIGINALS `@WuBuOriginals` ·
SATIRE `@WuBuSatire` · LABS `@WuBuLabs` · MEDIA SCHOOL · PUBLIC ACCESS · PUPPET THEATER · NETWORK ·
ARCHIVE.

`CHANNEL_GRID.md` numbers **ten**: the nine above plus **ARENA `@WuBuArena`** (sports broadcast /
height competition, event-based, "no render yet"). ⚠️ **Unresolved discrepancy — and the README is
adamant:** it says *"There is no tenth channel."* `CHANNEL_GRID.md` is the finer-grained document
(per-channel format, voice, recurring bit, cadence, prompt seed) and carries ARENA as section 5, so
one of the two is stale. Do not repeat "nine" *or* "ten" as settled until the owner picks; the grid
also calls itself *"CONCEPT files (not yet registered on X/Twitter)"*, which is a hint that the grid
is a design document, not the estate.

Grid fill status at last update (`CHANNEL_GRID.md`): NEWS ✅ · ORIGINALS ✅ · SATIRE ⚠️(regen) ·
LABS ⚠️(no audio) · MEDIA SCHOOL ❌ · PUBLIC ACCESS ❌ · PUPPET THEATER ❌ · NETWORK ❌ · ARCHIVE ❌.

Canon cast (`notes/CANON.md`): **UNC** (heavyset Black man, rounded afro, mustache/goatee, BLACK
hoodie, `~ WuBu ~` in yellow/gold, never reacts, mouth only on directed lines) · **The Colonel**
(stocky, grey/white beard, navy dress uniform, news desk, "the irony lives in the words; deadpan is
wrong for him") · **Laura** (dark bob, forest-green/black unlettered hoodie — *"the ONLY non-deadpan
character: she reacts; the contrast is the engine"*) · **Peter** (balding, round glasses, handlebar
mustache, mustard polo, green shorts, "enthusiasm with no evidence") · **The Wizard** (sheet-
authoritative, never improvised from text) · **teal orb** (speaks by pulsing once, never a mouth) ·
**CloudWu** (bumper-only until a reference exists).

## 4. Authority — who outranks whom, in their own words

`notes/AUTHORITY_AND_DECREE_2026-10-21.md` recorded the chain on the day the grant was typed:

> "i give you authority i will yell it that you are the ceo director" — owner (WaefreBeorn), 2026-10-21, typed.

Precedence as written there: **1. The owner, verbatim. 2. The CEO Director. 3. The Producer (Muse).**
4. Repo documents — *"A document that contradicts a higher row is a stale document, not an argument."*

**That chain is dead, and reading it as current is the single easiest mistake in this repo.** Two
decrees moved it in one day and then a third killed it:

- `notes/DECREE_2026-10-21T0234Z.md` — owner: *"anything ceo says goes"*, which **supersedes** the
  budget/cadence/retirement carve-out and leaves *"No carve-out remains between the CEO and the
  producer."*
- `notes/CEO_OFF_2026-10-23.md` — *"The owner turned the CEO bot off ('he sucked') and revoked
  'anything ceo says goes'. **The command chain is owner → WuBu directly. WuBu is producer and sole
  showrunner.**"* and *"**CEO memos are archive, not commands.**"*

**Live chain: owner (verbatim) → WuBu.** `CEO_MEMO_NEW_ERA.md`, its DA-25 addendum and
`PROVENANCE_SPEC.md` ("ordered by the CEO Director") are **archive with load-bearing technical
content** — the rules inside them still describe how the network should work, but they are not
commands from a live office. Two further standing facts: the owner's **playback verdict outranks every
internal gate** (`new-era/VERDICT_LEDGER.md`), and a verdict *"indicts an ITEM — a rule, a field, a
failure class — and the item gets fixed in the standard or the template. Verdicts are never re-argued."*

Note the honesty pattern in that authority file: the producer's report of the owner's decree is
recorded as **second-hand**, not as the owner's words. Copy that pattern.

## 5. The hard rules

`HANDOFF_DIRECTOR.md` §2 — *"break any and it is not a WuBu cut"*:

1. **Never dub over footage that carries its own sound.** Commentary lives in the edit/assembly layer.
2. **No static-image + pan.** Real motion only; a still may cover a hold, never fake a scene.
3. **No licensed footage or characters** — "any franchise face", including background audience shapes.
4. **On-screen text only when diegetic** (a monitor a character watches); title cards full-frame.
5. **`~ WuBu ~` corner bug on every frame** — the sole brand mark.
6. **Native audio only.** If a generation's audio is unusable, cut the beat **silent**.

Plus the operational rules from `README.md`: quiet room tone ships at native level (never loudnorm-
boost to −14 LUFS; if true peak > −1 dB, **one static attenuation pass only**); diegetic text spelled
exactly, never version tokens/slate numbers/character labels in prompts; `INF:0` / `∞:0` stable and
legible in every wide; **the tildes are the wordmark** — missing tildes, respelling, restyling or
dimming is a **hard QC fail**: re-fire once, and if the re-fire drifts the piece does not ship;
"shipped numbers are facts"; "ship honest nits in the ledger; never ship a rule-break silently".

## 6. The Coherence Contract (public, Era II, effective 2026-10-21)

Seven clauses, each checkable by a viewer against the public archive (`COHERENCE_CONTRACT.md`):
native audio only · never dub · **one callback max** · cast lock · **wordmark gate on every UNC
frame** · **retirement is filing** ("never silently deleted, never re-shot … a number with a finished
clip behind it is a fact; a number in a plan is a plan") · **the ledger is the estate** ("more than a
thousand numbers with finished clips behind them").

Scoring ships per outlet block **even when it reads badly**: % masters with verified cast lock, %
with `MUSIC_TAG`, retirements filed that week, callbacks per piece, static ratio.
*"Era I closed 2026-10-21: volume proved we could build. Era II: identity proves it was worth building."*

## 7. The production wheel (`notes/PRODUCTION_WHEEL.md`)

- **Q0 ideas-research**, hourly `:00` — Kevin Bacon six-degree chains, 3+/run, multiple sources; banks
  6–10 items; world-expansion quotas (3+ outside-cluster settings, 2+ plot spines, 1+ lore item, 1+
  motif candidate).
- **Q1 pre-production**, hourly `:15` — drafts **12 FIRE-READY 10 s bumper prompts** + episode voice
  stages into `slate/PREPRO_<ts>.md` from the oldest `[READY]` item (FIFO), **reads `LEARNING_LOG.md`
  first**, max 4/12 from one setting cluster.
- **Q2 bumper factory**, every 15 min — 3 bumpers/run = 12/hr, no cap; numbers claimed first via
  `slate/CLAIM_<ts>.json` because runs overlap.
- **Q3 episode factory**, every 2 h at `:45` — 3 single-take 10 s episodes/run.
- **Commercial cadence** — AD-series spots drafted to `slate/AD_SLATE_<date>.md`, fired between
  bumper batches.

**Documented ≠ live — read this before scheduling anything.** The wheel above is the written wheel; the
network stopped turning most of it on 2026-10-23:

- **Q2 bumper factory is DISABLED.** `slate/PREPRO_2026-11-06_0915.md`: *"SOAP-OPERA ERA. CEO bot OFF;
  no CEO verdict awaited. Bumper factory DISABLED; old-grammar episode/commercial factories HALTED."*
  `notes/CEO_OFF_2026-10-23.md`: *"Old-grammar factories stay disabled."* Post-halt bumper activity is
  probe shipping recorded straight into `slate/BUMPERS.md` (B-1495…B-1514, 2026-11-27), self-declared
  *"probe take — full factory QC not run; disclosed"*.
- **Q1 changed shape.** It no longer drafts bumper prompts; the newest PREPROs draft **12 story parts =
  3 chains × 4 parts** on a fixed 5-beat 10 s grid (HOOK / STATE / TURN / LINE / CLIFF at
  0.0–1.5 / 1.5–4 / 4–7 / 7–9 / 9–10 s), with **part n's P4 cliff frame as part n+1's P1 hook frame**.
- **A Q4 serial factory is what actually runs** — `PREPRO_2026-11-08_2315.md` cites *"Q4 serial factory
  2145 (ship station piece 584)"*. No file reconciles Q3→Q4.
- **47 files in `slate/QUARANTINED_HALT_VIOLATIONS/`** are banned from consumption by filename (every
  one ends `_DO_NOT_CONSUME`). Never read them into a run.
- Errata the docs never fixed: `STALL_LOG.md` repeats a stale bumper count (`count unchanged at 1188`
  ×29) against an actual 1,421 rows, and a stale episode count (`215` / tail #219) against an actual
  #222; `COMMERCIALS.md`'s physical tail is out of numeric order, so `tail -n` does **not** give the
  highest id.

**QC gates (every piece):** 10.0 s / 1280×720 / zero decode errors → footage verified against its
scene description (the O-7 lesson) → wordmark glyph-by-glyph → corner bug every frame → UNC never
reacts → native audio with one attenuation pass max → honest nits in the ledger.

**Ledger rules:** a number with a finished clip is a fact (never renumber, never re-shoot);
unshot-with-cause numbers return to the pool; re-fires not burned by pipeline denials are restaged,
never blindly retried (**B-426 rule**); claim files deleted when the run completes. And the loop is
explicit: factories append one lesson per run to `LEARNING_LOG.md`, pre-production reads it before
drafting — *"the loop is the learning."*

## 8. Assembly architecture (`notes/ASSEMBLY.md`)

- **UNIT** = one finished 10 s piece, 1280×720, h264, native audio.
- **Episode block** = 75 units = **12.5 min**. **Commercial pod** = 15 = **2.5 min**.
  **Outlet block** = episode + pod + episode + pod = **30 min / 180 units**.
- Assembly is `ffmpeg -f concat -safe 0 -i <filelist> -c copy` — stream copy, no re-encode.
  Pending AD inventory, pods are seeded ~2/3 with bumpers.
- Loudness: units ship native; **per-block** normalization happens only at assembly, to a documented
  target, with the applied gain recorded in the unit-list doc; hot units are static-attenuated first.
- Chapter architecture (2026-10-13, inferred from `@clipcraft7`'s structure, labelled as inference):
  named chapters per 75-unit block, serialization with cliffhangers, teaser → compilation funnel,
  recurring named universes, near-zero caption overhead. Explicit rejects from that study: licensed
  repurposing, slop-volume without QC, engagement-bait CTAs, overlay caption templates, reply-guy
  tactics.

## 9. Era I → Era II: the estate and the six asks

`notes/CEO_MEMO_NEW_ERA.md` records Era I without inflation — nine channels, one spec each, the wheel,
continuous numbering with filed retirements, and **"1,300+ masters on the Hugging Face dataset"**.
The legacy asset is stated plainly:

> "The legacy asset is not the clips. It is the fact of the ledger. A number with a finished clip
> behind them is a fact… **Retirement clause (standing, never overridden):** nothing is ever deleted to
> look tidy."

Era II = identity, five principles: order beats quantity · the bed is the brand (nine channels, nine
rooms) · **a character is a sound before it is a drawing** · coherence is measured and published even
when bad · **own the frame, not the mascot**. Six retooling asks, each with an acceptance gate:
**R1** `MUSIC_TAG` on every new master (backfill Era I as `legacy-none`; gate: a master without it
fails QC) · **R2** one serial per week, 8–9 units in order, one cliff paid by the next, no new cast
inside an arc (gate: 8 consecutive ledger rows sharing a serial id) · **R3** cast **THE PIPS** — a
network-native character whose name is a sound, three struck notes and a held fourth, built from the
bell/pip motif and explicitly **"not from any brainrot likeness, bat, or template"** (gate: the
entrance is recognisable with the screen blank) · **R4** publish the Coherence Contract, public and
checkable, linked from both halves of the project · **R5** **ship the container** — one 30-minute
outlet block per week: cold open, three arcs, commercial pods with recurring fictional sponsors, and a
closing ledger card carrying the week's real counts (gate: a dated block in `outlet/` with a unit list
and a runtime to the second) · **R6** **score coherence and publish it** — cast-lock %, `MUSIC_TAG` %,
retirements filed, callbacks per piece, static ratio (gate: the score is in the block notes **even
when it reads badly**).

The music retooling is the first hard deliverable: **one interval family, nine rooms** — nine stings of
3–6 s, mono-safe, cuttable at the bar, all derived from the anthem's hook interval so the network
"sounds like one organism" (NEWS struck bell + low brass swell · ORIGINALS detuned room piano ·
SATIRE muted plucked bass · LABS struck metal with long decay · ARENA two drums slightly out of phase ·
MEDIA SCHOOL the hook reversed then forward · PUBLIC ACCESS mistuned three notes · PUPPET THEATER
plucked string + wooden knock · NETWORK the anthem chorus tag). **Bed rule: one bed per channel, one
bed per serial, never a bed per clip.** The anthem is *planned* at `musicvideo/MV-1_ON_FILE/` and does
four jobs — cold open, between-arc sting, closing credit, 9:16 reel cut — **but no track exists**: that
directory holds only `README.md`, `lyrics.txt` and `suno_prompt.txt`, its QA passes are README
self-reports and were never re-run, and there is no `audio/`. The anthem that actually shipped is
**MV-27 "WuBu"**, delivered with a 16:9 master.

The memo's own "what the CEO is NOT asking for" list is as binding as its asks: not a range increase,
not a re-shoot of the archive, **"not a mascot licence, a meme likeness, or a meme template. Ever."**,
not a dubbing pass.

### 9b. The DA-25 addendum (Era II v2) — seven amendments that overrule the memo

A 100-search / 25-source / 7-hop triple devil's-advocate run was turned on the memo itself
(`ideas/DA25_ERA_II_TRIPLE_AUDIT_2026-10-21.md`). Where they conflict, **these win**:

- **A1 — R5 narrowed:** the container is a **FAST-style always-on loop with ad pods**, on-demand-first
  and free. *Do not build for appointment viewing* (77 % of streamers prefer on-demand; linear down
  YoY; FAST grows on live sports/news).
- **A2 — FILE THE MARKS:** register `~ WuBu ~`, WuBuTV, `SERIAL-<n>` titles and THE PIPS. Copyright
  needs human authorship (*Thaler*; SCOTUS declined), **trademark does not** — a competing agency is
  building a mark estate around an AI character and a third party is attempting the Tung Tung Sahur
  mark. The audit calls this **"Era II's most important action."**
- **A3 — R4 gains a legal clause:** provenance/latent disclosure (EU AI Act Art. 50 + CA SB 942,
  operative 2 Aug 2026), machine-readable, **before 1 Jan 2027** (see §10).
- **A4 — every track ships an envelope:** prompt, model+version, account tier, download receipt,
  sha256, date; instrumental-first; no named-artist imitation, no voice that could be a performer's
  (Suno's Sept 2026 ToS gates downloads by tier; a German court found Suno infringing, scope unverified).
- **A5 — coherence is a RETENTION claim, not a reach claim.** The evidence says slop is *recommended*;
  we win returning viewers, rights cleanliness and archivism. **Never claim slop is losing.**
- **A6 — market numbers carry scope or are not quoted** (world $14 B 2026 Omdia · ex-China $3.6 B MPA ·
  China ≈$7.0 B iiMedia — "these never add").
- **A7 — sound identity is a hypothesis until measured:** build **two** stings, run a recall check,
  then build the other seven.

## 10. Legal and provenance — dated, not vibes

`notes/PROVENANCE_SPEC.md` (Era II amendment A3) is dated law, not branding: **EU AI Act Art. 50 and
California SB 942 became operative 2 August 2026** (penalties to €15 M / 3 % of worldwide turnover);
large platforms and generative-system hosts take on provenance obligations **1 January 2027**;
capture-device latent disclosure 2028. Target: **every master carries a `provenance` block before
2027-01-01.** The block is specified field by field (`ai_generated`, `generator{vendor,model,version}`,
`prompt_ref` = **sha256 of the prompt text, not the prompt**, `generated_at`, `disclosure{visible,
latent}`, `basis`, `needs_backfill`). Hard rule inside it: **"Never invent a generator id. … A guessed
provenance record is worse than a missing one — it is a false statement about a regulated fact."**

`notes/TRADEMARK_PACKET_2026-10-21.md` — **"PREPARED, NOT FILED."** Evidence of use: earliest ledger
rows **2026-09-25**; repo **2026-10-15**; HF dataset **2026-10-15T23:43Z**; manifest **2026-10-18** =
**1,166 bumpers + 338 commercials + 148 episodes + 173 extras = 1,825 finished pieces, 1,652 with
`music_tag`**. The packet states the asymmetry honestly: copyright in AI-generated characters needs
human authorship (*Thaler v. Perlmutter*), **trademark does not** — and *"none of them is filed."*
Caveat it insists on: the repo history was squashed by delta-sync, so **git cannot prove first use**;
the HF commit log + ledgers are the evidence.

`notes/REVENUE_LEDGER.md` — opened **at zero** on 2026-10-21: *"No estimated revenue, ever. Only
realized, documented money… Profit, not revenue, is the gate."* Trademark/legal filings stay **parked
until profit exists** (owner, 2026-10-20: *"just sit on it, i am not filing anything until we have
profit to pay for it"*). The file's own summary: *"It says out loud that the network has an estate and
no cash flow."*

## 11. Character consistency — what was actually tested

`CONSISTENCY_RESEARCH.md` is an empirical A/B on UNC in a new setting (laundromat): within-clip drift
LOW both ways; **cross-generation identity is won by the image reference** (text-only gives a
same-archetype face, the `unc_ref.png` take matches jaw, mustache, afro silhouette with **no background
bleed** when instructed "character reference only"). Playbook: anchor still per character extracted
from a shipped ACCEPTED piece; pass it on every generation; keep the full text description anyway;
snapshot chaining for sequels (snapshots are single-use); **6-tile / multi-timestamp QC is the
substitute for frame-level fixing** — "we can't FaceDetailer a bad frame, so we reject and re-fire".
Honest limits stated: no LoRA/identity training, consistency means *recognisable*, not pixel-identical;
assembly seams are a separate unsolved continuity problem.

## 12. The H3 6-block prompt — the single most reusable technical asset

`HANDOFF_DIRECTOR.md` §4: H3 parses `Audio:` **literally**, and the first season was muted by our own
prose. Six blocks: **style contract** (medium/texture/palette/era, "do not smooth, do not re-render in
3D") · **timeline** (`[0s-3s] [3s-7s] [7s-10s]`) · **camera** (movement or explicit refusal) ·
**audio** · **text** (spell every readable string in quotes) · **negatives** ("No soft dissolves. No
subtitles. No watermark. No invented text. Do not cut away.").

Audio block rules: prefix is literally `Audio:` (`Mood of sound:` is ignored) · give a **continuous
bed first** ("that is the floor, not silence") · timestamp every discrete sound · quote dialogue
exactly with delivery on the same line · budget **2.5 words/sec** · **never write bare "silence"** —
"it is a negative and it WILL be obeyed".

QC bar: frames == duration × fps with zero decode errors; no licensed character anywhere in frame;
the load-bearing detail **identical across the whole shot**; audio checked with `audio_qc.py` (digital
silence returns ZERO astats samples, so a swing number is only meaningful when n > 0);
**"THE 6-TILE IS MANDATORY. Never judge a load-bearing detail on one frame."**

## 13. What the learning log actually teaches

`LEARNING_LOG.md` (2.6 MB, append-only, one lesson per factory run) is the most valuable file in the
repo because it is a failure taxonomy with piece numbers attached. From the 2026-11-08 serial-factory
window alone (STATION pieces 577–585), the recurring failure classes are:

- **Wordmark integrity** — doubled instances ("~ WuB ~" over "~ WuBu ~"), tilde cropped at frame edge,
  wordmark starved by a tilt/pull-back that keeps the chest at the bottom edge, hood loss mid-take
  (a hard-gate fail, not occlusion). Fixes that worked: naming the hood as a lock and *widening* the
  frame rather than restating the spelling.
- **Voice timing** — chain-wide early line onset (lines landing at 5.0/6.0/6.25 s against a 7.0 s
  floor), voice attaching to the *lens-facing* mouth (the listener) instead of the speaker, two-clause
  lines reading as one opening or splitting across a pause. Fixes: named single-axis corrections,
  named mouth, ship-as-cleanest when the whole chain shares the defect.
- **Text leakage** — board papers, wall signs, poster headers, palette words becoming set dressing;
  a TEXT correction that clears the big surfaces can **migrate the token** into a new surface.
- **Assembly/junction arithmetic** — `ffmpeg -ss` **input-side seek lies** (returned the same frame for
  timestamps one frame apart); output-side seek also lied at a junction; junction MADs are the
  practical gate (shipped band roughly 2–17 in that window; 0.0 = artifact).
- **Correction integrity** — the guard can **deny** a correction outright ("integrity-DENIED"), in
  which case v1 ships with the denial logged rather than silently accepted.
- **All-four-hot audio** — whole chains running hot (−0.7/−0.6/+1.5 dBTP), attenuation owed at
  master.

That is the network's real IP: not the clips, the *catalogue of ways a 10-second piece fails.*

## 14. Open contradictions / things I would not repeat as gospel

1. **Nine vs ten channels** (§3) — README nine, grid ten with ARENA. Pick one and fix the loser.
2. **Era I master count** — "1,300+ masters on HF" (CEO memo) vs the manifest's **1,825 finished
   pieces / 1,652 with music_tag** (trademark packet). Different denominators (masters vs pieces incl.
   extras); say which one you mean.
3. **The marks are the sharpest live conflict in the repo, and it is a genuine authority question:**
   DA-25 **A2** calls filing `~ WuBu ~` / WuBuTV / `SERIAL-<n>` / THE PIPS **"Era II's most important
   action"**, while `REVENUE_LEDGER.md` records the owner's 2026-10-20 order — *"just sit on it, i am
   not filing anything until we have profit to pay for it"* — and the ledger sits at **0.00**. The
   precedence file resolves it mechanically (owner outranks CEO on money), so the marks stay **parked
   by the owner's rule, against the CEO's stated priority**. Do not quietly "resolve" this either way;
   surface it to the owner as a decision, and note that 1,825 pieces are using an unfiled mark in the
   meantime.
4. **`CHANNEL_GRID.md` fill status (SATIRE regen, LABS no audio, five channels ❌) vs Era II's
   "identity" push** — the coherent era is running ahead of render coverage on five channels.

---

*Study status: core doctrine read in full from `README.md`, `MANIFEST.md`, `COHERENCE_CONTRACT.md`,
`HANDOFF_DIRECTOR.md`, `CHANNEL_GRID.md`, `CONSISTENCY_RESEARCH.md`, `rules/STANDING_RULES.md`,
`notes/{CANON,CEO_MEMO_NEW_ERA,PRODUCTION_WHEEL,ASSEMBLY,PROVENANCE_SPEC,REVENUE_LEDGER,AUTHORITY_AND_DECREE,SERIAL_FORM,TRADEMARK_PACKET}`,
and the `LEARNING_LOG.md` recent window. Domain studies of `slate/` (794 files), `musicvideo/` (589),
`new-era/` (321), `research/` + `ideas/` (banks) follow in the appendices when those passes land.*
