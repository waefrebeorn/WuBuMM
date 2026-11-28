# Brainrot format — measured spec, and how our chain executes it

Research pass 2026-11-28. Eight independent 2026 sources agree on the
structure almost word for word, which is unusual and makes it usable as a spec rather than a vibe.

## The format (three layers, 9:16)

| layer | what it is | why |
|---|---|---|
| background | muted looping gameplay, **continuous** left-right motion (Subway Surfers / parkour), often 1.25x | occupies the eye without telling a story |
| voice | one narrator, slightly fast, no long pauses | carries the content |
| captions | **1–2 words at a time**, upper-middle third, heavy font, dark stroke, word-by-word highlight | lets a muted viewer follow — this is the retention engine |

Export **1080x1920, 30 fps**. **Cut the first half-second**: frame one is the hook.

## Beat skeleton (target 22–45 s)

| window | beat | content |
|---|---|---|
| 0–3 s | hook | contradiction / surprising claim — opens the question |
| 3–15 s | escalation | premise gets weirder, who/what/when delivered fast |
| 15–25 s | twist | the turn |
| 25–38 s | payoff + CTA | reward for watching, then one ask |

Retention cliff sits near **38 s**; past 60 s it is no longer the format. Write the hook **last**:
find the most surprising moment, then open with that.

Density: a 1–3 frame meme reaction every 3–5 s; SFX on punchlines; music/ASMR bed at 15–25%
under a full-volume voice.

## Who does what in our stack

- **big-mac** (`~/code/big-mac`, C11 sample-accurate DAW, pull-based engine, offline export reuses
  the render path) — the audio truth: voice + SFX + bed, sample-exact.
- **WuBuMM / H3** — the picture: text→video and the vertical background loop.
- **wuBu3D** — VFX/3D inserts, the reaction beats, and any real geometry.
- **wubutv-network** (`notes/MUSIC_VIDEO_WORKFLOW.md`) — the bench: prompt-per-section, one
  section at a time, QC each, assemble on a master bed.

The whole point of owning the DAW is that **sync must be sample-accurate, not eyeballed**. Beat
boundaries, caption word timings and SFX cues should be one data structure that the audio engine
and the video assembler both read — not two timelines hand-matched.

## Timeline spec (the artefact to generate per video)

```
video:   { w: 1080, h: 1920, fps: 30, dur_s: 38 }
beats:   [{ t: 0.0,  kind: hook },    { t: 3.0,  kind: escalate },
          { t: 15.0, kind: twist },   { t: 25.0, kind: payoff }]
voice:   { tts: <voice>, wpm: 165, start_s: 0.0 }
words:   [{ t: 0.00, w: "APPLE" }, { t: 0.22, w: "IS" }, ...]   # word-level, drives captions
sfx:     [{ t: 2.90, cue: punch }, { t: 14.80, cue: record-scratch }]
bed:     { gain_db: -14, loop: <file> }
bg:      { clip: <file>, speed: 1.25, muted: true, y_offset: 0.5 }
inserts: [{ t: 5.2, frames: 3, asset: <file> }, ...]
```

`words` is the load-bearing array: captions, voice and SFX all hang off it, so getting it from the
TTS alignment and feeding the same file to big-mac and the compositor is what makes the output
look *edited* instead of generated.

## Character/IP boundary

Original characters, licensed properties, or clearly-labelled parody only — nothing presenting a
real public figure or a trademarked character as real or as publication. The format mechanics above
are what actually drive retention; the characters are replaceable.

## Sources

- makeviral.ai — "What Is Brainrot? The Video Format, Explained" / "How to Make Brainrot Videos (Full 2026 Workflow)"
- opus.pro — "Brainrot Edit Style Explained"
- clipverdict.com — Revid 2026 guide (45 s scene table, word-by-word karaoke captions)
- facelessgenie.ai — four-beat structure, 38 s retention cliff
- viralmint.net, vidmuse.ai, aicreatoru.com — corroborating layer/beat descriptions
