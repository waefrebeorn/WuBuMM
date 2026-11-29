# OBAMA MAXXING — the song, the lyric grid, and where it came from

**Project:** `obama-maxxing` · workhorse test for the local SlopCannon pipeline
**Song:** "Obama Maxxing", credited on the source lyric video as *by @waefrebeorn*, **MADE WITH SUNO**.
**Master:** 59.906 s. Extracted from the supplied vertical lyric video
(`video_a843eb272234.mp4`, 720×1280 @10 fps, AAC 44.1 kHz stereo) → `build/obama/track_master.m4a`
(48 kHz stereo AAC 192k) and `build/obama/track_lead.wav` (24 kHz mono, the slicer's input).
Note the source video is 10 fps — it is a slideshow lyric bed, not a performance; it carries no usable
on-screen performance reference.

## Lyric (as printed on the source video, verbatim)

```
[Verse 1]
we need Obama back. We have
to find Obama and bring
Obama back. Why did Obama
go? We need to get him out
of his Obama hiding hole
.Obama was hiding away deep
away and we need to fix
it. We need to find and
bring him out with the Ob
ama bait inside the middle
of the Obama circle
```

Read off eight frames of the karaoke highlight (t = 2.0, 10.0, 18.0, 26.0, 34.0, 42.0, 50.0, 58.0 s).

## Karaoke grid (line-level, measured from the highlight)

| start (s) | line |
|---|---|
| 0.0 | we need Obama back. We have |
| 10.0 | to find Obama and bring |
| 18.0 | Obama back. Why did Obama |
| 26.0 | go? We need to get him out / of his Obama hiding hole |
| 34.0 | away and we need to fix / it. We need to find and |
| 40.0 | bring him out with the Ob |
| 42.0 → 59.9 | ama bait inside the middle / of the Obama circle (held to the end) |

**Precision, honestly:** ±1.5 s, from a 2 s highlight sample. Good enough to cut scenes, **not** good enough
to drive lip-sync word-by-word.

## Why there is no word-level grid yet (and what fixes it)

`faster-whisper` (base.en, int8, CPU) was installed and run on the lead stem: **5 lines / 27 words of
nonsense** ("It'll buy my bag" for "we need Obama back"). Sung, doubled, Suno-processed vocals are outside
its training distribution — this is a known failure, not a tuning problem. The fix is a **known-text forced
aligner** (wav2vec2 CTC alignment over the printed lyric, or a mel-spectrogram DTW against the Suno render),
not a bigger ASR model. Until that lands, the plan's `<d>` spans are anchored at the line level and the
per-scene slices carry the whole phrase; the mouth is driven by the slice, which is what the audio-conditioned
model wants anyway.

## What the plan does with it

`PLAN.json` — 6 scenes × 10 s, contiguous, validated by `tools/timed_plan.py`:

1. 00–10 MEME sings lines 1–2, white backdrop (the meme's own staging).
2. 10–20 OBAMA walks an empty street, looks back — **no singer, no span** (playback over picture).
3. 20–30 searchlight sweep + MISSING poster on a pole.
4. 30–40 OBAMA in his "Obama hiding hole", searchlight passing the rim.
5. 40–50 MEME sings lines 5–6, the bait line.
6. 50–60 the lantern circle; MEME sings the last line foreground, **OBAMA's mouth remains closed** —
   the silent-mouth rule from the community validator, exercised deliberately.

Three scenes are B-roll with no visible mouth; three are singing scenes with `(S1)` speaker id and a
`<d>[English]…</d>` span. That split is the whole trick of a lyric video: the vocal plays continuously,
the mouth only has to be right when a face is on screen.
