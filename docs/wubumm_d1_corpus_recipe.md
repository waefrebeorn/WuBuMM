# WuBuMM D1 Corpus Recipe — Music3 Conditioning LLM (Qwen3-8B → 0.6B GKD)

Research date: 2026-08-24. Goal: corpus for a student LLM whose only job is
caption+lyrics → hidden states conditioning the Music3 flow-matching model.

## 1. Music3 prompt format (authoritative)

Two inputs (official MiniMaxAI/MiniMax-Music3 HF card, GitHub repo, ComfyUI docs):

**Structured Caption — three sections:**
- **Global Metadata**: genre, subgenre, BPM, key, scale, emotional progression, listening scenario, production profile
- **Vocal Details**: vocal gender, timbre, performance style, harmonies/backing vocals, vocal effects
- **Arrangement**: primary/secondary instruments, section-level instrument evolution, groove, bass, percussion, textures, spatial effects

**Lyrics** — plain text with executable section tags:
`[Intro] [Verse] [Pre-Chorus] [Chorus] [Post-Chorus] [Bridge] [Instrumental] [Solo] [Outro]`
(case-insensitive; API example uses lowercase `[verse]`). Tags are the ONLY structural
instruction; lyric text conveys mood. Inline musical constraints may be attached after tags.

Serving interface (sglang-omni / diffusers): `input` = lyrics with tags,
`instructions` = caption. ComfyUI node: two text boxes "Caption" + "Lyrics", max_duration ≤ 300s.

Official caption examples (26 tracks / 11 genres): https://minimax-ai.github.io/music3-demo/
Official caption rewriter skill (use as teacher-prompt template for synthetic captions):
https://github.com/MiniMax-AI/MiniMax-Music3/blob/main/skills/music-caption-rewriter/SKILL.md

## 2. Real caption datasets (HF)

| Dataset | Size | Format | Link |
|---|---|---|---|
| google/MusicCaps | 5,521 | `aspect_list` (tag list) + multi-sentence musician caption | huggingface.co/datasets/google/MusicCaps (CC-BY-SA-4.0) |
| Song Describer (Manco et al., arXiv:2311.10057) | ~1.1M caption-audio pairs derived from MagnaTagATune/MTG-Jamendo metadata | natural-language captions from tags | github.com/mancoilaria/SongDescriber |
| AudioCaps | ~50k | short single-sentence audio captions (not music-specific) | huggingface.co/datasets/acmc/AudioCaps (or original) |
| WikiMuTe | ~5500 clips × multiple descriptions | web-sourced caption + aspect list | arXiv 2203.16079 |

MusicCaps row shape (exact):
```
aspect_list: ['low quality','sustained strings melody','soft female vocal','mellow piano melody','sad','soulful','ballad']
caption:     "The low quality recording features a ballad song that contains sustained strings,
              mellow piano melody and soft female vocal singing over it. It sounds sad and soulful,
              like something you would hear at Sunday services."
```

## 3. Lyrics datasets with structure tags

| Dataset | Notes |
|---|---|
| Dr3dre/Genius-song-lyrics-cleaned | 5M+ songs, normalized `[Verse]/[Chorus]` headers — main lyrics source |
| theelderemo/genius-lyrics-cleaned | headers simplified to canonical `[Chorus]` etc., contributor meta stripped |
| asigalov61/Lyrics-MIDI-Dataset | large-scale lyrics + symbolic alignment |
| LACLD (Lyrics Alignment & Conditional Lyrics Dataset) | aligned lyric lines ↔ timestamps; conditional generation w/ structure (ISMIR 2022, Won et al.) — good for line-level conditioning realism |

## 4. Synthetic caption generation (proven approaches)

1. **MusicCaps itself is this pattern**: musicians wrote aspect lists first, then free-text
   captions grounded in them.
2. **LLM tag→caption expansion**: SongDescriber and MTG-Jamendo pipelines template/LLM-expand
   genre/mood/instrument tags into fluent sentences (see Manco et al.; "Enriching Music
   Descriptions with a Finetuned-LLM", arXiv:2410.03264 — finetunes an LLM on MusicCaps-style
   captions conditioned on metadata).
3. **MusicGen's data recipe**: shuffled-tag templated captions + LLM paraphrase augmentation.
4. **MiniMax official rewriter skill**: brief description (+ optional tagged lyrics) → full
   Global Metadata/Vocal Details/Arrangement caption. Use it directly as your synthetic generator.

## 5. Concrete corpus recipe (all locally generatable)

Three task types mixed for GKD (student sees exactly its deployment distribution):
A) caption→hidden-state conditioning rows (dominant), B) lyrics formatting/structure rows,
C) caption rewriting (brief → structured), mirroring the pipeline's actual call patterns.

### Row type A — conditioning row (~60%)
```json
{"task": "condition",
 "caption": "Global Metadata: Genre: melodic trap / dark R&B. BPM: 140. Key: F minor. Emotional progression: cynical and nocturnal, relaxing into a numb outro. Listening scenario: late-night headphones. Production profile: clean modern mix, wide low end.\nVocal Details: male lead, heavy autotune, rhythmic sing-rap flow, ad-lib doubles in hooks, subtle pitch-drop FX.\nArrangement: deep bouncy 808 sub-bass, rolling triplet hi-hats, moody ambient synth pads; drums drop out at bridge, pads swell into final chorus; tight stereo hats, reverbed snare.",
 "lyrics": "[Intro]\nShe so typical typical\n(typ-typ-typical)\n\n[verse]\nTold her save it\nI'll show her how it really goes\n...\n\n[chorus]\nI swear I've seen your face\nin every single town\n...\n\n[outro]\nI swear I've seen your face"}
```

### Row type B — brief→structured caption rewrite (~30%)
```json
{"task": "rewrite",
 "input": "A warm acoustic pop song with intimate female vocals, fingerpicked guitar, soft piano, gradual build.",
 "output": "Global Metadata: ...\nVocal Details: ...\nArrangement: ..."}
```

### Row type C — aspect-list→fluent caption (~10%, style anchor)
Take MusicCaps aspect_list → generate Music3-style structured caption via Qwen3-8B.

### Generation pipeline (local)
1. Seed pool: sample genres×BPM×keys×moods×vocal types×instrument combos from controlled vocab lists.
2. Lyrics: pull tagged lyrics from Dr3dre/Genius-song-lyrics-cleaned (normalize headers to the 9 canonical tags; drop songs >5 min of text); optionally LACLD for realistic line pacing.
3. Teacher pass: Qwen3-8B with the official music-caption-rewriter SKILL.md prompt expands seeds/briefs into structured captions (this IS the distillation source for GKD — perfect on-policy match since teacher = the model being distilled).
4. Mix A/B/C ≈ 60/30/10; target 100k–300k rows. No web text needed anywhere.

## Sources
- HF MiniMaxAI/MiniMax-Music3 model card; github.com/MiniMax-AI/MiniMax-Music3 (rewriter skill)
- docs.comfy.org/tutorials/audio/minimax/minimax-music-3 (caption 3-section spec, tag list)
- platform.minimax.io/docs/guides/music-generation (music-3.0 API payload: prompt + tagged lyrics)
- google/MusicCaps dataset page (row format verified)
- SongDescriber arXiv:2311.10057; arXiv:2410.03264 (LLM caption enrichment)
