# Conditioning-LLM Corpus Survey — Music3 (audio) & H3 (video)
Date: 2026-08-24. Goal: corpora to GKD-distill Qwen3-8B → 0.6B conditioning students for MiniMax Music3 and MiniMax H3.

---

## MISSION A — Audio/music caption & lyric corpora (ranked for conditioning-training)

| Rank | Dataset | Size | License | Format / row example | Link | Music3 mapping |
|---|---|---|---|---|---|---|
| 1 | **LP-MusicCaps-MSD** | 0.5M audio / 2.2M captions (LLM tag→caption); also MTT 22k/88k, MC 6k/22k | gated on HF (research; CC-BY-NC-ish per MSD tags — check card) | `{yt_id/msd_id, caption (4 styles per task instruction), tags}` e.g. tags `["pop","energetic","synth"]` → caption "An energetic pop track with driving synthesizers and a steady four-on-the-floor beat." | hf.co/datasets/seungheondoh/LP-MusicCaps-MSD | Tags → Global Metadata + Arrangement fields; captions → free-text Global Description. Largest volume by far; pseudo-caption noise is acceptable for GKD student distillation. |
| 2 | **google/MusicCaps** | 5,521 rows (546k YouTube audio not redistributable) | CC-BY-SA-4.0 (captions) | `{ytid, start_s, end_s, caption, aspect_list, author_id, is_auditable}` e.g. caption "A male vocalist sings melodically over clean electric guitar..." | hf.co/datasets/google/MusicCaps | Highest-quality human captions; aspect_list maps cleanly to Genre/Mood/Instrument slots. Already your base — pair with LP-MC for scale. |
| 3 | **MTG-Jamendo** (metadata/tags) | 55,609 tracks, 195 tags (87 genre/40 instrument/56 mood-theme), full audio CC | metadata **CC-BY-NC-SA-4.0**; audio individual CC | TSV: `path\tduration\ttags` e.g. `56/1376256.mp3 166.0 genre---downtempo mood/theme---commercial instrument---piano` | mtg.github.io/mtg-jamendo-dataset ; zenodo.org/records/3826813 | Best tag taxonomy for structured slots (explicit genre/instrument/mood categories = your schema). Tag-to-caption via LLM gives you a second LP-MusicCaps-style corpus you own. |
| 4 | **Song Describer (SDD)** | 1,106 human captions / 706 tracks (+ MTG-Jamendo tags joinable) | annotations CC-BY-SA-4.0; audio CC | `{track_id, caption, valid_subset}` e.g. "A nice backbeat punctuates this upbeat, danceable track... A breakdown follows with piano." | zenodo.org/records/10072001 ; github.com/mulab-mir/song-describer-dataset | Small but gold: use as eval set for the distilled student (authors discourage training use). |
| 5 | **AudioCaps** | ~51k captions / 46k clips (10s AudioSet segments) | CC-BY-4.0 (captions); audio via YouTube IDs | `{audiocap_id, yt_id, start, end, caption(s)}` e.g. "soft acoustic guitar with light percussion" | github.com/crux82/audiocaps ; HF mirrors | General-sound, not music-only, but adds vocal/sfx vocabulary useful for Vocal Details + SFX slots in Music3 prompts. |
| 6 | **Suno/Udio prompt corpus** (mister-magpie/aims_prompts + Kukedlc/suno-ai-music-dataset + SONICS 97k) | 101,953 AI songs; 41k with prompts; ~17k cleaned prompts w/ lyrics+tags | scraped public pages — research-gray; no explicit license | JSON per song: `{prompt, gpt_description_prompt, tags, lyrics}` e.g. style `"modern country, introspective, melodic, bittersweet"` + tagged `[Verse]/[Chorus]` lyrics | github.com/mister-magpie/aims_prompts ; hf.co/datasets/Kukedlc/suno-ai-music-dataset | Closest match to real user prompting style and Suno-style bracket-tagged lyrics — exactly your Music3 lyric format. Highest stylistic alignment; lowest licensing certainty. |
| 7 | **MSD (Million Song Dataset) core** | 1M tracks metadata; Echo Nest fields | code Apache-2.0, data terms allow research | HDF5/JSON per song: artist, title, tempo, loudness, key/time-signature, danceability, similar artists, Echo Nest tags | millionsongdataset.com | Dense numeric/tempo/key fields → perfect for Music3 Global Metadata slot (BPM, key, time signature) which caption datasets lack. Combine with #1/#3 by ID overlap. |
| 8 | **musiXmatch MSD lyrics** | aligned lyrics for 237,662 MSD tracks | research-only EULA (Musixmatch) | bag-of-words + raw text matched by MSD track ID | millionsongdataset.com/musixmatch | Tagged-lyrics source at scale, license-cleaner than scraping Genius. |
| 9 | **Lyrics-MIDI-Dataset / Genius mirrors** (Dr3dre/Genius-song-lyrics-cleaned 5M+) | 5M+ songs | gray (scrapes of Genius ToS) | CSV: title, artist, year, genre, plain-text lyrics | hf.co/datasets/asigalov61/Lyrics-MIDI-Dataset ; Dr3dre/Genius-song-lyrics-cleaned | Volume for lyric modeling; you already use Genius — these are pre-cleaned variants. |
| 10 | **FMA metadata** | 106,574 tracks, 161 tags, rich CSV (genre, date, listens) | metadata CC-BY-NC; audio CC | `tracks.csv`: id, album, artist, genres(list), duration, bit_rate, date_created | github.com/mdeff/fma | Backup tag source; weaker taxonomy than MTG-Jamendo. |
| 11 | MagnaTagATune / GTZAN / MTAT | 25k / 800 / 27k clips | research-only | clip→tag lists | standard MIR repos | Legacy; only marginal over MTG-Jamendo. |

**Recommended mix:** LP-MusicCaps-MSD (scale) + MusicCaps (quality) + LLM-generated captions from MTG-Jamendo+MSD tags (structured coverage incl. BPM/key) + aims_prompts/Suno (user-prompt style + bracket lyrics). SDD as held-out eval.

---

## MISSION B — Video prompt/caption corpora (H3 conditioning)

**H3 facts found:** H3's text conditioner is **Qwen3-VL-32B truncated to ~50 layers**, used purely as a prompt→conditioning-tensor encoder (no image needed for T2V path). Community has already swapped it for Qwen3-VL-4B/8B with projection-layer retraining ("ClipProj", ComfyUI GGUF encoders exist), confirming the encoder is swappable — so a 0.6B GKD student mimicking Qwen3-VL hidden states is the same move as PixArt/Sana.

| Rank | Dataset | Size | License/status | Format | Link |
|---|---|---|---|---|---|
| 1 | **MiraData** | 10.6K long videos (~72s avg) + **GPT-4V structured captions avg 318 words** (subject/scene/motion/camera dims) | research release (meta files on HF/GDrive; videos self-download from stock sources) | json meta + dense_caption + short_caption per clip | github.com/mira-space/MiraData ; hf.co/datasets/TencentARC/MiraData |
| 2 | **Panda-70M** | 70M clips, multiple teacher captions (best subset 30M high-quality) | research, non-commercial (download portal) | video_id + 5 caption types (caption, semantic, summarizing...) | snap-research.github.io/Panda-70M |
| 3 | **VidGen-1M** | 1.08M clips, LLM-refined captions avg **89 words** | research (CC-BY-NC style; check card) | video + coarse/fine captions, quality scores | arxiv 2408.02629 |
| 4 | **OpenVid-1M** | 1M high-aesthetic HD clips + detailed captions (+ OpenVidHD 40M) | CC-BY-NC-4.0 | video + caption csv | NJU research page / HF |
| 5 | **InternVid** | 7M clips / ~200M clip-text pairs | research | vid + caption | github.com/OpenGVLab/InternVideo |
| 6 | **HowTo100M** | 136M instructional clips w/ ASR text | research (YouTube-derived) | clip + ASR sentence pairs | diode-group.s3.amazonaws.com/howto100m |
| 7 | **MSR-VTT / ActivityNet Captions / DiDeMo** | 200K clip-sentence pairs / 52K temporally-grounded sentences / temporal paragraphs | research benchmarks | clip ↔ sentence(s) | standard repos |
| 8 | **WebVid-10M** | ⚠️ RETIRED — taken down by Shutterstock DMCA (2022-24); no legit source | n/a | n/a | — |
| 9 | Sora/Veo-style prompt sets (community "awesome-prompts" collections, DiffusionDB-style) | thousands–tens-of-K curated prompts | mixed/unclear | txt/json prompt lists | community GitHub lists |

**H3 prompt format:** official docs are thin; practical guides show cinematic one-paragraph prompts: subject + action + camera movement + lighting + style ("One prompt, one script" — see Andrew Zhu's H3 prompt guide, xhinker.medium.com). MiraData structured captions are the best open proxy for that distribution; VidGen-1M second.

**Encoder-swap precedent (yes, viable):**
- *Scaling Down Text Encoders of Text-to-Image Diffusion Models* (CVPR 2025, arXiv 2503.19897): T5-XXL → distilled T5-base (50× smaller) with comparable FID/CLIP-score.
- PixArt-α/δ originally trained with T5 swap-in; Sana ships Gemini-based tiny encoders; SD3.x shipped small CLIP variants.
- Directly relevant: community **ClipProj-MiniMax-H3** already replaces H3's 32B with Qwen3-VL-4B/8B + learned projection (hf.co/NicoLab28/ClipProj-MiniMax-H3). Your 0.6B GKD student should be trained to regress Qwen3-VL-32B(50L) last-hidden-state embeddings over MiraData+VidGen+OpenVid captions, with KL/GKD on the caption LM task as auxiliary loss.

## Issues
- WebVid dead; Panda-70M non-commercial; Suno/Udio corpora legally gray (fine for internal distillation research, don't redistribute).
- No official published H3 prompt-format spec or demo-caption dataset exists — format inferred from guides + community repos.
