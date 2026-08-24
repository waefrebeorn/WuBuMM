# D1 Corpus & Video-Engine Research — 2026-08-24 (Kevin-Bacon fan-out, live-verified)

Boss directive: train on the GENERATION-NEED corpus, not generic slop. Both engines
(Music3 audio + H3 video) get their own conditioning-LLM students. All datasets below
were probed LIVE from this machine (HF streaming) — not just cited.

## AUDIO (Music3 student replaces 8B Global LLM)

| Dataset | Size | Format | Status | Use |
|---|---|---|---|---|
| google/MusicCaps | 5,521 | aspect_list + caption (musician-written) | ✅ VERIFIED loaded | caption seeds → Music3 structured captions |
| theelderemo/genius-lyrics-cleaned | 3.1M | lyrics WITH [Verse]/[Chorus] tags + genre tag | ✅ VERIFIED streamed | lyric bodies (tags are Music3's native contract) |
| LP-MusicCaps-MSD | ~2.2M captions / 0.5M songs | LLM pseudo-captions from tags | ⛔ gated (needs HF auth) | scale-up path once token set |
| AudioSetCaps | 6M pairs | enriched audio captions | available (academic) | scale-up |
| d0rj/audiocaps | 57K | short sound captions | ✅ VERIFIED | SFX/ambient prompt coverage |
| JamendoMaxCaps | large | tags+imputed metadata captions | paper 2502.07461 | backup |
| SongDescriber | 1.1k human captions | small but human-quality | reference only |

**Music3 input contract (official prompting guide, verified):**
- Lyrics: section tags alone on their own line — [intro][verse][pre-chorus][chorus][bridge][solo][outro]
- Caption: exactly 3 headings in order: **Global Metadata** (bpm/key/scale/genre,
  emotional arc, imagery, production profile) → **Vocal Details** (gender+timbre ALWAYS
  explicit or "instrumental" declared; style per section; harmonies; FX) →
  **Arrangement** (timeline of entrances/exits/groove/embellishments/spatial)
- 250–450 words; no lyric quotes inside caption

## VIDEO (H3 student replaces Qwen3-VL text encoder)

| Dataset | Size | Format | Status | Use |
|---|---|---|---|---|
| wchai/Video-Detailed-Caption | large | camera_caption + short + background + main_object + detailed per clip | ✅ VERIFIED (split=VDC_captions) | maps 1:1 onto H3 prompt structure |
| TencentARC/MiraData | 475K rows | structured long captions (~318 words avg) for long-video gen | ✅ VERIFIED meta loaded | long-sequence prompts |
| VidGen-1M | 1M | rich captions avg 89 words (vs Panda's <15) | cited arXiv 2408.02629 | alternative |
| Panda-70M | 70M (text ann.) | short captions only | downloadable text ann. | weak quality; skip |

**H3 input contract (fal/RunDiffusion/Reddit guides):**
Structured natural-language brief: Style → Scene → Subject → Action/motion → Camera
(pan/zoom/dolly/static, ONE main move per shot) → Sound design. 5–15s clips; prompt
up to 7,000 chars; motion verbs matter; identify references as Image N/Video N.
Official system prompt exists in HF discussion #28 (IT2V).

## Precedent for encoder swap (video side)
Same as PixArt-Σ/Sana on the image side: T5-XXL → small encoder with learned projection
adapter retained quality. H3 uses Qwen3-VL 32B as text encoder — a distilled Qwen3-0.6B
student behind a projection head is the same maneuver. Gate: CKA ≥ 0.95 on task-relevant
subspace + end-to-end video quality delta.

## Built so far (runtime artifacts)
- `E:/WuBuMM/build/corpus/music3_gkd.jsonl` — **8,000 rows** (MusicCaps aspects →
  structured captions + Genius tagged lyrics), ChatML messages format, ≤900 tok/user turn
- `E:/WuBuMM/build/corpus/h3_gkd.jsonl` — **1,027 rows** (VDC fields → H3 structured
  prompts); VDC stream yields fewer usable rows than target — expand with MiraData next
