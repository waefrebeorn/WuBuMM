# Stage-1 aligner survey — sung-lyric forced alignment (researched 2026-11-29)

Why this file exists: the song-side word grid on "Obama Maxxing" stalls at **±0.9 s** with onset snapping
(measured: ±1.544 → ±0.906 across five variants, and **±1.021 with the separator at overlap 0.5**, i.e.
more separation did *not* help). The limit is that onsets encode boundaries, not word identity. A
singing-capable aligner is the only path to a *measured* grid.

## Candidates, in order of fit to our stack

### 1. `tuneperfect/tunestudio-aligner` — **best fit**
- "A CTC forced aligner for **sung** lyrics, plus a small head that finds where syllables start."
- Built for Tune Studio, which times lyrics to a **vocal stem** to make UltraStar karaoke charts — that is
  precisely our input (we have `vocals_c11.wav` from our own separator).
- Base: `MahmoudAshraf/mms-300m-1130-forced-aligner` (Meta MMS-300m wav2vec2), **fine-tuned on singing**.
- **Ships ONNX** (`aligner.onnx`): `logits [batch, frames, 31]` CTC pre-softmax, `hidden [batch, frames, 1024]`,
  **one frame per 20 ms (320 samples)**. Windowed: 30 s windows with 2 s context each side.
- Second head: `probs [1, frames]` = probability a **syllable starts** in that frame; the documented
  refinement is "move each aligned syllable start to a peak (≥ 0.3) within ±0.3 s, one peak per syllable".
- Why it matters to us: ONNX is not a new dependency here — `c11_sep` already interprets an ONNX graph op
  by op in C11. So this can start as an onnxruntime harness and later be slermed into a C11 module with a
  measured parity gate, which is the pattern we already trust.

### 2. `pymaster/SingAlign` — strong, heavier
- Unified forced-alignment toolkit for singing voice; checkpoints are small (**HubertFA English fullweak v2
  54.1 MB**, SHA256 `878de089…`, plus a 9.9 MB breath head).
- Reports VER20/VER50 (vlabeler edit ratio at 20/50 ms tolerance) — the exact metric family we should copy
  for our own gate.
- Torch-based, so it costs a new runtime path (we already have torch in `.venv_wubumm`).

### 3. `Qwen/Qwen3-ForcedAligner-0.6B` — aligner, speech-tuned
- Aligns text–speech over **up to 5 minutes**, 11 languages, word/char timestamps. Its singing numbers are
  ASR (WER) benchmarks, not alignment accuracy, so it is a fallback rather than the pick. 0.6B on 8 GB
  is fine, but it does not claim the sung-lyric case.

### 4. `nguyenvulebinh/lyric-alignment` — methodology worth stealing, not the model
- Vietnamese, wav2vec2 + **CTC-segmentation**, then a real trick we should adopt: after segmentation,
  **each word's end is set to the next word's start** (consecutive words are consecutive), short words get
  ±20–40 ms padding, and everything shifts by a constant 120 ms. That post-processing is model-independent
  and is already half-implemented in `tools/slerm_snap.py`.

## Decision
Start with **tunestudio-aligner's ONNX** on `vocals_c11.wav` (24 kHz → 16 kHz), because:
- its training domain is sung lyrics against a vocal stem, not speech;
- ONNX keeps open the path to a C11 slerm with a parity gate, using machinery we already have;
- 20 ms frames match the grid our other tools use.

Gate for accepting its grid: per-word start times must give a placed-word duration spread well under the
±0.9 s we get from onsets, and the head must reproduce whisper's measured 13.92–20.44 s for the first line.

## Post-processing to carry over regardless of model
1. word.end = next word.start (consecutive), short words padded ±30 ms;
2. snap each aligned start to the nearest syllable-onset peak within ±0.3 s, one peak per syllable, in order;
3. never report the result as `[confirmed]` until it agrees with the whisper-confident head within 250 ms.
