
## Analysis chain ported to this box (2026-11-29)

Every tool needed for Stage 1 now builds and runs here, none of them on a blade:

| binary | bytes | proven on this machine |
|---|---|---|
| `c11_sep.exe` | 353,135 | full demix, 90.3 s for 59.9 s (1.51× realtime) |
| `c11_voice.exe` | 448,824 | 5,993 frames @10 ms, 6 voiced segments, 1.61 s |
| `c11_hpss.exe` | 400,776 | `harm.bin` 15,377,688 B in 0.35 s |
| `c11_superflux.exe` | 498,436 | 3 ODF grids (L 1,874 / S 3,747 frames) in 0.27 s |
| `c11_mir.exe` | 451,257 | built (not yet exercised) |

Port costs, all one-liners: `_WIN32` rusage shim in `c11_voice.c`; `json.c` lives in `c11_mir/` so
`-I../c11_mir`; `hpss.c` has its own `main`, so `c11_hpss` and `c11_mir` are built separately rather than
linked together.

With `curve.json` (f0 + voicing per 10 ms frame) and `onsets/odf_*.txt` in hand, the remaining Stage-1
work is `slerm_snap.py`: peak-pick the ODF, then distribute the known 59 words by syllable count across
the voiced spans. That is the only way to get a grid for the 20–50 s stretch whisper cannot hear.
actly 2/10/18/26/34/42/50/58 s.
   Its line grid is therefore void as a measurement, and `LYRICS.md` is now marked accordingly.
3. **Forced alignment improves but does not pass**: mean token score 0.046 (mix) → **0.102 (vocal stem)**.
   Gate is 0.30, so the grid is still `[inferred]`.
4. Whisper (base and small) recovers only the first ~7 s of sung words and then nothing until ~50 s —
   the mid-song vocal is outside its distribution. **The remaining 20–50 s needs onset/syllable snapping
   (`c11_superflux`) against the known syllable counts, not a bigger ASR model.**
planned, continuity made at fire time | external (H3 / hosted) — a *supplier*, not the engine | OUT OF SCOPE by design |
| 4 | QC | per-take gates before the cut; motion QC is a gate, not a still check; zero-word transcription is not a pass | `tools/slerm_gates.py` | TODO |
| 5 | **Sync** | **per-word time warping of the picture**; slot alignment ≠ word alignment; mouth-lie cut = G6 FAIL | `tools/slerm_warp.py` (picture PTS remap) + `c11_tsm` for the audio-side measurement | TODO — this is the engine |
| 6 | Assemble | concatenate trimmed takes in song order; song untouched; captions as a subtitle track, never burned; `~ WuBu ~` bug | `tools/slerm_assemble.py` | TODO |
| 7 | Deliver | libx264 CRF 18 yuv420p 720p24, AAC 48 kHz stereo ~192k faststart, md5 in the ledger, verified by ffprobe not by the encode command | `tools/slerm_gates.py --deliver` | TODO |

Everything in stages 5–7 is ours and is the product. Stage 3 is a commodity input; substituting it
(ComfyUI H3, hosted Hailuo, anything) never changes the engine.

## The law the code must encode

1. `song_words.json` and `take_words.json` are measurements, each with a method tag and a confidence.
2. `offset[i] = take_word[i] - song_word[i]`; pace drift = last offset − first offset per slot.
3. The warp is **piecewise per word**: the picture's PTS between two word anchors is remapped so the
   take's word lands on the song's word. The audio path is never touched — the song is the master.
4. A slot whose residual |offset| exceeds tolerance after warping is a **G6 mouth-lie cut**, not a nit.
5. Uniform per-scene warps are not sync. They are the v1 failure mode and stay dead.

## Reference implementations we already own (measured, in WUBUMV)

- `tools/c11_sep` — C11 MDX-Net vocal/instrumental separator (stem corr 0.9675 vs Demucs, RMS-VAD |dStart| 0.21 s, 840 s for a full track). **Blocker A below.**
- `tools/c11_tsm` — C11 M7 per-gap time-stretch (Driedger 2014, PV+OLA), with the alpha<0.5 BAD-WORD guard. This is the audio-side primitive; the picture warper feeds off the same anchor logic.
- `tools/c11_superflux` — onset detection (syllable/hit snapping).
- `tools/c11_mir` — beat/lyric snapping.
- `projects/MV-3/recut_work/sync_proto/` — the previous sync attempt: `retime_warps.json` (per-scene uniform warps, the superseded method), `crosscheck_sync.py`, and the validation logs. Useful as the *measurement harness* design, not as the method.

## Blockers, measured — not guessed

**A. The song side is unmeasurable until we have a vocal stem.**
`tools/forced_align.py` (wav2vec2-960h CTC, `torchaudio.functional.forced_align`) was run twice on the
Obama stem:
- full mix, unmodified: 59 words, mean token score **0.046**, first word at 14.56 s, 8/59 words above 0.10.
- 220–3800 Hz band + compression: 59 words, monotonic, first word 1.32 s, mean score **0.020**, and
  absurd durations ("we" 1.32–6.34 s, "obama" 11.58–15.00 s).

Both are Viterbi spreading tokens over a track whose emissions do not support the text. A grid with
mean score 0.02 is `[assumed]` at best and must not be called `[confirmed]`. Fix = separate the vocal.

**B. `c11_sep` did not build on this machine — FIXED 2026-11-29.** Its Makefile was blade-only
("AVX512 available (AMD EPYC 9D25) … -march=native: binary is blade-only by design"). This box is a
Ryzen 5 3600 (Zen 2, **no AVX512**), so `sep_gemm.c`'s `_mm512_*` kernels died on "target specific option
mismatch", and `setenv()` does not exist on Windows.
Fixed in-tree: `sep_gemm.c` now selects at compile time — `__AVX512F__` → 8×48 zmm kernel (blade,
unchanged), `__AVX2__ && __FMA__` → 8×16 ymm kernel with 16 accumulators (Zen 2 / Haswell+), else
scalar; macro `MR`/`NR` follow the path, tiling untouched. `sep_main.c` uses `_putenv_s` under `_WIN32`.
**Verified:** `sep_main.exe` (353,135 B) builds with zero errors and prints usage.
The ONNX model is now on disk: `D:/models/uvr/UVR-MDX-NET-Voc_FT.onnx`, 66,762,490 B,
sha256 `534b2070fcc7df514b13ef660dc8cbb328679c2374d04354a5c42bb14ecce111` — matches the publisher's
`SHA256SUMS` exactly. `extract_weights.py` now takes `--model/--out/--ref-audio` instead of Linux
constants, and produced `weights.bin` (66.7 MB) + `weights_index.json` (25 KB) in one run.
Remaining: `sep_main` loads a *compiled program* (`prog.bin` + `prog_weights.bin`), so `compile_graph.py`
must be run and its output renamed/copied into the program dir before the first separation.

**C2. Launch `sep_main.exe` in the foreground, not as a background job.** The same binary returns
exit 127 with empty output when a `terminal(background=true)` session starts it, and runs normally
(usage line, and a full 59.9 s demix) when started from a foreground call in the same shell. Cause not
identified; treat foreground as the supported path and check `ls -la` for the output wav before
believing a background run.

**C. `make` in this MSYS shell cannot create temp files** ("Cannot create temporary file in C:\WINDOWS"),
so every `make` target has to be invoked as a direct `gcc` line, or with a repaired TEMP for native
processes. Recorded here so it is not rediscovered each session.

## Order of work (each step is testable on its own)

1. **AVX2 port of `sep_gemm.c`** + Windows `setenv` shim → `sep_main` builds and runs on the 3600. Gate: stem corr vs Demucs ≥ 0.9675 on a 30 s clip, and the known-active/known-silent ratio stays > 100×.
2. **Vocal stem for the Obama track** → re-run `forced_align.py`; gate: mean token score ≥ 0.30 and no word duration > 1.5× its syllables' plausible span.
3. **`slerm_warp.py`** — per-word anchors from the two grids, piecewise PTS remap, residual table. Gate: median |offset| ≤ 0.08 s, p95 ≤ 0.20 s on a synthetic retime test (a take deliberately shifted by a known warp must come back to ≤ 0.02 s).
4. **`slerm_gates.py`** — delivery gates read from the delivered file (codac SEI crf=18, AAC 48k, faststart, md5).
5. **First end-to-end**: the 60 s Obama track through stages 1→7 with three singing takes and three B-roll slots.
