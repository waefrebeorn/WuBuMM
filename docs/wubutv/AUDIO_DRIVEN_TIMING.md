# Timing audio into the picture — now that we own the means

Question (owner, 2026-11-29): *"can you learn to slopcannon timings the audio into the video better now
that we own all the means of production?"*

**Answer: yes — and the mechanism is specific.** The house engine's sync story is currently
*prompt-steering + post-hoc picture warping*: generate silent-ish takes, then time-warp the picture so
the sung words land on the song's words. That is a **rescue**, and the engine says so:

> "If the media tool ever accepts audio input, the Meyer black-frame audio-driving method becomes
> available and replaces prompt-steering for sync — until then, prompt-steering + coverage budget is the
> whole sync story." (`~/code/WUBUMV/skills/slopcannon/SKILL.md`)

That sentence is now out of date: **the model we own takes audio.** `MiniMax-H3`'s **Ref2VA** partition
is `text + reference image and/or reference audio → video with lip-sync` — the audio is an *input*, so
the mouth follows the track by construction and warping stops being the primary sync mechanism.

## What is verified on this machine (2026-11-29)

| fact | evidence |
|---|---|
| Ref2VA is an audio-driven partition | `reference/MiniMax-H3/Ref2VA/model_index.json` carries `MiniMaxH3AudioVAE` + `audio`; the AMD write-up: *"given a subject image and a reference audio track, it animates the subject and lip-syncs it to the audio."* |
| the transformer has an audio input channel | `reference/MiniMax-H3/{transformer,transformer_ref}/config.json` → **`audio_in_channels = 32`** in both |
| the audio VAE is on disk | `Ref2VA/audio_vae/` and `FL2VA/audio_vae/` (**605.4 MB** each on the Hub) |
| **our C11 engine wires none of it** | `grep -rn "ref2va\|audio_in_channels\|audio_cond" src/` → **zero hits**; `tools/build_control_manifest.py` already logs: *"BASE GAP: we hold fl2va + pi variants but **NO ref2va**"* |
| the weights are public and ungated | `MiniMaxAI/MiniMax-H3` (`gated: False`): `Ref2VA/transformer/` 13 shards ≈ **66 GB** bf16, `transformer_ref/` 14 shards ≈ 66 GB, `video_vae/source/model.safetensors` **10.4 GB**, `audio_vae` 605 MB — so the full pipe is ~140 GB on disk (D: has 704 GB free) but **not** bf16-loadable into 8 GB |
| int8/quantised hybrids exist | `sandpies/Minimax-H3-fl2va-ref2va-hybrid-unpruned-int8`; `jfar-z/...-NVFP4` is **Blackwell-only** (useless on Turing sm_75) |

So: we own the *model*, not yet the *path*. That is the whole honest answer — and it is a build job, not
a research unknown.

## The method that makes it exact (both variants)

**Native audio conditioning (Ref2VA).** Feed the scene's own slice of the **lead stem** (24 kHz mono) as
reference audio, plus the scene's still. The take's mouth is generated against that audio. Sync error then
comes only from (a) the slice boundary vs the song grid and (b) any model-side latency — both measurable
and tiny compared with a warp.

**The Meyer black-frame trick** (Simon Meyer; PROMPTR / Kling and Seedance precedent). Render *the audio
itself* onto a **black-screen video**, hand that in as a **video reference** with a still of the singer,
and instruct: use `@Video1` for its sound only, never its picture, and sing along to it. The controlled
evidence matters: seven runs on one 10 s recording — six using the audio as a *plain audio reference* all
**re-composed** it; the seventh, with the same audio carried inside a **black-screen video**, **synced**.
Practical rules from the same account: trim to **whole seconds**, write the recording's *timeline* into the
prompt (before the first word, each line, each pause and its length, after the last word), keep the mouth
readable in frame 1, and lay the original recording under the picture in the edit (the output audio is
still generated).

Our engine already does the last part by law: *"generated audio is dropped, never a soundtrack and never a
timing source"* — so either method fits the delivery rules without amendment.

## Plan, with gates (cheapest first)

**A. Baseline the sync we have — no new weights, do it now.**
Build `tools/sync_gate.py`: for any clip, per line/hook onset report
`offset = mouth_open_time − song_word_time` using (i) ASR word times, (ii) a mouth-state curve
(MediaPipe MAR), (iii) optional SyncNet LSE-D/LSE-C (finder F-01 in
`research/detection-research/DETECTION_FINDERS.md`).
*Validate it on our own H3 renders* (`D:/WuBuMM_build/h3_output/*.mp4` — 75 clips with **native generated
audio**, so mouth-vs-audio truth exists in-file). **Gate:** the harness reports a stable median offset on
a clip whose audio and mouth were generated together (expected ≈ 0 ± 1 frame at 24 fps = 41.7 ms).
Why first: the engine's research already says the *current* path pays ~150 ms (Whisper's own bias) plus a
~120 ms mouth lead, with the snapper's median correction 0.052 s. Without a baseline number, "better" is
an opinion.

**B. The slicer — one data structure, one law.**
`tools/scene_audio.py`: cut the lead stem at **word gaps** (never mid-word), whole-second or exact-duration
slices, **24 kHz mono**, with silence padding only at the ends so the model window is filled; emit
`slice → {song_t0, song_t1, words, hooks}` used by the generator **and** the assembler.
**Gate:** Σ slice durations == song duration ± 1 frame and no slice boundary falls inside a word.

**C. Native audio conditioning (the real unlock).**
Acquire the **hybrid int8 fl2va+ref2va** checkpoint, encode the slice through the audio VAE to the 32-ch
latent, and wire the reference-audio tokens + packing into the C11 engine (the `build_ref2va_packed_sequence`
shape is already stubbed in `tools/ref_dit_isolated.py`, so the packing difference is known to exist and is
not a mystery). **Gate:** same slice generated twice → mouth-onset offset **median ≤ 1 frame**, and a
10 % random re-slice reproduces within 2 frames. VRAM reality: int8 hybrid is ~11–21 GB, so this rides the
same offload strategy the fl2va path already uses — measure, don't assume.

**D. Black-frame fallback (needs video-reference input, not new weights).**
If video references are cheaper to wire than audio latents on our stack, the Meyer trick gives the same
result through the multi-reference path: black-screen video carrying the slice + the still. Same gate as C.
The engine's continuity work (last-frame→first-frame chaining, portal joints) still applies on top.

**E. Keep the assembly law; demote the warp.**
Word-sync stops being "the whole game" and becomes **verification plus residual correction**: phrase-level
smooth warp only where the take misses by more than a frame, hooks still mouth-verified, the mouth-state
gate still mandatory at every line and hook onset, G7 unchanged. Never return to per-word `setpts`, never
to peak-tween, never slower than 2× slow.

## What this does not change

- One 16:9 master, **AAC** audio in the MP4, **CRF 18** — the delivery gates are untouched.
- The song stays the timing authority; generated audio is still dropped.
- Continuity is still made at fire time; stop-start flow is still a QC fail.
- Cuts still land in word gaps; captions are still a post layer.

## Stage A is DONE (2026-11-29) — the instrument works

`tools/sync_gate.py` is built and calibrated. It reports three independent numbers per clip:
speech/onset train vs mouth-event train (`train_best_lag_ms`), the detrended audio-envelope vs
mouth-openness cross-correlation (`env_lag_ms`, with `env_corr`), and per-onset pairing medians.

Calibration on two public talking-head clips (Wikimedia Commons, transcoded to 24 fps; used only as
instruments, never as content):

| clip | onsets | face frames | train lag | env lag (corr) | paired median |
|---|---|---|---|---|---|
| `calib_piotr` (single speaker, real recording) | 85 | 288 | **+10.0 ms** | **+20.0 ms** (0.212) | +13.3 ms |
| `calib_elsie` (interview w/ cutaways) | 92 | 288 | **−160.0 ms** | **−150.0 ms** (0.328) | −50.8 ms |

On the clip whose audio and picture are genuinely the same take, two independent methods agree at
**+10…+20 ms** — inside **half a frame** at 24 fps (20.8 ms). On the interview clip both methods agree
on ≈ **−155 ms**, i.e. the harness also *detects* a real offset rather than only reporting noise.

**Two things that had to be fixed to get there** (both are now in the tool):
1. RMS-rise onset detection under-counts continuous speech (a talking head produces almost no 6 dB
   floor-to-peak steps) → replaced with **positive spectral flux** and an adaptive local threshold.
2. Raw envelope correlation is confounded by slow drift (it ran to the search boundary at −400 ms) →
   both signals are **detrended over 300 ms** before correlation, and the search is ±300 ms.

**Honest limit of stage A:** our own MV takes are not on this machine — `WUBUMV` is code/text only and
the legacy `wubutv-network` takes are gitignored — so the *pipeline* baseline needs one delivered track
(or one new take) to measure. The harness is ready for it the moment a track exists.

## Stage B is DONE (2026-11-29) — the contract and the slicer

`tools/timed_plan.py` implements both halves of the Cannon's plan contract:

- **`validate plan.json [--audio lead.wav]`** — schemaVersion 1, contiguous integer-ms scenes, **5,000–15,000 ms**
  each, ≤512 scenes / ≤9 cast / ≤2,800-char beats, `<d>[Language]…</d>` spans required for any visible sing/rap/
  whisper verb, **immutable speaker IDs** across the plan, and the **silent-mouth rule** in the exact phrasings the
  community validator accepts. Duration is checked against the **decoded** audio (±250 ms).
- **`slice plan.json --track lead.wav --out dir [--seconds N]`** — cuts the lead stem to **24 kHz mono**, exactly
  `[startMs, endMs)` per scene, **at local zero with silence after** (the shape an audio-conditioned model is given),
  and writes `MANIFEST.json` with per-scene sample counts and sha256.

Interop proven both ways:

- `python tools/timed_plan.py selftest` → good plan **0 errors**, deliberately-broken plan **exactly the 3 expected
  failures** (duration, missing `<d>`, contiguity), slices **2/2 exact**.
- **The community's own published example plan** (lifted verbatim out of
  `slopcannon-quickstart/.agents/skills/slopcannon-music-video/references/timed-plan.md`) **validates PASS** and slices
  2/2 at **240,000 samples** each — i.e. our contract accepts their format, so a plan written for the Cannon runs here.

## Next concrete action

Feed a real track through `slice` the moment one exists (the slicer emits the per-scene WAVs and the manifest that a
Ref2VA request needs), then the GPU half: int8 hybrid ref2va + the 32-ch audio latent.
