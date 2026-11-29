# THE SLERM LIST — everything WuBuMM must absorb to make the videos

_Compiled 2026-11-28. Sources: the vendored ComfyUI changelog corpus (v0.36→v0.46, 276 update
entries), the 80 official ComfyUI templates we hold locally, five parallel research passes with
citations, and a live Hugging Face probe of every candidate this list recommends
(`tools/slerm_probe.py` → **15/15 reachable**)._

**Evidence grades used below**
- ✅ PROBED — repo listed live from the Hub by us, filename and size measured
- 🟡 DOCUMENTED — stated in model card / ComfyUI docs, not independently measured here
- ❓ UNVERIFIED — claimed but we could not confirm
- 🔴 BLOCKED — licence or hardware rules it out

---

## 1. What "making the video" actually requires

Two independent research passes over 12 published recipes converged on the same invariants. These
are the requirements the engine has to satisfy — not style advice:

| # | invariant | engineering consequence |
|---|---|---|
| 1 | Delivery is 1080x1920 but **generation is 480–720p class**, then upscaled/reframed | we need an upscale stage, not a 1080p video model |
| 2 | **Audio is made first**, picture second. One narrator voice, fixed per channel | TTS is on the critical path; lip-sync recipes depend on the final track existing |
| 3 | Native audio-video models emit **3–5 s per pass** (Wan2.2-S2V 77f@16fps, InfiniteTalk 81f@25fps, LTX-2.3 97f@24fps, 8n+1) | a 22–45 s video is a **chunk-and-extend loop**, never one generation |
| 4 | Captions are **always burned into pixels**, never a soft track | libass stage is mandatory (we have ffmpeg 7.1 + libass ✅) |
| 5 | Caption granularity is **1–2 words**; timings come from ASR or TTS word timestamps | the engine needs word-level timing, not sentence-level |
| 6 | Hook lands in the **first 1–3 s**, no warm-up | assembly must be able to cut the head; script tooling already enforces this |
| 7 | Background is a muted plotless loop; motion kept low so it never fights captions | background is a *plate*, its audio always muted |
| 8 | One mix, loudness-normalised (~**-14 LUFS**), bed ducked to ~0.30 | two-pass loudnorm + sidechaincompress (recipes below, verified on this box) |
| 9 | Cost is dominated by video seconds, not text | scheduling matters more than prompt quality |

Our existing brainrot work already matches 5–8: `tools/brainrot_timeline.py` emits word-level ASS
karaoke from one timing array, enforces 1–2-word lines, a ≥22 s floor and a ≥60 % voice-coverage
dead-air check. `docs/brainrot/BRAINROT_FORMAT_2026.md` holds the format spec.

---

## 2. Tier 0 — already owned and verified (the reason this is possible)

| asset | state | proof |
|---|---|---|
| MiniMax-H3 video DiT | transformer 49/49 blocks | ✅ verified, ledger |
| H3 video VAE | decode | ✅ frames cos 0.999618 |
| **H3 audio VAE** | **encoder + decoder + composition** | ✅ **encoder 1:1 at two lengths; round trip cos 0.999999997** (L295–L298) |
| TAE decoder | raw-latent | ✅ proven |

So the *video and audio halves of H3 are ours*. The gap is **voice**, **still/plate generation**,
**upscaling**, and **assembly** — and none of those need a 60 GB model.

---

## 3. THE SLERM LIST

Ordered by "what unblocks the test soonest per GB downloaded". Sizes are measured by us.

### Tier 1 — absorb first (small, permissive, unblocks the end-to-end test)

| # | model | role | repo_id | file | size | licence | why now |
|---|---|---|---|---|---|---|---|
| 1 | **Kokoro-82M** | narrator TTS **+ word timings** | `hexgrad/Kokoro-82M` | `kokoro-v1_0.pth` | **0.305 GB** ✅ | **Apache-2.0** ✅ | 82 M params, faster than realtime on CPU, and the ONNX variant exposes per-token durations — the only option that gives captions *and* CPU speed in one package. 54 preset voices. |
| 2 | Kokoro timestamps (ONNX) | phoneme durations for captions | `onnx-community/Kokoro-82M-v1.0-ONNX-timestamped` | `onnx/model.onnx` / `model_q4.onnx` | 0.303 / **0.284 GB** ✅ | Apache-2.0 ✅ | `pred_dur` per token → map G2P phonemes to word bounds. int8 build is 0.165 GB. |
| 3 | **Real-ESRGAN x4** | per-frame upscale 480p→1080p | `ai-forever/Real-ESRGAN` | `RealESRGAN_x4.pth` | **0.062 GB** ✅ | BSD-3 (upstream) 🟡 | RRDBNet is the single most C11-portable upscaler in existence; ncnn-Vulkan binary and ONNX exports already exist. Needs the deflicker pass after. |
| 4 | **BiRefNet** | subject matte / background replacement | `ZhengPeng7/BiRefNet` | `model.safetensors` | **0.414 GB** ✅ | **MIT** ✅ | Clean alpha for cut-outs and blur-behind-subject overlays. Portable convnet. |
| 5 | **ffmpeg 7.1 + libass** | assembly, captions, ducking, loudness | — | local binary | 0 ✅ | LGPL/GPL | already installed and verified; recipes in §6 |

**Tier 1 total ≈ 1.1 GB.** That is the entire cost of closing the loop to a finished video.

### Tier 2 — quality upgrades once the loop closed

| # | model | role | repo_id | file | size | licence |
|---|---|---|---|---|---|---|
| 6 | **Kandinsky-5.0-T2V-Lite** | cheap open video path (2 B) | `kandinskylab/Kandinsky-5.0-T2V-Lite-sft-5s` | `model/kandinsky5lite_t2v_sft_5s.safetensors` | **4.259 GB** ✅ | **MIT** ✅ |
| 7 | **Wan 2.2 TI2V-5B** | best quality-per-VRAM video | `Comfy-Org/Wan-2.2` | `wan2.2_ti2v_5B_fp16.safetensors` (+`wan2.2_vae` 1.313, `umt5_xxl_fp8` 6.273) | **9.313 GB** ✅ | **Apache-2.0** ✅ |
| 8 | **MOSS-Image-SFT** | stills **and baked-in meme text** | `Comfy-Org/MOSS-Image` | `moss_image_sft_int8_convrot.safetensors` | **5.042 GB** ✅ | **Apache-2.0** ✅ |
| 9 | Stable Audio 3 small-sfx | SFX / stings / whooshes | `stabilityai/stable-audio-3-small-sfx` | `model.safetensors` + t5gemma | 2.114 + 1.102 GB ✅ | Community, <$1 M 🟡 |
| 10 | RelayVSR x4 int8 | video-native 4x upscale | `Comfy-Org/RelayVSR` | `relayvsr_x4_int8_convrot.safetensors` (+flash VAE) | **4.810 GB** ✅ | **Apache-2.0** ✅ |
| 11 | H3 latent upscaler | latent-space x2 for our own H3 | `LBH-123-AI/Minimax_h3_latent_Upscaler` | `..._3d_conv_v1_fp16.safetensors` | 0.69 GB 🟡 | ❓ |
| 12 | Sol-H3-VAE | 2.5x faster H3 video VAE decode | `Comfy-Org/MiniMax-H3` | `vae/minimax_h3_sol_vae_fp16.safetensors` | 3.6 GB 🟡 | H3 licence |
| 13 | FastH3 8-step | 8-step H3 (we already run H3) | `FastVideo/FastVideo-FastH3-Comfy` | `fastvideo_fasth3_8step_v2_pruned_int8_convrot.safetensors` | 22.1 GB 🟡 | H3 licence |
| 14 | H3 Turbo LoRAs | 4/8-step distillation | `lightx2v/Minimax-h3-Turbo` | `minimax_h3_fl2v_turbo_4step_v1.3_768p_comfyui_bf16.safetensors` | 1.96 GB 🟡 | H3 licence |

### Tier 3 — strong but heavy, wrong shape for 8 GB today

| model | repo_id | size | licence | note |
|---|---|---|---|---|
| Qwen-Image 2.1 (+Turbo) | `Comfy-Org/Qwen-Image-2.1` | 13.253 GB + **8.821 GB text encoder** ✅ | Qwen Research 🟡 | best evidenced typography after MOSS, but the 8 B TE is the VRAM wall |
| LTX-2.5 distilled | `Lightricks/LTX-2.5` (gated) / `unsloth/LTX-2.5-GGUF` | 39.1 GB bf16, 21.2 GB Q8, ~14 GB Q4 ✅ | LTX Community (<$10 M) 🟡 | native audio+video, 9:16 strong — the natural H3 rival |
| PAN 2 | `Comfy-Org/PAN2` | 26.7 GB int8 🟡 | **Apache-2.0** 🟡 | 29 B world model, 241 frames |
| Wan-Animate-2 / SCAIL-2 | `Comfy-Org/Wan-Animate-2`, `Comfy-Org/SCAIL-2` | 16.7 GB int8 🟡 | Apache-2.0 / MIT 🟡 | character animation & replacement |
| Fish Audio Drama 3 | `fishaudio/drama-3` | ~38 GB fp8 + 1.9 GB codec 🟡 | Fish, <$500 k 🟡 | best "director" TTS ([sighs] tags) — **no self-host word timings** |
| VibeVoice-1.5B | `microsoft/VibeVoice-1.5B` | 5.41 GB 🟡 | MIT (research-recommended) 🟡 | up to 90 min / 4 speakers in one pass |
| IndexTTS-2.5 | `IndexTeam/IndexTTS-2.5` | 5.49 GB 🟡 | Bilibili custom 🟡 | best emotion/pause control |

### 🔴 Never — cloud-only, cannot be slermed

Kling 4.0, Seedance 2.5, Wan 2.5/2.6/2.7/3.0, Veo 3.1, Grok Imagine Video, Pika 2.5, MAGI-2,
PixVerse v6, FLUX-3-video (API), Topaz API. The research pass confirmed no open weights exist for
any of these. 92 of the 276 changelog entries are partner nodes — they are a *different product*,
not a porting target.

---

## 4. LICENCE GATE — read before monetising

The channel monetises, so this column is a business constraint, not a footnote:

- ✅ **Safe for commercial use:** Kokoro (Apache-2.0), Wan 2.2 (Apache-2.0), Kandinsky (MIT),
  MOSS-Image (Apache-2.0), BiRefNet (MIT), Real-ESRGAN (BSD-3), RelayVSR (Apache-2.0), SCAIL-2 (MIT),
  **PixelMatte (Apache-2.0, weights included — 14.0/15.2 GB, needs offload on this card)**.
- ⚠️ **Revenue-capped:** Stable Audio 3 (<$1 M), LTX-2.5 (<$10 M), Fish Drama 3 (<$500 k).
- 🔴 **Non-commercial only:** Fibo 2.0 (CC BY-NC), MMAudio (CC BY-NC), F5-TTS (CC BY-NC),
  XTTS-v2 (CPML), Breeze TTS 2 (research/non-commercial), YuE2 (CC BY-NC), Ming-Image TE is MIT but
  check the MLLM encoder separately.
- 🟥 **MiniMax H3 Community Licence excludes EU, UK, South Korea and the USA** for commercial use
  without a formal licence application. This machine is in the US. H3 is fine for private
  development and research; **before a monetised upload, either apply for the licence or ship the
  Apache/MIT path (Wan 2.2 + Kokoro + MOSS) instead.** Flagging this now rather than after a
  channel strike.

---

## 5. The workflows to implement (not to copy)

12 published recipes were catalogued. Reduced to the graph shapes WuBuMM must support:

| shape | what it needs | models |
|---|---|---|
| **A. story → stills → I2V → TTS → assemble** | image model, I2V, TTS, ffmpeg | MOSS-Image-SFT + Wan2.2-I2V / H3 + Kokoro |
| **B. audio-driven talking shot** | S2V/InfiniteTalk-class lip sync, chunked | Wan2.2-S2V 14B, or H3 + audio ref |
| **C. image + voice + script 口播** | TTS clone + lip sync, ≤8 GB | IndexTTS2 + Wan2.1 + InfiniteTalk (reference recipe at 480×480, fp8 + BlockSwap) |
| **D. pure assembly (no diffusion)** | ASR word timings + captions + muted loop | whisper.cpp/whisperx + libass — **this is the fastest path to a finished video** |
| **E. native audio-video one-pass** | LTX-2.5 / H3 with audio | LTX-2.5 distilled, H3 FL2VA |

Shape **D** is the important discovery: several successful "brainrot generators" use **no diffusion
at all** — story text + TTS + a muted gameplay loop + burned captions. We have every piece of that
today except TTS. That is why Tier 1 is 1.1 GB.

---

## 6. Assembly recipes (verified on this box, ffmpeg 7.1, libass present)

```bash
# 1080x1920 cover crop, 30 fps
ffmpeg -y -i in.mp4 -vf "scale=1080:1920:force_original_aspect_ratio=increase:flags=lanczos,crop=1080:1920,setsar=1,fps=30" \
  -c:v libx264 -preset slow -crf 18 -maxrate 12M -bufsize 24M -pix_fmt yuv420p -an plate.mp4

# burn word-level ASS captions (escape the drive colon!)
ffmpeg -y -i mix.mov -vf "ass=caps.ass:fontsdir='C\:/Windows/Fonts'" \
  -c:v libx264 -preset slow -crf 18 -maxrate 12M -bufsize 24M -pix_fmt yuv420p -c:a copy out.mp4

# duck the gameplay bed under the VO (~6 dB measured), then mix
ffmpeg -y -i game.mp4 -i vo.wav -filter_complex \
 "[0:a]volume=0.35[bg];[1:a]asplit=2[vo][sc];[bg][sc]sidechaincompress=threshold=0.03:ratio=6:attack=8:release=300:level_sc=1.5[duck];[vo][duck]amix=inputs=2:duration=first:normalize=0[a]" \
 -map "[a]" -c:a pcm_s16le mix.wav

# loudness: measure (JSON only appears at info level — do NOT use -v error), then apply
ffmpeg -hide_banner -nostats -i mix.mov -vn -af "loudnorm=I=-14:TP=-1.5:LRA=11:print_format=json" -f null -
ffmpeg -y -i mix.mov -af "loudnorm=I=-14:TP=-1.5:LRA=11:measured_I=...:measured_TP=...:measured_LRA=...:measured_thresh=...:offset=...:linear=true" \
  -c:v copy -c:a aac -b:a 192k -ar 48000 -movflags +faststart final.mp4
```

Caption spec that renders correctly at 1080x1920 (measured, not guessed): PlayResX 1080 / PlayResY
1920, Montserrat Black or Arial Black, **fontsize = min(200, 1800 / n_chars)** (the widely copied
"100 px" preset is ~5 % of frame height and visibly too small), outline 14, shadow 3, one event per
1–2 words with `{\kNN}` karaoke, `\pos(540,1250)`, pop-in `{\fad(40,0)\fscx105\fscy105\t(0,90,\fscx100\fscy100)}`.
Our `tools/brainrot_timeline.py` already emits exactly this shape.

---

## 7. Build order to pass the test

1. **Kokoro in C11** (0.3 GB, Apache) — forward pass for the 82 M StyleTTS2-family model + G2P,
   emitting `pred_dur` so captions come from the model instead of an ASR round-trip.
2. **Shape D end-to-end**: script → Kokoro WAV → our ASS emitter → ffmpeg over a muted loop.
   *No diffusion.* This produces a real, publishable 1080x1920 video with what we have.
3. **Plate/still generation**: MOSS-Image-SFT int8 (5.0 GB, Apache) for frames and baked-in text.
4. **Video motion**: H3 (owned) for hero shots; Wan 2.2 TI2V-5B (Apache) as the 8 GB safety net;
   chunk-and-extend to reach 22–45 s.
5. **Upscale/finish**: Real-ESRGAN x4 → deflicker; RelayVSR once a clip needs video-native quality.
6. **Only then** reach for LTX-2.5 / Qwen-Image 2.1 / PAN 2.

## 8. Open questions left honestly open

- ~~No audience-facing "wubutv" style list exists online~~ **RESOLVED 2026-11-28:** the
  format lanes now have a real, link-checked reference list — `docs/wubutv/LINKS_AND_SAUCE.md`
  (SLOPCANNON / brainrot / fruit soap opera / forehead-numbers, 20/20 URLs HTTP 200 on
  2026-11-28) plus `docs/wubutv/GAP_REGISTER.md` for what each lane still needs. The format
  guidance in *this* file remains our own research, not a copied spec — the new list is
  reference and sauce, not a template to clone.
- Word-level timings from Kokoro need G2P→word mapping; not yet measured end-to-end.
- MOSS-Image's bbox layout prompts look like the right API for meme captions — needs a real test.
- RelayVSR/Real-ESRGAN VRAM on this exact card is 🟡, not measured.

_Sources: 80 official templates + 276 changelog entries (local corpus, `docs/slerm/data/`);
citations per row in the five research transcripts under
`AppData/Local/hermes/profiles/wubudesk/cache/delegation/live/deleg_58cff8d1/`; live Hub probe
`tools/slerm_probe.py` → `build/slerm_probe.json`._
