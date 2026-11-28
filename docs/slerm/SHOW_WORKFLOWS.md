# Show workflows — what the official catalog says a "show" actually needs

Measured 2026-11-28 by pulling the live catalog, not a stale snapshot.

- **789 templates** in `Comfy-Org/workflow_templates` across 12 categories.
- **323** touch motion/audio (video, i2v, t2v, s2v, talk, lipsync, animate, sfx, voice).
- **182 of those are hosted API** (`api_*`: Kling, PixVerse, VEED, HeyGen, Seedance, LTX-API,
  MiniMax-API). Different product, no weights, not portable.
- **141 are locally runnable** and name real weight files. Those are the only ones this box can
  execute.

Our earlier 80-template snapshot was a partial view: it contains exactly **one** local video
template (`video_fasth3_ominiref_r2v`) and pushes the entire talking-head surface to hosted APIs.
The live index has the local versions.

## The universal dependencies (ranked by how many workflows need them)

| file | workflows | what it is |
|---|---|---|
| `umt5_xxl_fp8_e4m3fn_scaled.safetensors` | **39** | Wan text encoder |
| `wan_2.1_vae.safetensors` | **31** | Wan VAE |
| `clip_vision_h.safetensors` | **18** | CLIP vision (animate / motion / i2v) |
| `ltx-av-step-1751000_vocoder_24K.safetensors` | **17** | LTX audio vocoder |
| `lightx2v_I2V_14B_480p_cfg_step_distill_rank64_bf16` | **16** | I2V 4-step distill LoRA |
| `gemma_3_12B_it_fp4_mixed.safetensors` | **15** | LTX text encoder |
| `wan2.1_vace_14B_fp16.safetensors` | 8 | VACE control |
| `ace_1.5_vae` + `qwen_0.6b_ace15` | 6 | ACE-Step music |

Anything that needs `umt5` and `wan_2.1_vae` cannot run until those two exist. That is why they are
the first download, ahead of any 14B transformer.

## The three real talking-head / character paths

1. **InfiniteTalk** (`video_wan2_1_infinitetalk`, `templates-wan2_1_infinitetalk_music`)
   - `wan2.1_infiniteTalk_single_fp16` (4.77 GB) + Wan 2.1 I2V 14B + `wan_2.1_vae` + `umt5` +
     `clip_vision_h` + I2V distill LoRA + `wav2vec2` audio encoder.
   - Cheapest talking head: 4.77 GB on top of the universal core.
2. **Wan 2.2 S2V** (`video_wan2_2_14B_s2v`) — speech directly to video.
   - `wan2.2_s2v_14B_fp8_scaled` **15.27 GB** + `umt5` + `wan_2.1_vae` + `wav2vec2_large_english`
     (0.59 GB) + t2v 4-step Lightning LoRA.
3. **Wan 2.2 Animate 14B** (`template_purz_wan22_animate_auto_*`) — character replacement / full
   scene animation.
   - `Wan2_2-Animate-14B_fp8_e4m3fn_scaled_KJ` + `WanAnimate_relight_lora_fp16` +
     `sam2.1_hiera_base_plus` + `vitpose-l-wholebody.onnx` + `clip_vision_h` + `umt5` + `wan_2.1_vae`.

All three are 14B-class. On 8 GB VRAM they are offline-render tools with block offload, not live
tools — which is fine for producing episodes, not for streaming them.

## What is genuinely cloud-only (do not chase)

Kling 4.0, PixVerse V6, VEED (Fabric/Lipsync/Clean audio), HeyGen (voice clone), Seedance 2.5,
Dreamina, Grok Imagine, Gemini Flash Image, Ideogram Vector, Bria product/try-on, Meshy T2.5,
Mirelo SFX, Clarity Crystal upscale, FLUX 3 Max. That is 182 of 323 motion templates. No weights
exist to port; they are API wrappers.

## Already owned (so do not re-download)

The H3 video stack is complete on this box, and the gap list initially looked like it was missing:

- `MiniMax-H3-FL2VA-fp16` 37.54 GB, `-pruned_rank8_int8_convrot` 19.61 GB,
  `Turbo-MERGED` 19.61 GB, `Turbo-v4-600EMA-MERGED` 19.61 GB
- video VAE fp16 4.85 GB, fp8mix 2.60 GB, audio VAE fp32 (parity-verified to cos 1.0)
- text encoder `qwen3vl_32b_minimax_h3_nvfp4_awq` 14.61 GB and `qwen3vl-32B-...-Q4_K_M.gguf` 13.58 GB
- turbo LoRAs: 4-step v0.1/v1.0/v1.3, alpha16/alpha128, Acc-8Step FL2VA + Ref2VA, flashgen 4-step

The apparent "missing" `minimax_h3_audio_vae_fp32` is on disk as
`MiniMax-H3-audio_vae_fp32.safetensors` — a spelling difference, not a gap. Any future gap analysis
must fuzzy-match names before spending bandwidth.

## Acquired for the show pipeline (13.73 GB, `docs/slerm/data/show_manifest.json`)

`umt5_xxl_fp8` 6.27 · `clip_vision_h` 1.18 · `wan2.1_infiniteTalk_single` 4.77 ·
`lightx2v_I2V distill` 0.69 · `wav2vec2_large_english` 0.59 · `wan_2.1_vae` 0.24

That set makes the InfiniteTalk talking-head workflow runnable and supplies the two files that 39 and
31 workflows respectively require.

## Fast weights (`docs/slerm/data/fast_manifest.json`)

Chosen by download count, not by guess:

- `lightx2v/Minimax-h3-Turbo` — 1.83M downloads; 29 steps → **8 steps**, 4-step to v1.3
- `drbaph/MiniMax-H3-Turbo-Lora-ComfyUI` — 250k; `taomate` **3-step**, `dmd` 8-step pruned
- `lightx2v/Qwen-Image-2.1-Lightning` — 60 MB LoRA
- MOSS control LoRAs (pose/depth/scribble) 270 MB each, Apache-2.0
- `NoiseToNova/Flux-3-Klein-turbo` 656 MB

**Negative result worth keeping:** `Wan2.2-Lightning`'s README lists `Wan2.2-TI2V-5B-4steps` as
unreleased. The Lightning LoRAs are A14B-only. Our 5B model therefore has no 4-step LoRA, and the
8 GB fast video path stays H3 + turbo LoRA.
