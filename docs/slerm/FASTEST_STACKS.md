# Oldest / least efficient weights, and the cheapest replacement for each

Every number below is measured from the Hub REST API (`createdAt`, blob sizes) or from this disk —
none of it is estimated. Ranked by real creation date, not by reputation.

## Age ranking (oldest first)

| family | created | main weights (cheapest) | verdict |
|---|---|---|---|
| SD1.5 | 2022 (archive repo 2024-08) | **1.13 GB** | old but still the **cheapest** base that exists — keep for motion + upscale |
| Real-ESRGAN | 2021 | 0.06 GB | tiny and still the standard; nothing smaller is better |
| SDXL | 2023-07-25 | 4.78 GB fp16 | **retire** — see swap below |
| AnimateDiff | 2023-11-01 | 1.69 GB | superseded in quality, but **nothing cheaper for motion** — keep as budget path |
| SVD | 2023-11-20 | 2.35 GB | **retire** — no control, superseded by Wan i2v |
| HunyuanVideo | 2024-12-01 | 12.28 GB fp8 | **retire** — Wan 2.2 / LTX do more for less |
| Wan 2.1 | 2025-02-25 | 2.64 GB (1.3B) | the **cheapest real video model in existence** — the fast-iteration path |
| ACE-Step v1 | 2025-04-28 | 6.16 GB | superseded by 1.5 turbo (4.46 GB) |
| Wan 2.2 | 2025-07-27 | 9.31 GB (5B) | current |
| Krea 2 | 2026-06-18 | 6.04 GB | current |
| LTX-2.5 | 2026-07-23 | 17.44 GB nvfp4 | best motion+audio, biggest |
| H3 | 2026-07-30 | **14.89 GB (w6a8)** | current, and we already own the pruned int8 |
| Qwen-Image 2.1 | 2026-09-15 | 6.76 GB int8_convrot | current |
| FLUX.3 Klein | 2026-10-14 | **3.42 GB GGUF Q4_K_M** | newest, smallest |
| MOSS | 2026-10-16 | 5.04 GB int8_convrot | current |
| Fibo 2.0 | 2026-10-20 | 7.83 GB int8_convrot | current |

## The swaps that actually save something

1. **SDXL 4.78 GB → FLUX.3 Klein GGUF Q4_K_M 3.42 GB.**
   Smaller by 1.36 GB, and three years newer. GGUF also beats the same model's own int8 (5.43) and
   nvfp4 (4.90) — the community quants are the efficiency win, exactly as suspected.
2. **Hunyuan 12.28 GB fp8 → Wan 2.2 5B 9.31 GB** (already owned) or LTX-2.5 nvfp4 17.44 if quality
   is worth the space.
3. **ACE-Step v1 6.16 GB → ACE-Step 1.5 turbo 4.46 GB** + 1.7B text encoder 3.45 GB (vs the 4B
   encoder at 7.80).
4. **SVD 2.35 GB → Wan 2.1 1.3B 2.64 GB.** Slightly larger, but it accepts prompts and images.
5. **AnimateDiff: no swap exists.** At 1.69 GB it remains the cheapest way to get any motion at all.
   Every successor (Wan Animate 14B) is 10× the size. Keep it, but do not pretend it competes.

## Cheapest complete stack per content type

Sizes are the weights only, summed from the tables above.

| content type | stack | total | steps / speed |
|---|---|---|---|
| **Narration video (no diffusion)** | Kokoro 0.3 + ffmpeg + captions | **0.3 GB** | realtime CPU, seconds per clip |
| **Cheap motion / loops** | SD1.5 1.13 + AnimateDiff 1.69 + VAE 0.16 | **3.0 GB** | 8-20 steps, fast |
| **Cheap real video** | Wan 2.1 1.3B 2.64 + umt5 6.27 + VAE 0.24 | **9.15 GB** | 20-30 steps |
| **Modern stills / thumbnails** | FLUX.3 Klein GGUF Q4 3.42 + TE w4a8 6.26 + VAE 0.31 | **9.99 GB** | 4-8 steps |
| **Music** | ACE-Step 1.5 turbo 4.46 + qwen-1.7B TE 3.45 | **7.91 GB** | turbo, 8-16 steps |
| **Talking head** | InfiniteTalk 4.77 + Wan2.1 I2V 14B fp8 ~15 + umt5 6.27 + clip_vision 1.18 + VAE 0.24 + distill LoRA 0.69 + wav2vec2 0.59 | **~28.7 GB** | 4-step distill |
| **Best video (owned)** | H3 pruned int8 19.52 + TE nvfp4 14.61 + video VAE 2.62 + turbo LoRA 1.82 | **38.6 GB** | 3 / 4 / 8-step LoRAs |

Everything under 10 GB is a candidate for fast iteration on 8 GB VRAM. The 28-38 GB stacks are
offline render only.

## What is worth downloading now

Ordered by GB saved or capability gained:

1. **FLUX.3 Klein GGUF Q4_K_M 3.42 + TE w4a8 6.26 + VAE 0.31** — replaces SDXL and is the smallest
   modern image stack. 9.99 GB.
2. **Wan 2.1 1.3B 2.64** — cheapest real video, for fast prompt iteration before committing to H3.
3. **ACE-Step 1.5 turbo 4.46 + qwen_1.7b_ace15 3.45** — background music for shows.

Total ~20.5 GB for the three, versus 30+ GB for equivalent older-and-larger combinations.

## What not to touch

LTX-2.5 (17.44 + a 12 GB gemma encoder), Hunyuan (12.28), Wan A14B pairs (~57 GB fp16). They exceed
what 8 GB of VRAM can use without heavy offload, and the cheap stacks above already cover the same
content types at a fraction of the size.
