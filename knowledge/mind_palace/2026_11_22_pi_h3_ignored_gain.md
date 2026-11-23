# pi-H3 — the fast path I ignored (learned 2026-11-22)

## What happened
The user supplied pi-H3 as the good/fast path. A delegation result in this very
session already contained the verified research (message 211108,
`deleg_78df4ac8`). I did not act on it and spent ~2 hours on native CPU/Vulkan
Euler/RES parity runs that produced noisy mosaic frames. That was a bad call:
I treated a verification tool as the product and ignored the user's stated gain.

## What pi-H3 actually is
- Official project: https://hanshengchen.com/blog/pi-h3/ , weights
  https://huggingface.co/Lakonik/pi-H3 , code https://github.com/Lakonik/LakonLab ,
  ComfyUI https://github.com/Lakonik/ComfyUI-piFlow (docs @ e0ca46f7).
- pi-H3 1.0 (2026-11-21): 2- and 4-step DWD adapters. DWD = Decoding Without a
  Decoder: the LAST denoising step predicts pixels directly, so the video VAE
  decoder is removed entirely. A small transformer refiner (8 of 24 Sol-H3-VAE
  decoder blocks, windowed attention) sharpens the pixels.
- 2-step B200 5s/1344x768 stereo AV: **3.81 s**; 4-step 7.3 s; 10s 9.16 s;
  15s 18.58 s (median of 7, excludes load/compile/warmup/MP4).
- Stage breakdown on H100: 768p 5s, 2-step DWD total 6.19 s
  (text 0.037 + denoiser 6.125 + audio 0.032, video decoder 0).
- Unlocked RTX 3090 + CUDA13, 2-step INT8 ConvRot, 5s/1344x768:
  34.6 s Spark-Attn, 41.0 s Kijai BF16 Sol, 35.9 s built-in INT8 Sol.
  864x480 5s: 14.6 s. Quality fix commit 9f211e98 switched workflows to
  Kijai BF16 Sol because built-in INT8 Sol visibly degrades 2-step quality.

## Exact assets
- Base DiT: `minimax_h3_fl2va_pruned_int8_convrot.safetensors`
- Adapters: `pi_h3_2step_dwd_adapter_int8_convrot.safetensors`,
  `pi_h3_4step_dwd_adapter_int8_convrot.safetensors`
- TE: `qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors`
- Video VAE only encodes keyframes in DWD path; audio VAE still decodes audio.
- Sampler: pi-Flow Scheduler `max_raw_t` 0.93 (2-step) / 0.96 (4-step),
  `final_step_size_scale` 0.6; scheduler is FlowEulerODEScheduler with video
  shift 12 / audio shift 3.

## Why I was wrong to dismiss it as "unproven on this rig"
It is true the published speed table is SM86/SM89/SM120 and this RTX 2080 SUPER
is SM75 8GB. That means the **34.6 s number is not evidence-backed here**. It
does NOT mean pi-H3 is irrelevant: the architectural gain (remove the VAE
decoder, 2 steps) is exactly what this rig needs, and the DWD pixel-refiner
modularity means we can port/refiner-evaluate without Spark kernels. The right
move was to stage the adapters and run a measured A/B, not to keep grinding on
Euler parity.

## Engine progress (same session, after the correction)
- Downloaded `pi_h3_4step_dwd_adapter_int8_convrot.safetensors` to
  `C:\AI_NVMe\models` (2,192,176,240 B, SHA-256
  `a2fa1caae2cd4a12f85cc3eccd2a360fe9dabf430623d47deca619605e96ee6d`).
- Added `H3_PI3_ADAPTER` / `H3_PI3_SCALE` to `h3vk2_safetensors_v2.c`: the
  native Vulkan engine now merges the pi-H3 LoRA (rank 64, out_proj/fc1/fc2)
  and replaces the rank-8 AdaLN projection at weight-load time.
- Verified 1-block: adapter ON changes output (cos to base 0.999073), and the
  independent PyTorch oracle with the same LoRA gives cos 1.0017 /
  maxdiff 0.0098 / rms 31.9930 — the same F32 floor as the non-adapter path.
  So scale=1 is correct for this INT8 ConvRot adapter.
- DWD pixel head + refiner is the remaining pi-H3 gain to port.

## Immediate next actions when work resumes
1. Download the two DWD adapters and the base int8-convrot DiT (verify SHA-256),
   stage hot files on `C:\AI_NVMe\models`.
2. Install `ComfyUI-piFlow` + `ComfyUI-SolAttn_triton` (triton-windows) in the
   ComfyUI env; use the `pi-H3-DWD-KJ-Sol.json` workflow (BF16, not INT8 Sol).
3. Run 2-step and 4-step at 864x480/0.2MP with `--offload`, measure wall time
   and visual gate; compare against the 390 s ComfyUI baseline.
4. Only after a real number exists, decide whether to port DWD head/refiner
   into the native Vulkan engine. Never claim the 34.6 s 3090 number on SM75.

## Process lesson
When the user names a specific speed path, act on it before continuing any
self-directed parity work. Golden fixtures and cos numbers are not the product;
a measured, visually valid clip is.
