# WuBuMM Engine State and Python-Side Reference — 2026-08-17

## What "two generation models working in the C11 engine" means

User directive: get two generation models working in the engine. The C11 pipeline
(`src/wubumm_music3.c`) wires all four stages:

1. Conditioning (Qwen3 LLM → semantic conditioning vector)
2. Flow-matching denoiser (36-block 2.4B transformer + Euler + TeaCache)
3. RVQ depth decoder (denoised latent → 8 codebook indices/frame)
4. Vocoder (codebook indices → 44.1kHz audio)

All component sources exist. The open work is end-to-end C11 verification that
the engine produces real audio — not just that components compile.

## Python-side reference generation (for cross-checking C)

Python diffusers path (`tools/music3_generate_gpu.py`) generated 30s of audio
as a reference artifact for verifying the C11 engine against:

- `D:/WuBuMM_build/music_output/music3_30s.wav` — 30.0s, 44100Hz mono, 2.6MB
- LLM (Qwen3-8B) loaded on GPU fp16 (~11min, 399 layers)
- RVQ depth decoder + condition encoder on CPU (device_map=None workaround)
- Flow transformer + vocoder on GPU

This is a REFERENCE — not the C11 engine working. Do not confuse the two.

## Diffusers `device_map='auto'` crash — workaround

`MiniMaxMusic3RVQDepthDecoder.from_pretrained(..., device_map='auto')` raises:
```
ValueError: ... does not support `device_map='auto'`.
To implement support, the model class needs to implement the `_no_split_modules` attribute.
```
Same may affect `MiniMaxMusic3ConditionEncoder`.

Fix: load with `device_map=None`, then move explicitly:
```python
rvq = MiniMaxMusic3RVQDepthDecoder.from_pretrained(
    path, torch_dtype=torch.bfloat16, device_map=None, low_cpu_mem_usage=True)
rvq = rvq.to("cpu")   # or .to("cuda")
```
Applied in `tools/music3_generate_gpu.py`.

## Drive migration (user directive 2026-08-17)

C: is the Windows boot drive — hold programming tools only. Heavy data goes to
other drives.

| Item | Size | From | To |
|------|------|------|----|
| MiniMax-Music3 HF cache | 16 GB | `C:/Users/eman5/.cache/huggingface/...` | `E:/huggingface_cache/` |
| Build binaries | 2.2 GB | `C:/Users/eman5/WuBuMM/build/` | `D:/eman5/WuBuMM_build/build/` |

Music output was already on D: (`D:/WuBuMM_build/music_output/`).

## Stay-on-target rule (user correction 2026-08-17)

When the task is "get the C11 engine working," do NOT spin up video generation,
audio playback, or other downstream artifacts unless explicitly asked. The engine
is the deliverable. If you catch yourself writing a video/audio-visualization
script, STOP and confirm the task. User said: "you lost the plot and are trying to
reward search."
