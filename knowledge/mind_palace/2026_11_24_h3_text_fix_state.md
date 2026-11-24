# H3 native render — state after the text-conditioning fix (2026-11-24 09:45)

## What the mosaic actually was
Three defects stacked, in this order of impact:

1. **The text conditioning was garbage.** `build/text_embeds_raw.bin` (the file the
   DiT read as the prompt) had 97.6% of its values below 1e-10, only 12 of 5120
   columns carrying any signal, and tokens 1 and 50 byte-identical. The DiT was
   denoising pure noise with no prompt. Rebuilt with the real encoder
   (`tools/h3_encode_text.py`, Qwen3-VL-32B NVFP4, 50 layers, unnormalized output):
   76 tokens, rms 13.38, every dim live.
2. **A per-block RMS=2.0 renormalisation hack** that the reference does not have,
   which crushed the residual stream to a constant magnitude after every block.
3. **A final layer that skipped the learned norm weight and the whole AdaLN
   modulation** (whose `shift` contributes a constant global velocity). Now
   computed with the exact reference math and verified 1:1: cos 1.0000000,
   maxabs 0.0 against `tools/check_final3.py`.

Plus the earlier ConvRot INT8 fix, the missing 2-block text refiner, the
`t = 1 - sigma` AdaLN index, and the exact ComfyUI `PackedLayout` 3-axis RoPE
positions (verified 1.4e-14 against the real `PackedLayout`, 4.5e-6 in the engine's
cos/sin table).

## Measured (vllm.cpp's own coherence gates)
| render | latent adjacent cos dw/dh/dt | period-16 seam ratio |
|---|---|---|
| gates | 0.06 white / **0.789 real encode** / 0.89 coherent | 2.28 broken / **1.15-1.19 clean** |
| v4 20-step, renorm + garbage text | 0.189 / 0.226 / 0.279 | 5.667 |
| v7 10-step, renorm gone, garbage text | 0.724 / 0.710 / 0.728 | 4.157 |
| **v9 10-step, real text** | **0.863 / 0.878 / 0.916** | **1.591** |

Latent rms 1.466; per-channel means match the checkpoint's `latents_mean`; decoded
frame luma mean 117.12 vs the reference coherent render's 119.74.

## Open problem
Decoded frames are **smooth but nearly flat**: luma sd 5.11 where a coherent render
is 66.02. The latent is coherent but low-contrast (spatial std 0.49 vs the
checkpoint's `latents_std` averaging ~1.5) — the model is predicting close to the
mean. With shift 12 the sigma grid is 1, 0.996, …, 0.387, 0, so detail has to come
out of a single huge final step; 10 steps lands that step at sigma 0.57, which is
much too noisy.

Running now: **20-step Euler with the real text** (`H3_RES=0`, the reference sampler
is euler-ancestral eta 0; the engine had been on RES multistep).
