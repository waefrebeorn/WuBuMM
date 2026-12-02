# Why the last takes are a 16-px mosaic: three warnings in the run log, and the embed that gave them away

The Nov 30 takes (`textfix_probe.mp4`, `shift_6.mp4`, `shift_12.mp4`) decode to a patchwork of 16-px cells:
each cell is internally plausible, neighbours disagree, and there is no image. The eye says "bad decode".
The measurements say otherwise, and the run log says it out loud.

## 1. The latent is healthy — so the mosaic is not the sampler

Per the triage rule (neighbour correlation separates "sampler produced noise" from "decode scattered a good
latent"), on `build/out_auto.bin` (784 tokens x 96 = 7 x 8 x 14 patch grid):

    corr across W 0.625   corr across H 0.640      (both orderings of the token grid: 0.62/0.64 and 0.62/0.62)

A spatially smooth field cannot come out of a wrong sampler. And the file size matches the geometry exactly
(75264 payload floats + 2-float header = 301064 bytes), which rules out every upstream reshape bug at once.

## 2. The text embedding was saturated — the log warned, and the numbers agree

    build\\text_embeds_raw.bin    (Nov 30 22:36)  12 tokens   rms 66.860   max 16384.00   <- fed to those takes
    build\\text_embeds_raw.keep   (Nov 29 04:29)  76 tokens   rms 13.381   max   668.00   <- the working band

`max` is exactly 2^14, and the engine's own log carried the diagnosis:

    TEXT_EMBED: WARNING rms 66.8604 is far from the unnormalised layer-50 scale (~13); this looks like a
    normalised embedding or a different encoder. The DiT expects the unnormalised space - see docs/TEXT_SEAM.md

So the takes were conditioned on a 5x-hot text state that clips at a power of two. Every one of them was
out of distribution before the first Euler step, and no sampler setting can rescue that. **Always read the
TEXT_EMBED rms line before firing; ~13 is the band, 66 is broken.**

## 3. Mismatched sampler grid for the checkpoint

    H3 WARNING: pi-Flow sigma grid is active but NO pi-H3 adapter is loaded (H3_PI3_ADAPTER unset).
    This grid is built for the distilled adapters; the base model on it is a mismatched pair and it
    degrades the image.

The pi-Flow sigma grid and the base model are a mismatched pair unless an adapter is loaded. Either load the
adapter (`H3_PI3_ADAPTER`, the 4-step DWD int8 convrot adapter is on disk at
`C:/AI_NVMe/models/pi_h3_4step_dwd_adapter_int8_convrot.safetensors`) or use `H3_SCHED=simple` with the base
model. Running the pi grid on the base is a documented image degrader.

## 4. The decode path is on fallback kernels

    WARNING:root:WARNING: You need pytorch with cu130 or higher to use optimized CUDA operations.

The fp16 CUDA VAE decode runs on unoptimised fallbacks. Decode parity 0.999604 was measured on fp32 CPU, so
"the decode is proven" does not carry over to the CUDA take path. Same-latent re-decode (`--device cpu`,
`--no-tiling`) is the free A/B; it needs no resampling.

## Order of operations for the next take

1. Re-encode the prompt and **check rms ~= 13** before anything else.
2. Pick the scheduler/adapter pair deliberately: adapter + pi grid, or base + simple grid.
3. Decode with fp32 CPU (or CUDA fp32 if it fits) until the CUDA fallback is proven equal on this geometry.
4. Then, and only then, judge quality — motion, prompt adherence and audio are next-order questions after a
   frame exists at all.
