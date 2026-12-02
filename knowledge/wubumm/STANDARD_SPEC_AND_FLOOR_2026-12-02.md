# The standard, the arithmetic, and the one hypothesis that decides everything

## The spec, from the reference implementation (not guessed)

`h3vk2_safetensors_v2.c:81-93` quotes `comfy_extras/nodes_minimax_h3.py`:

    frame_count    = align_frame_count(n)          # smallest n' >= n with n' % 17 == 5
    video_latent_t = ((frame_count - 5) // 17) * 5 + 2
    PIXEL_W = LATENT_W * 16      PIXEL_H = LATENT_H * 16
    NUM_PATCHES = LATENT_T * (LATENT_H/2) * (LATENT_W/2)

**Correction to my own earlier numbers: frames = 17*(T-2)/5 + 5, not 3T+1.** It only coincided at T=7.
So the run reported as "10.29 s" was in fact **T=82 -> 277 frames = 11.54 s**.

| target | LATENT_T | frames | seconds | resolution | Mpix |
|---|---|---|---|---|---|
| our last run | 82 | 277 | 11.54 | 448x256 | 0.115 |
| shortest valid | 32 | 107 | 4.46 | 448x256 | 0.115 |
| **the standard** | **107** | **362** | **15.08** | **1312x736** | **0.966** |
| (alt, wider) | 107 | 362 | 15.08 | 1344x736 | 0.989 |

T=107 / H=46 / W=82 gives 1312x736 = **0.966 Mpix at AR 1.783** - the closest even-latent match to the
reference's 0.98 Mpix 16:9. M = 100,901 patches + 1,206 audio + 51 text = **102,158 tokens**.

## What that costs, and the ceiling it hits

    per block :  (4H^2 + 2*H*IH + 2*H*FD) * 2 * M  = linear
                 4 * M^2 * H                       = attention
    50 blocks :  3,543 TFLOP linear + 11,221 TFLOP attention = 14,764 TFLOP per step
    2 steps   :  29,528 TFLOP

The reference does 15 s at 0.98 Mpix in **165 s**, which for that work is **179 TFLOP/s sustained**.

| this card | peak | time for 2 steps at 100% of peak |
|---|---|---|
| 2080 SUPER fp32 | 11.2 TFLOPS | 43.9 min |
| 2080 SUPER fp16 TC | 71.6 TFLOPS | 6.9 min |
| 2080 SUPER INT8 TC | 143.2 TFLOPS | 3.4 min |
| 2080 SUPER INT8 TC 2:4 sparse | 286.4 TFLOPS | 1.7 min |

**179 TFLOP/s is above this card's dense INT8 tensor peak of 143.** So brute force cannot match 165 s on this
hardware - but it is *not* out of reach with 2:4 sparsity, and it is comfortably reachable **if the work itself
is smaller than my model says**.

## The hypothesis that decides it

The reference achieving 179 TFLOP/s on any single consumer GPU is at or beyond that GPU's dense bf16 peak. That
means **my FLOP model is too pessimistic - most likely because the model does not use full M^2 attention.**

Attention is 76% of my estimated work (11,221 of 14,764 TFLOP/step) purely because M=102,158 is enormous. Video
diffusion transformers almost universally use **windowed / spatio-temporally local attention**, not full
quadratic attention over 100k tokens. If H3 is windowed - and the reference numbers strongly imply it must be -
then real attention cost is a small fraction and the workload is linear-dominated at ~3,543 TFLOP/step, which
needs only **43 TFLOP/s** for 165 s: easily inside a 4090 and reachable on this card with INT8 tensor cores.

**And this is exactly what my measurement already shows**: at M=9,309 our engine's compute grows ~M^2 (82x time
for 10.2x work), which is the signature of full attention where the model wants local attention. The single
biggest bug in this engine may not be speed at all - it may be **computing the wrong attention pattern**.

## The program, in order

1. **Read the reference's attention pattern** (`comfy_extras/nodes_minimax_h3.py` / the sampler) and confirm
   whether it is windowed, chunked, or full. Everything else is speculative until this is answered, and it
   changes the achievable target by ~10x.
2. If windowed: implement that window. It cuts 76% of the FLOPs and removes the M^2 wall in one change.
3. INT8 tensor-core GEMM (the checkpoint is already INT8) - 143 TFLOPS dense available against 0.40 measured.
4. Sequence tiling only for VRAM, not for speed, once attention is local.
5. Then measure against 165 s at 15 s / 0.966 Mpix, which is the standard.
