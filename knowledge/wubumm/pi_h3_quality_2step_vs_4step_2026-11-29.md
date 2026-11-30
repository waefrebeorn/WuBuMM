# pi-H3 quality: what the authors say is achievable at 2 steps, and what our takes are missing

Researched 2026-11-29 while the pass-3 batch ran. Every claim below is attributed; nothing here is
inferred from our own renders.

## The model we are actually running

pi-H3 (LakonLab, Hansheng Chen — Stanford / Luma AI) is a **few-step distillation of MiniMax H3**
using **pi-Flow v2** (policy-based imitation distillation) plus optional **DWD** (Decoding Without a
Decoder). Released as *adapters*, not merged checkpoints:

| adapter | steps | video output | int8 convrot variant |
|---|---|---|---|
| `pi_h3_2step_adapter` | 2 | VAE decoder | — |
| `pi_h3_4step_adapter` | 4 | VAE decoder | — |
| `pi_h3_2step_dwd_adapter` | 2 | DWD (no VAE) | `..._int8_convrot.safetensors` |
| `pi_h3_4step_dwd_adapter` | 4 | DWD (no VAE) | `..._int8_convrot.safetensors` |

Source: https://huggingface.co/Lakonik/pi-H3

Our checkpoint `minimax_h3_pi2step_f16.safetensors` is the 2-step (VAE-decoder) family, merged.
So **2 steps is the only trained setting for it** — running 4 steps on the 2-step student is not
"more quality", it is off-distribution.

## What the authors claim for each step count

From the pi-H3 release post (https://hanshengchen.com/blog/pi-h3/):

- "At 4 steps, pi-H3 delivers the best overall quality among the 4–8-step MiniMax H3 models we
  compared … Frames are sharper overall, with richer texture and finer detail."
- "The same strengths carry over to the 2-step setting … **At this quality level, 2-step generation
  is already sufficient for simpler scenes.**"
- On the DWD head: "Each MiniMax H3 token covers 4x32x32x3 = 12288 pixel values, more than twice the
  DiT's hidden size of 5376, so a linear DWD head produces blurry frames." (Not our path — we run the
  VAE decoder.)

Independent hands-on (note.com, RTX 4070, Japanese):
- "2stepだと指先が溶ける感じがするけど、4stepだとあらまり気にならない" — at 2 steps fingertips melt;
  at 4 steps it barely matters.
- "速い動きだとDWDは小さな顔や手先が崩れてくる" — fast motion degrades small faces and hands.
- "動きが速くない動画ならpi-H3 DWD 2stepが高速でいい … 画質も考慮するならDWD 4step."

**So "fuzzy and slightly wrong" is the documented character of 2-step pi-H3 on complex motion.** Our
takes (crowns, crowds, forest light) are exactly the "not simple scene" case.

## Recommended settings, cross-checked against two sources

| parameter | value | source |
|---|---|---|
| guidance_scale | **1.0** ("raising CFG adds artifacts") | aifilms.ai pi-H3 writeup; WanGP handler (`guidance stays 1`) |
| flow_shift (video) | **12** | WanGP `DWD_DEEPY_INFOS`, `update_default_settings` |
| audio shift | **3** (2 for some LoRAs) | WanGP handler text; our engine derives shift-3 from video sigma |
| solver | **Euler** | WanGP |
| steps | 2 or 4 only | pi_h3_sigmas / PI_MAX_RAW_T = {2: 0.93, 4: 0.96} |

Ours match all of these (guidance is absent = 1.0, shift 12/3, Euler, pi grid). The **4-step grid bug
is now fixed** (max_raw 0.93 was hardcoded for every step count).

## The one open lead on conditioning quality

WanGP issue #2066 title: *"MiniMax H3 FL2VA/Ref2VA conditioning produces prompt-unrelated output"* —
the reported primary cause was **"AWQ pre_quant_scale silently ignored"**, with the observation that
their own encoder file had "0 `.comfy_quant` keys, 0 `pre_quant_scale` tensors, embeddings already
BF16".

We run `qwen3vl_32b_minimax_h3_nvfp4_awq` as the text encoder. If our C11 encoder ignores
`pre_quant_scale` / `.comfy_quant` the same way, the text conditioning is out of distribution, which
would degrade every take at once — consistent with what we see. **This is the highest-value open
check and it is ours to verify, not to assume.**

## Practical consequences for the Obama film

1. 2-step takes will stay soft on faces; that is the student, not a decode bug. Expect it.
2. 4-step needs the **4-step adapter on the FL2VA base** (`D:/code/Wan2GP/ckpts/MiniMax-H3-FL2VA-fp16.safetensors`,
   40.31 GB, already on disk) plus `pi_h3_4step_adapter_int8_convrot` (~a few GB). Cost: 2x per take
   (~15 min at T=37). That is the honest path to crisp faces.
3. Slow, simple scenes at 2 steps are the documented sweet spot — a film cut from mostly
   medium/close shots with restrained motion will look far better than one full of crowds and
   whip-pans.

## Measurements taken tonight (append, 2026-11-29 23:30)

### The clipping is latent energy, quantified

Same take, same latent, decoded at two scales (`tools/latent_scale_probe.py`, S07, frame 40):

| latent scale | pixels >=250 | pixels <=5 | luma sd |
|---|---|---|---|
| 1.00 (as produced) | **11.9 %** | **21.4 %** | 92.2 |
| 0.75 | **0.3 %** | **2.6 %** | 76.4 |

So the banding/"bad TV" appearance is a saturation artefact of a latent that carries too much energy,
not an encoder problem and not 8-bit truncation (both decodes return 256 distinct luma levels).

Supporting statistics, all in the VAE's normalised space (so the comparison is legal — the engine
writes denormalised latents and `make_take.py` undoes it):

| source | rms | per-channel std range |
|---|---|---|
| real data (VAE encode of a still) | 1.063 | 0.38 – 2.34 |
| S07 sample | 1.326 | 0.42 – 1.41 |
| S01 sample | 1.345 | 0.50 – 1.33 |
| S06 sample | 1.401 | 0.47 – 1.33 |

Samples are 25–32 % over-energetic **and** channel-spread much narrower than real data: flattened.
Scaling is a symptom treatment (it removes clipping but leaves the flat shading), so it is not the fix
— it is evidence about where the error lives.

### What is NOT the cause (measured, so stop re-testing it)

- **GPU int8 dequant**: `max|d| = 0` against the verified CPU dequant path over 397,824 values
  (cos 1.000000119). Bit-exact. The "cos 0.59" note in the verified record applies to a different
  (convrot) checkpoint, not this one.
- **RoPE**: engine `10000^(-i/16)` equals the checkpoint's stored `rope.inv_freq` exactly.
- **Text encoder**: local path cos 0.999988044 vs reference.
- **pi schedule**: `pi_h3_sigmas(2)` reproduced to 0; 4-step now uses 0.96 per `PI_MAX_RAW_T`.
- **Time embedding** `1 - sigma`, **audio shift 3**, **Euler sign**: all match the reference.

### Open, with the test that settles it

The 4-step student (`pi_h3_4step_adapter`, 0.50 GB, non-DWD) on the FL2VA base, same prompt / anchor
/ seed as the 2-step S07. If the frame set comes back photographic, the answer for the film is
4 steps at ~2x the per-take cost. If it does not, the remaining variable is resolution: we generate
256x448 = 114,688 px against a native 1344x768 = 1,032,192 px, i.e. 9x below the training
distribution, and the documented path is "generate, then upscale" (latent upscaler 0.69 GB is
already on disk).
