# h3-ncnn-vulkan: the reference implementation that already ships H3 on consumer GPUs

Source: <https://github.com/nihui/h3-ncnn-vulkan> (nihui, 16 commits, release 20261201), surfaced via
<https://x.com/smartpigai/status/2127735951292338189>. Apache-2.0 code, H3 Community License weights.
Everything below is read off the README/tables, not measured by us.

## Why this matters to WuBuMM

It is MiniMax-H3 end to end (T2VA, FL2VA, Ref2VA) in a standalone C++ binary on **ncnn + Vulkan**, with
no CUDA, Python, PyTorch or FFmpeg. That makes it a *reference class* for our C11 engine in the same sense
the ComfyUI runtime is: it settles design questions we are still guessing at.

## Memory: the numbers we should be designing to

With disk weight streaming (`H3_WEIGHT_TMPDIR`, tens of GiB scratch) and tiled VAE:

| output | frames | duration | RAM budget | VRAM budget |
| --- | --: | --: | --: | --: |
| 640x352 | 56 | 2.33 s | 1408 MiB | 1408 MiB |
| 832x480 | 56 | 2.33 s | 1408 MiB | 2048 MiB |
| 832x480 | 124 | 5.17 s | 1408 MiB | 3584 MiB |
| 1280x736 | 124 | 5.17 s | 1664 MiB | 6784 MiB |
| 1920x1088 | 124 | 5.17 s | 3200 MiB | 13952 MiB |

The "under 2 GB" claim in the tweet is the 640x352/56f row (1.375 GiB of VRAM); a 124-frame 832x480 take
plans at 3.5 GiB. Full model folder 206 GB; T2VA subset ~128 GB. **They keep the DiT in BF16, not int8**
-- that is why 128 GB where our int8 weight dir is 19.27 GB. Streaming a BF16 DiT from disk beats
dequantising int8 on our side only if the disk can feed it; measure, do not assume.

## Scheduling: the part that should change our plan

* `-l N` counts scheduler points *including zero*: default 50 points = **49 DiT forwards**; 17 points = 16.
* Turbo adapters collapse this to 2-6 forwards:
  - pi-H3 2-step / 4-step adapters (Euler, strength 1, fixed build)
  - Larry H3 Turbo "dual-clock Euler", V4 defaults to **6 forwards**, earlier 4-step weights to 4
  - Pika H3 Flex Turbo, simple Euler, 2 / 4 / 8 forward presets, FL2VA uses video shift 6
  - 360-Orbit LoRA: `-l 29` for 28 forwards
* Our take arithmetic assumed 20-50 steps. With a turbo LoRA it is **2-6 forwards**, i.e. a 10x smaller
  compute budget for the same clip. That reorders the roadmap: LoRA support is not a nice-to-have, it is
  the difference between days and an hour.

## Modulation banking: a forward we can delete

H3's AdaLN modulations are a function of the timestep schedule and the reference modalities, not of the
latents. They ship precomputed **BF16 modulation banks** (`fixed-modulations-bf16-steps50-{none,video,
audio,both}.bin`), keyed by a model fingerprint + sampling preset + reference type, and validate them at
load. Requests without a matching bank run the "modulation producer" once and cache the result under
`fixed-build/banks/`. `--bake-modulations TYPE` precomputes one for an arbitrary schedule.

=> Our `wubumm_h3_time.c` / refiner path computes modulations every step. Baking them for a fixed
schedule removes a whole per-step cost and makes alternative schedules cheap. Same idea, C11-shaped: a
flat `float[NSTEP][NLAYER][...]` file plus a fingerprint check.

## Tiling, as they do it (compare with what we just built)

* FFN and AdaLN tiled over token rows; **AdaLN up to 1024 rows** at a time.
* Attention tiled **over query rows only, with full keys** ("each row attends to all keys and values"),
  up to 1024 query rows; packed heads unpacked in groups of up to 8; standard-kernel tile size adapts so
  the score buffer stays within a **128 MiB** target.
* FFN: gate and up projections **fused** with FP32 accumulation, SwiGLU applied after, down projection
  written to the output by token tile; LoRA deltas applied before SwiGLU.
* Video VAE inference is tiled (they never decode the full sequence in one go) -- independent
  confirmation of our 7x16x16 tile result.

Our new `attention_tiled` is the same shape (query-block outer, all keys, online softmax), so the tiling
answer is settled. Their 128 MiB score cap is a good, concrete budget to copy.

## Geometry rules we were violating

* Output sides are **multiples of 32**, 32..4096.
* **The VAE rounds the frame count up to 17n + 5**, supported 22..345 frames per segment. So legal
  counts are 22, 39, 56, 73, 90, 107, 124, 141, ... -- our 13-frame smoke geometry is *not* a legal H3
  length (13 = 17*0 + 13). It is fine as a synthetic parity probe, but every "take" must use 22+17n.
* Joining segments: one frame count per pair of adjacent keyframes, shared boundaries counted once
  (`-f 73 -f 90 -f 107` -> 268 frames), adjacent segments reuse shared keyframe encodings.

## Reference performance (their numbers, on their stack)

DiT transformer, 2nd step, seconds/iteration, 832x480/124f, 14 GiB RAM budget:

| | RX9060XT | RTX3060 |
| --- | --: | --: |
| stable-diffusion.cpp (vulkan) 20261127 | 83.81 | 375.59 |
| h3-ncnn-vulkan 20261201 | 51.15 | 101.46 |

So a 50-point take on a 3060 is ~101 x 49 = **~83 minutes** of DiT alone; on pi-H3 2-step it is ~3.4
minutes. Our Turing 8 GB card is in the 3060 class -- any GPU path we ship must clear ~100 s/step at
832x480/124f to be worth calling parity.

## Query-side protocol (useful for real takes)

Their sample prompts use H3's structured form:

    integrated_multimodal_description: [Shot 1] ... [Shot 2] At 00:04.000 the camera cuts to ...
    overall_soundscape: ...
    non_diegetic_music: None.

Shot boundaries are written as `At MM:SS.mmm`. References are named `<Picture i>`, `<Video i>`,
`<Audio i>` in the prompt; FL2VA takes one experimental `--reference-audio`; Ref2VA accepts up to 9
images, 3 videos, 3 audios. Output `.webm` = VP9 4:2:0 + Opus 48 kHz; `.mkv` = lossless VP9 4:4:4 + FP32
PCM 32 kHz.

## Concrete deltas for WuBuMM, in priority order

1. **Turbo LoRA (2-6 forwards).** Biggest single lever: it divides every take's compute by ~10 and it is
   a weight-space delta we can apply in our existing int8 GEMV path (adapter in fp32/fp16, added to the
   dequantised row or as a separate low-rank term).
2. **Modulation banks.** Delete the per-step modulation forward; make schedules cheap to swap.
3. **Legal geometry.** Move takes to 22+17n frames; record that in the run tooling and the sampler docs.
4. **GPU**: 3.5 GiB of VRAM for 832x480/124f is well inside our 8 GB card. Our Vulkan path already exists
   for H3 (`wubumm_h3_vk*`) but is CPU-verified only; the memory plan above is the target to hit.

### Verified in our own reference, not just their README

The 17n+5 lattice is in the runtime we port from, `runtime/packing/_core.py`:

    latent_t  = ((frames - 5) // 17) * 5 + 2      # 5 / 22 / 39 / 56 / 73 / 90 / 107 / 124 -> 2 / 7 / 12 / 17 / 22 / 27 / 32 / 37
    frames    = 17 * ((latent_t - 2) // 5) + 5    # contracts/_impl.py:293
    frames <= 5 -> latent_t 2;  latent_t and frames must both sit on the lattice

So the legal latent times are **2, 7, 12, 17, ...** (step 5), and the legal frame counts are
**5, 22, 39, 56, 73, 90, 107, 124, ...** (step 17).

**Our smoke geometry `H3_LATENT_T=13` is off-lattice on both sides** (13 is not 2+5k; it would imply 39
frames, whose latent time is 12). The parity probes are still valid as synthetic latent-space tests --
both sides see 13 rows -- but nothing that claims to be a take may use 13. Real takes: latent_t in
{2, 7, 12, 17, 22, 27, 32, 37, ...} <=> frames in {5, 22, 39, 56, 73, 90, 107, 124, ...}.
