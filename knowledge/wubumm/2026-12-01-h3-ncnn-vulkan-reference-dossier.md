# h3-ncnn-vulkan — the peer implementation, and what it settles

**Source:** https://github.com/nihui/h3-ncnn-vulkan (nihui, the ncnn author), read at
`D:/src/h3-ncnn-vulkan` (11 MB checkout, 7.5k lines of the project's own C++ around ncnn).
Weights: https://huggingface.co/nihui-szyl/h3-ncnn (also on ModelScope). Announced 2026-12-01.

This is the same model WuBuMM is porting, done as a portable Vulkan binary — so it is a *reference
implementation of the engineering*, not just of the maths. Everything below was read out of the
repo, not from the announcement.

## 1. Precision: no quantisation at all

- **BF16** text encoder and DiT; **FP32** vision encoder and VAEs.
- T2VA weights ≈ **128 GB**; full model folder (FL2VA + Ref2VA + LoRAs) ≈ **206 GB**.
- Weight files are ncnn `.param`/`.bin`; modulation banks are separate `.bin` files.

**This kills the premise of WuBuMM's INT8 path as the default.** At 832×480, 124 frames they fit in
**3.5 GiB VRAM** with BF16 because weights stream from disk. INT8 was introduced here for *speed*
(half the PCIe), never for capacity — see §6.

## 2. Memory budget (their planner's own numbers, MiB)

| Output | Frames | RAM | VRAM |
|---|---:|---:|---:|
| 640×352 | 56 | 1408 | 1408 |
| 640×352 | 124 | 1408 | 2304 |
| 832×480 | 124 | 1408 | **3584** |
| 1024×1024 | 124 | 1664 | 7424 |
| 1280×736 | 124 | 1664 | 6784 |
| 1920×1088 | 124 | 3200 | 13952 |
| 640×352 | 489 (3 segments) | 1536 | 3072 |
| 1280×736 | 489 (3 segments) | 1792 | 9984 |

RAM stays ~1.4–3.2 GiB regardless of resolution — the DiT tile is what grows, not the weight set.

## 3. Speed, same GPU, public table

minimax-h3 t2v 832×480, 124 frames, 14 GiB RAM budget, seconds per DiT iteration:

| implementation | RX 9060 XT | RTX 3060 |
|---|---:|---:|
| stable-diffusion.cpp (vulkan) 20261127 | 83.81 | 375.59 |
| h3-ncnn-vulkan 20261201 | 51.15 | **101.46** |

FL2VA 832×480 / 56 frames, RX 9060 XT: 46.19 (sd.cpp) → 25.50 (rough 0) → **19.43** (rough 3).

## 4. Constants (`src/h3_config.h`, verbatim)

```
kDiTBlocks 50   kDiTWidth 5376   kDiTFfnWidth 14336   kDiTHeads 56   kDiTHeadWidth 128
kVideoLatentChannels 24   kAudioLatentChannels 32   kSpatialScale 16
kVaeTile 16   kVaeTileOverlap 4   kVaeTileStride 12
kAudioSampleRate 32000   kAudioHop 800   kVideoFps 24   kDefaultFrames 124   kMaxClipFrames 345
kVaeClipFrames 17 -> kVaeClipLatents 5   kVaeTailFrames 5 -> kVaeTailLatents 2
kVaeTemporalScale 4   kVaeHeadPadding = 5*4 - 17 = 3
kConditionTime 0.999f
```

This confirms the VAE tiling WuBuMM already uses (16 px tiles, 4-token overlap, 7 temporal × 16×16)
and pins the frame-count law: **output frames round up to `17n + 5`, 22–345 per segment.**

## 5. The modulation bank — the optimisation WuBuMM is missing

The DiT's per-block AdaLN is a function of the timestep only. For a fixed scheduler it is a
constant, so they precompute it:

- time features: **256-dim**, `j = 0..127`, `freq = exp(-ln(10000) · j/128)`, row = `[cos(t·freq), sin(t·freq)]`
  (`modulation_time_features()`);
- per block a table of width `H · 18` (6 groups × 3), plus a final-layer table of width `H · 2`
  (`table_width(i)` in `modulation_builder.h`);
- values are rounded to BF16 with a per-step hash, and the file is validated against a model
  fingerprint + scheduler id + reference preset; `--bake-modulations <none|video|audio|both>`
  bakes another schedule, and `-l N` counts scheduler points *including* the final zero.

The checkpoint agrees with this decomposition: it carries `adaln_t_table [1025, 8]` and
`blocks.N.adaln_proj.linear.weight [96768, 8]` = `[18·H, te_dim]`, so the producer is a
`1025×8` embedding lookup followed by a `8 → 18·H` matmul per block.

**For WuBuMM this is free performance**: 49 steps × 50 blocks × 18·H×8 MACs ≈ 1.9 G MACs, plus it
removes `adaln_w/adaln_b` (3.5 MB/block) from the per-forward weight traffic entirely. Precompute
once per take, keep it in RAM/disk, done.

## 6. Tiling and attention (`src/attention_tiles.cpp`)

- max **1024 query rows** per tile; each row attends to all keys/values;
- packed heads are unpacked in groups of **8**;
- non-flash path sizes the score buffer to a **128 MiB** budget and derives rows/heads from it
  (`score_budget / row_bytes`), aligning rows to 16;
- AdaLN processes ≤1024 rows at a time;
- the FFN **fuses gate and up** projections in one layer (`src/h3ffn.cpp`).

## 7. Rough modes (K/V reuse), and what they cost

| mode | cached K/V rows | refresh forwards |
|---|---|---|
| 0 | none | every forward |
| 1 | text | 1, 3, 5, … |
| 2 | text + references | 1, 3, 5, … |
| 3 | text + references | first forward only |

Cache capped by `--kv-cache-mib` (default 6144). The README says outright that rough modes *change
movement and sound* — i.e. they are an approximation knob, not a free win. Any WuBuMM speed claim
that uses K/V reuse must say so and measure the drift.

## 8. Sampling schedules they actually ship

H3 Euler (50 points default), **pi-H3 2-step / 4-step** (Euler with strength 1, VAE adapters),
**Larry H3 Turbo** (dual-clock Euler, 4 or 6 forwards), **Pika H3 Flex Turbo** (simple Euler,
2/4/8 forwards). Local WuBuMM already has the Turbo Fusion merges for 4- and 8-step.

## 9. What this means for WuBuMM — four concrete actions

1. **Stop treating INT8 as the default.** BF16 DiT + disk streaming hits 3.5 GiB VRAM at
   832×480/124f on this class of GPU. Keep the INT8 export as an option, not the target.
2. **Port the modulation bank** (§5) ahead of any kernel work: it is pure bookkeeping, ~1.9 G MACs
   once per take, and removes 175 MB of per-forward AdaLN weight traffic (50 × 3.5 MB).
3. **Adopt their tiling constants** (1024 rows, head groups of 8, 128 MiB score budget) when the
   WuBuMM DiT gets a tiled path; they are budget-derived, not magic.
4. **Fuse gate+up** in the FFN — one layer, one pass over the same input vector.

## 10. Not verified here

- Their exact `safetensors → ncnn` conversion (their weights are already converted; the repo does not
  obviously contain the converter — treat the HF repo as the only weights source).
- Whether their BF16 DiT matches the reference bit-for-bit; the repo ships no golden tensors, so
  nothing in it can be used as a parity oracle — only as a design reference.
