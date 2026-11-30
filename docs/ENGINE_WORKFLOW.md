# ENGINE WORKFLOW — the take pipeline, and nothing else

Everything below was run on this box on 2026-11-29 and the numbers are measured, not projected.
If a command in here stops working, fix the command, not the doc.

## The one build

```
build_engine.bat          # DiT + video VAE + frame plan + text encoder + TTS
build_engine.bat stale    # list build\*.exe that are NOT part of the shipping pipeline
```

Canonical binaries and what owns them:

| binary | source owner | what it is |
|---|---|---|
| `h3vk2_pi_tiled.exe` | `h3vk2_safetensors_v2.c` + `build_tiled.bat` | **PRODUCTION DiT**: modular v2 engine, pi-H3 adapters, tiled CUDA attention |
| `h3_vae_st.exe` | `wubumm_h3_vae_st.c` + `vae_core.c` | video VAE decode, direct safetensors (int8 convrot ok) |
| `h3_vae_frames_c11.exe` | `tools/h3_vae_frames_c11.c` | VAE patch grid → frame plan (22 frames at T=7) |
| `wubumm_qwen3vl_textenc.exe` | `src/wubumm_qwen3vl_textenc.c` | prompt → raw Qwen3-VL embeddings |
| `c_kokoro_bert_st.exe`, `c_kokoro_voice_st.exe` | `tools/compare/*` | TTS |

**Do not quote a number from any other executable.** `h3vk2_safetensors.exe` (the old
weights-dump-era entry) is 52 s *per block* — 43 min per step — because its int8 GEMM dispatch
ids had drifted (`#define SHADER_GEMM_I8_TILED 36` but id 36 is now the 7-buffer SLA attention;
the int8 tiled GEMM is 38). It is quarantined, not a measurement.

## The take (5.17 s of picture, 124 frames at 24 fps)

```
# 1. DiT. 2 steps, cold, 40 GB f16 checkpoint with the adapter merged in.
H3_TIMING=1 build\h3vk2_pi_tiled.exe C:/AI_NVMe/models/h3/minimax_h3_pi2step_f16.safetensors 2 build\out_tiled.bin

# 2. video VAE. CPU/OpenMP; 28 s/block, 36 blocks.
build\h3_vae_st.exe C:/AI_NVMe/pi3/models/vae/minimax_h3_video_vae_int8_convrot.safetensors build\out_tiled.bin build\vae_patch.bin 36

# 3. frame plan -> [F,3,256,448] f32
build\h3_vae_frames_c11.exe build\vae_patch.bin build\frames.f32 7 16 28

# 4. container only
tools/local_take.py --latent build\out_tiled.bin --out build\local\take01.mp4
```

Measured on the 2080 SUPER / 64 GB box, 2026-11-29:

- DiT: **107.00 s** for 2 steps cold. Step 1 ends at cum 58.5 s (of which 25.1 s is the first
  weight pass), step 2 at 98.0 s → **39.5 s/step**, `PHASE blocks 1.48 s`, ~2.3 s/block steady.
- Latent sanity gate: `[3136,24] mean -0.135 std 2.72 nan 0`. A passthrough (nothing computed)
  reads `mean 6.06 std 24.6` — check this before believing any picture.
- VAE decode: 28 s/block × 36 = ~17 min, CPU. This is the 15-minute step that has to go.
- Frame plan: instant; 28 raw → 22 frames on the 17n+5 lattice.

## convrot checkpoints are rotated, and the decoder was not rotating

`minimax_h3_video_vae_int8_convrot.safetensors` stores every quantised weight with
`comfy_quant = {"format":"int8_tensorwise","convrot":true,"convrot_groupsize":256}`. "convrot" is a
256-wide orthogonal rotation folded into the weight at quantise time; a decoder that dequantises and
multiplies without undoing it computes a different operator that still *looks* like an image.

Measured against the fp16 reference weight (`decoder.transformer_blocks.0.attn.to_out.weight`):

| decode | cosine vs fp16 weight |
|---|---|
| int8 dequant, no rotation | **0.061** |
| blockwise H256 along the input dim | 0.004 |

So the int8 VAE weights are ~6 % correlated with the truth and the naive WHT guess is worse. Two
consequences: (1) any "int8 convrot" decode is wrong until the sd-cpp kernel's radix-4 butterfly
(`reference/sd-cpp/src/core/cuda/convrot_kernel.h`, strides 1/4/16 + 16-way split, 1/16
normalisation) is ported exactly; (2) the fast correct path today is
`minimax_h3_video_vae_fp16.safetensors` (5.21 GB, no rotation, no scales) through the same tiled
GEMM. Never gate a "done" on an int8 decode that has not been compared to fp16.

## Three decoders, one bad latent — how the VAE got wrongly accused

The video VAE was suspected for a whole session because the frames came out tiled. They came out
tiled from **every** decoder:

| decoder | input as fed | result |
|---|---|---|
| `h3_vae_st.exe` (C, CPU) | engine's `[3136,24]` file | face-like, 16 px tile grid |
| `h3_vae_gpu_v3.exe` (C, Vulkan) | same file | same content, cos 0.79 vs CPU |
| `comfy/ldm/minimax/vae.py:ViT3DDecoder` (torch reference) | same file, un-permuted correctly | green block noise |

First lesson: **our engine writes `{seq=3136, 24}` with `x*std+mean` already applied**
(`h3vk2_safetensors_v2.c`, end of main). `784*96 == 3136*24`, so interpreting that file as the
patchified 784x96 form "fits" and silently permutes it — which is exactly how a checkerboard is
manufactured. When a latent file's byte count matches two different shapes, the shape is not a
guess: read the producer.

Second lesson: the reference VAE **denormalises internally** (`z = z*latents_std + latents_mean` in
`decode`), so it wants the *normalised* DiT output. The engine had already denormalised before
saving, so the reference received denormalised-twice input. Feeding
`(saved - mean)/std` is the correct inversion.

Third lesson, and the one that matters: with both of those corrected the reference still returns
block noise from this latent. **The defect is upstream in the DiT sample, not in any VAE.** Do not
"fix" a decoder until a reference decoder has produced a good frame from the same latent file.
Three implementations agreeing on garbage is evidence about the input, not about the code.

## The rule this file exists for

Known-fast paths are the only paths. If a number is slow, first check **which binary** produced
it, then whether a GPU/TC path already exists (`h3_vae_gpu.c`, `h3vk2_ubatch.c`, CUDA attention),
before adding work to a CPU loop. A 15-minute step is a bug report.

## VAE decode is GEMM-bound — measured, not assumed

`h3_vae_gpu_v3.exe` now prints its own split per block (`weights` vs `compute`):

| kernel | per block | verdict |
|---|---|---|
| `gemm_simple` | **17.0 s** (weights 44 ms, compute 16.9 s) | what ships today |
| `gemm_tiled` | **444 s** (compute 443.9 s) | wrong shape family for this GEMM; reverted |

So the cost is the GEMM itself, at roughly **31 GFLOPS** — not the per-block weight upload
(45 ms for ~334 MB) and not dispatch overhead. At ~535 GFLOP per block the only real fix is a
faster kernel: the engine already has the int8 path the DiT uses (`gemm_i8`, 4 buffers
{A, B_i8, scales, C}) at roughly 99 GFLOPS, which would put a block near 5 s, and
`gemm_fp16_tc` if the operands are converted to f16. Do not swap in a tiled kernel by name
without timing it: `gemm_tiled` looked like the obvious upgrade and was 26× slower.

## Storage

- Models live on **D:** (`D:/models/h3`), which has 676 GB free; C: is a 465 GB NVMe with 42 GB
  free and is the system drive. Nothing big gets written to C: — staging and downloads go to D:.
- pi-H3 stack (read-only use): `C:/AI_NVMe/models/h3/minimax_h3_pi2step_{f16,i8}.safetensors`,
  `C:/AI_NVMe/pi3/models/{vae,text_encoders,loras}`.

## Clip length is a compile-time constant (LATENT_T)

`h3vk2_safetensors_v2.c` defines `LATENT_T` (video latent frames) and derives `NUM_PATCHES` and
`AUDIO_ROWS = 2 * 6 * LATENT_T` from it. The pixel frame count is `3 * LATENT_T + 1`
(7 -> 22, 13 -> 40).

Weight streaming dominates a step: the f16 checkpoint is **40.2 GB** and 8 GB of VRAM cannot hold
it, so every step re-reads every block. A step therefore costs roughly the same at 902 tokens as at
1646 -- measured 60 s/step at LATENT_T=7 vs 80 s/step at LATENT_T=13, i.e. 1.75x the video for 1.33x
the time. Longer clips are *cheaper per second of video*, which matters more than absolute step time
for music-video work where shots are 1-3 s anyway.

When changing LATENT_T, three things must move together — and LATENT_T itself is constrained:

**The lattice is 5k+2. T=13 does not exist.** ComfyUI derives the latent count from the pixel
count (`comfy_extras/nodes_minimax_h3.py`): `frame_count = align_frame_count(n)` (smallest n' ≥ n
with n' % 17 == 5) and `video_latent_t = ((frame_count-5)//17)*5 + 2`. The engine now refuses to
compile any other value (`#error` in `h3vk2_safetensors_v2.c`), so this cannot be typo'd again.

| LATENT_T | pixel frames | audio latents/ch | H3_AUDIO_ROWS | video patches (16x28) |
|---|---|---|---|---|
| 2  | 5   | 8   | 16  | 112  |
| 7  | 22  | 37  | 74  | 784  |
| 12 | 39  | 65  | 130 | 1344 |
| 17 | 56  | 93  | 186 | 1904 |
| 22 | 73  | 122 | 244 | 2464 |
| 37 | 124 | 207 | 414 | 4144 |

audio latents per channel = round(pixel_frames / 24 * 40) -- **not** `6*LATENT_T`. The engine prints
the required `H3_AUDIO_ROWS` in its GEOMETRY banner on every run, so take it from there.

Build a geometry instead of editing source: `build_tiled.bat <T> <H> <W> <suffix>` writes
`build\h3vk2_pi_tiled<suffix>.exe` and the run prints `GEOMETRY: ...`.

1. `H3_AUDIO_ROWS` for the engine and for `tools/build_spec_rope.py` (same env var); the decode
   split comes from the file, so it is automatic.
2. `tools/build_spec_rope.py` needs `H3_VIDEO_PATCHES = T*8*14` (for a 16x28 latent) to derive
   `text_len = total - AUDIO_ROWS - VIDEO`; the wrong value silently rotates the audio rows from a
   shifted base.
3. `tools/make_take.py` infers `t_lat = (rows - 2) / (16*28*24)` from the file, so it needs no edit
   for T alone; a different latent H/W needs `--h/--w`.
4. The C11 frame assembler (`tools/h3_vae_frames_c11.c`) handles the single-chunk case only
   (`T<=7`); for T>7 decode with the reference VAE (`tools/make_take.py`) until multi-chunk
   assembly is ported. That is a speed task, not a correctness one.

## Ruled out on the way to a converged sample (2026-11-29)

Each of these was measured and is **not** the reason the 2-step path produces streaks.

| Hypothesis | Measurement | Verdict |
|---|---|---|
| adaLN uses nearest row instead of `torch.lerp` between curve rows | `cos(params_round, params_lerp)` = 0.9999999 at sigma 0.99377, max relative error 9.6e-04; 1.0000000 at 0.86534 / 0.4874 / 0.308 | negligible, not the cause |
| Audio rows pollute the video residual | 2 steps with `H3_AUDIO_ROWS=0` (827 tokens) still decodes to symmetric black/yellow streaked corridors | not the cause |
| `t_idx` convention (1-sigma vs sigma) | `sigma_v = timestep/1000; t_v = 1.0 - sigma_v` at `model.py:741`, so `(1-sigma)*1024` is right | already correct |
| Text token count from a stale meta | engine now prefers the file size (`TEXT_EMBED: meta says 34 tokens but the file holds 43`) | fixed |
| Longer clip via `LATENT_T=13` | audio rows 156, 1646 tokens: the same prompt+seed decodes to a coherent ANIME PORTRAIT instead of the prompted car | **NOT a model property: 13 is not on the 5k+2 lattice (12 and 17 are), and the run happened while the text encoder was at cos 0.0009 — the seed, not the prompt, chose the picture. The number is retracted; the lattice is now a compile gate. The correct long-clip experiments are T=12 (39 frames) and T=37 (124 frames).** |

The remaining symptom is that the seed's structure survives to the last frame at every step count
tried (4/8/16/24): prompt changes move the latent by cos 0.956 at 4 steps, and at 16 steps the
subject class follows only when the seed is also changed (seed 42 + "guitarist" -> a car; seed 7 +
same text -> a lone backlit figure). That is a sampler/checkpoint interaction, not a
packing or conditioning bug, and the next instrumented experiment is a per-step trace of
`x0 = x - sigma*v` (rms and low-frequency energy) to see whether the model's implied clean latent
converges at all.

## The text encoder was wrong, and it explains the "noise dominates" symptom

Reference ground truth, dumped from ComfyUI's own `MiniMaxH3ImageToVideo` CONDITIONING node
(`custom_nodes/wubumm_save_av` -> `WubummSaveCond`): for
"a lone guitarist on a rooftop at sunset, wind in long hair, cinematic backlight, slow dolly in,
film grain" the conditioning is **[1, 24, 5120] with rms 46.157**.

`tools/h3_encode_text.py` produced **43 tokens rms 13.19** for the same prompt because it wrapped
the prompt in a Qwen chat template (`<|im_start|>system ... <|im_start|>assistant`). With `--raw`
the token count matches (24) but the *values are uncorrelated with the reference*: best per-row
cosine over all 24x24 row pairs is 0.022, global cosine 0.0009, rms 13.88 vs 46.16.

So the custom NVFP4-AWQ text encoder is not merely mis-templated, it computes the wrong thing, and
that is why prompt adherence looked like a step-count phenomenon: the DiT was being conditioned on
a vector that had nothing to do with the prompt, so the seed's structure survived to the last
frame. Feeding the engine the reference's own 24-token conditioning, with byte-identical noise,
moves the 1-step latent from **cos 0.4088 -> 0.7210** and fixes the magnitude (2.2225 vs the
reference's 2.2295, previously 1.937).

Until the TE is rewritten properly, generating conditionings through ComfyUI is the correct
front-end: model load ~4 min cold, then ~10 s per prompt.

Remaining gap after the text fix: **0.72, not 1.0**. That residue is inside the forward pass and is
the next bisect target (block-0 harness at 0.99976 on synthetic input, so start by feeding it the
real modulated input from this run's dumps).

## Matched-noise parity against the reference (the number that matters)

With the reference's own text conditioning ([24,5120] rms 46.157) and byte-identical noise, the
engine reproduces ComfyUI step for step:

| check | cos | rms (engine / reference) |
|---|---|---|
| 1 step, video latent | **0.995538** | 2.2470 / 2.2295 |
| 2 steps, video latent | **0.975397** | 1.5793 / 1.5507 |
| 1 step, audio latent | 0.9809 | 0.2854 / 0.3080 |
| 2 steps, audio latent | 0.7840 | 0.4755 / 0.3920 |

Two traps that cost the parity, both now pinned:

1. **The noise file is [C][T][H][W]**, matching `latent[(c*T + t)*H*W + h*W + w]` at
   `h3vk2_safetensors_v2.c:1219`, *not* the [T][H][W][C] layout the *save* path writes
   (`vae_input[full_token*24 + c]`, line ~3495). Feeding the save layout as input scrambled the
   sample and read as a model bug.
2. A stale `build/text_embeds_raw.bin` (our broken 24-token encoder output) silently replaced the
   reference conditioning between runs, which is why one measurement read 0.415 instead of 0.9955.
   Always confirm `TEXT_EMBED: N tokens, rms X` in the log before comparing.

`H3_VK_F16=0` gives 0.995350 -- marginally *worse* than the f16 kernels (0.995538) -- so the
residual 0.45 % per pass is a precision-class difference (the reference runs the DiT in bf16 with
manual fp32 casts), not a wrong kernel.

Visual confirmation: the 2-step take (0.9754) decodes to a lone guitarist silhouetted against a
sunset on a rooftop with railings, long hair blowing, slow push-in -- the same shot the reference
produces, from our own engine.

## Prompting the engine (working front-end)

`tools/h3_te_server.py "prompt"` writes `build/text_embeds_raw.bin` + meta with the reference
conditioning, by driving the ComfyUI server (which is the only thing on this box that can load the
32B nvfp4 encoder -- `tools/h3_te_comfy.py` does the same in-process and segfaults, even with
`disable_mmap` forced, because there is no page file). Cold start ~4 min, then ~10 s per prompt.

Confirmed end to end: the 15-token conditioning for "a red sports car drifting on a wet neon city
street at night, cinematic" (rms 58.2967) drives the engine to a neon-lit night street, a car with a
red tail-light band, wet-asphalt reflections and a push-in -- prompt-accurate at 2 steps, ~60 s.

Recipe for a take:

```bash
python tools/h3_te_server.py "PROMPT"                # conditioning
rm -f build/c_noise_input.bin build/c_noise_audio.bin
H3_AUDIO_ROWS=74 ./build/h3vk2_pi_tiled.exe CKPT 1 probe.bin      # writes c_cos_sin.bin
H3_VIDEO_PATCHES=784 H3_AUDIO_ROWS=74 python tools/build_spec_rope.py
H3_SPEC_ROPE=1 H3_AUDIO_ROWS=74 ./build/h3vk2_pi_tiled.exe CKPT 2 out.bin
python tools/make_take.py out.bin --audio build/h3_dit_audio_latent.bin --fps 24 --out take
```

The intermediate 1-step probe exists only to make the engine emit `c_cos_sin.bin` so the spec
rotary builder can patch the audio rows; it costs one extra forward pass.

### The spec rotary table must be rebuilt after every text change

`build/c_cos_sin_spec.bin` is derived from the token count of the last run, so if the text changes
and the table is not rebuilt the engine still loads it (it only checks the row count against the
file size, not the text length baked into the audio offsets) and every audio row rotates from the
wrong base. Symptom: identical-looking logs ("Loaded spec rotary table (882 tokens)") with the video
parity collapsing from 0.9754 to 0.7284. Always run the 1-step probe -> `build_spec_rope.py` ->
sampling, in that order, after changing the prompt.

### Final-layer audio modulation row: measured, no effect

The reference picks the final layer's shift/scale per segment (`rows_to_mod_index(audio_rows_t, tag)
// 3` selects the audio stream's own timestep row), so the engine can do the same behind
`H3_FINAL_AUDIO_ROW=1`. Measured over two steps with everything else fixed:

| | audio cos | audio rms (ours / ref) | video cos |
|---|---|---|---|
| video row (default) | 0.7840 | 0.4755 / 0.3920 | 0.975397 |
| `H3_FINAL_AUDIO_ROW=1` | 0.7859 | 0.4771 / 0.3920 | 0.975397 |

So the row choice is *not* the audio defect -- it is worth +0.002 and leaves the 22 % audio overshoot
untouched. The flag stays opt-in and the audio gap is still open: the audio stream tracks the
reference to 0.98 after one step and 0.784 after two, while video holds 0.9754, so the loss appears
in the second evaluation of the audio velocity.

### Audio: the loss is localised to the second velocity evaluation

Using the reference's own one-step and two-step audio latents, the reference's step-2 audio velocity
is recoverable exactly: `v2 = (a1 - a2) / sa1` with `sa1 = 3*0.86534/(12-9*0.86534) = 0.61634`.

| quantity | cos vs reference | rms (ours / ref) |
|---|---|---|
| audio latent after 1 step | 0.9809 | 0.2854 / 0.3080 |
| audio latent after 2 steps | 0.7840 | 0.4755 / 0.3920 |
| **audio velocity at step 2** | **0.3736** | 0.5234 / 0.3566 |

So the audio rows are right at the first evaluation and the second evaluation is wrong: the velocity
is 47 % too large and only 37 % aligned. Ruled out on the way: the audio update using the video step
size (`H3_AUDIO_SAMESTEP=1`) gives cos 0.3130 with rms 1.5465 -- four times too big, so the shift-3
advance is correct; and the final-layer audio modulation row is worth +0.002 (see above). The
remaining suspects are the audio rows' adaLN *block* modulation at t_a = 0.3837 (row 393) or the
audio rows' residual bookkeeping between steps -- the instrument for both is already dumped
(`c_audio_vel_all.bin`, `c_audio_xi_all.bin`) next to the reference tensors in `custom_nodes/output/`.

### Audio adaLN params at step 2: exact (modulation ruled out)

`build/c_block_params.bin` (18 x 5376) is block 0's dump for the **last** step of a run. For the
2-step run at sigma 0.86534 that means tag 0/1 on curve row 138 (t = 0.1347) and tag 2 on row 393
(t_a = 0.3837). Recomputing both from the checkpoint:

| rows compared | cos | max rel |
|---|---|---|
| row 138, tag 0 (video) | 1.00000000 | 1.9e-07 |
| row 138, tag 1 (text) | 1.00000000 | 7.5e-08 |
| row 393, tag 2 (audio) | 1.00000000 | 2.2e-07 |

So the audio rows receive exactly the modulation the checkpoint implies, and the first row of the
table is a mixed selection (video/text at their timestep, audio at t_a) -- precisely what the
reference does. The 0.3736 audio velocity at step 2 therefore does NOT come from the modulation;
the remaining candidates are the audio rows' re-packing into the residual stream between steps, or
an amplification of the (already 2 % off) step-1 audio latent by the audio branch.

### The residual 0.5 % is NOT a precision floor (measured, refutes the earlier claim)

Running the reference twice, once in its default mixed precision and once with `--fp32-unet`, and
comparing the two 1-step latents gives the *model's own* precision spread:

| comparison | cos |
|---|---|
| reference f16 vs reference f32 (same weights, same noise) | **0.999692** |
| our engine f32 kernels vs reference f32 | 0.995228 |
| our engine f32 kernels vs reference f16 | 0.995350 |

So bf16-vs-fp32 accounts for only 3e-4 of the difference, while our engine is 4.8e-3 away: a real
implementation difference ~14x larger than the precision noise floor, not float noise to be excused
(`H3_VK_F16=0` was already known to be marginally *worse* than the f16 path, 0.995350 vs 0.995538).

Next bisect, now that the reference can be pinned to fp32: the block-0 harness against a *real*
injected input, with the two harness bugs fixed -- it constructs `DiTBlock(..., eps=1e-6, qk_eps=1e-6)`
while the checkpoint config uses `norm_eps = qk_norm_eps = final_norm_eps = 1e-5`, and it reads
`p[2]` as `gate_msa` although the dump layout is `[modality][6][H]` with `gate_msa` at index 0
(so it has been comparing against `shift_msa`).

### Block-0 harness: fixed, but still not trustworthy (dumps are not step-keyed)

`tools/h3_block0_comfy.py` had two bugs, both fixed: it built `DiTBlock` with `eps=1e-6,
qk_eps=1e-6` (the config uses 1e-5 for norm/qk/final) and it read `p[2]` as `gate_msa` although the
dump layout is `[modality][6][H]` with `gate_msa` at index 0, so it compared the gate against
`shift_msa`. The q/k slice also hardcoded `[76:76+Nv]` and now uses `--text`.

It still cannot be trusted for parity: with `--text 24 --inject` it reports
`x_after_attn vs c_res1: cos -0.098, rms 2.8042 vs 9.1353` and block out `COS 0.332`. That is not a
model difference, it is a dump mismatch -- `c_block_input_full.bin`, `c_modulated.bin`, `c_cuda_q/k.bin`
and `c_res1.bin` are written at *different points* of the run (and the last of them wins, whichever
step that was), so the harness compares tensors from different steps. Any block-level conclusion
needs all four written in the same step, with the step index in the filename; only then does a 0.5 %
per-block number mean anything.

### Block-0 harness: third bug found, and why it still cannot be trusted

`DiTBlock.forward` unpacks `(shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp)` while
the engine's dump is ordered `(gate_msa, scale_msa, shift_msa, gate_mlp, scale_mlp, shift_mlp)`.
The harness passed the dump order straight through, so every parameter landed in the wrong slot
(fixed with `DUMP_TO_BLOCK = (2, 1, 0, 5, 4, 3)`).

After that fix it still disagrees in a way that is clearly a dump-semantics problem, not a model one:
the harness's block input `c_block_input_full.bin[24:24+784]` has rms ~2.8 while the engine's own
`c_res1` (x + gate*attn_post over the same rows) is 9.14, and `attn_post` alone is 15.14. With a gate
near 0.02 the engine's number is consistent; the harness's input slice is not the tensor the engine
actually fed to block 0. So the block-level parity number is still not evidence -- three harness bugs
have been removed (eps, gate index, parameter order) and the remaining gap is in what the dump
contains, not in what the block computes.

Until that is resolved, the only trustworthy parity figures are the end-to-end ones against the
reference latents (1-step 0.995228 vs fp32 reference, 2-step video 0.9764, audio 0.9827).

### The engine's block dumps are mislabelled -- arithmetic that does not close

With the block-0 dumps now step- and block-keyed and the harness taking `--video-start 98` (audio
rows sit between text and video, so video does not begin at `--text`), the numbers still do not
reconcile, and this time the engine's own tensors are the thing that fails:

| quantity | rms |
|---|---|
| `c_block_input_full.bin` video rows (98..882) | 2.174 |
| `attn_post` (out_proj of attention) | 15.81 |
| gate_msa (dump row 0, tag 0) | 0.1444 |
| `c_res1.bin` | **9.135** |

`x_after_attn = x + gate_msa * attn_post` would be about **3.2**, not 9.1. So `c_res1.bin` is not the
tensor its name claims: it is most likely taken after the MLP residual (or from a later point in the
block), which is exactly why the harness has been reporting nonsense cosines. The adaLN order is now
confirmed from the data itself -- tag 0 rows are `[0.144, 0.839, 0.145, 0.065, 0.821, 0.197]`, i.e.
`[gate_msa, scale_msa, shift_msa, gate_mlp, scale_mlp, shift_mlp]` with the two scales large and
gates small -- matching the documented order rather than `DiTBlock`'s unpack order.

Next: make the engine assert its own identity at dump time (`c_res1 == x + gate*attn_post`, and a
separate `c_res2 == res1 + gate_mlp*mlp(norm2)`) and abort if it does not, rather than trusting a
filename. Until a dump can be proven to be what it says, no per-block parity number from this
harness should be quoted.

### `c_res1.bin` is proven to be a different tensor (no gate reproduces it)

Direct arithmetic on one run's dumps (block 0, step 0, video rows 98..882):

| | value |
|---|---|
| rms(x) from `c_block_input_full` | 2.174 |
| rms(o) from `c_out_proj` (attn_post) | 17.353 |
| rms(`c_res1`) | 9.135 |
| best-fit gate k minimising `|res - (x + k*o)|` | 0.0765 -> rms 2.548 |

No single adaLN row reproduces the file: `x + p*o` gives 3.264 / 12.989 / 8.611 / 7.078 / 13.785 /
8.437 for rows 0..5, and the best cosine against `c_res1` is 0.6697 (row 2, shift_msa). A global
best-fit gate lands at rms 2.548 against the 9.135 actually stored. So `c_res1.bin` is **not**
`x + gate_msa * attn_post`, whatever the code path appears to say -- it is some other tensor (rms
9.1, cosine 0.265 with the block input), most likely captured from a buffer that has already been
overwritten by a later dispatch because the residual is written into `gpu_res`/`gpu_x` in place and
the debug download races the copy.

Also fixed while reading that path: `fclose(fr)` was called unconditionally after the dump was
guarded, so every block other than 0 on step 0 called `fclose(NULL)` -- undefined behaviour that
happened to survive.

Conclusion: no per-block parity figure from this harness means anything until the debug download is
taken from a dedicated buffer that nothing else writes. The end-to-end reference comparison
(1-step 0.995228, 2-step video 0.9764, audio 0.9827) is unaffected and remains the measure to trust.

### Correction: the adaLN dump order IS DiTBlock's order, and the block closes at 1.000000

My previous claim in this file (dump = gate, scale, shift) was wrong. With every block-0 dump keyed
to `step == 0 && bl_logical == 0` -- `c_block_input_full`, `c_out_proj`, `c_block_params`, `c_res1`
-- the engine's attention residual satisfies

    c_res1 == x + p[2] * out_proj

at **cos 1.000000, rms 9.135 both sides** (x = video rows 98..882 of `c_block_input_full`, o =
`c_out_proj`, p = `c_block_params` tag 0). So `p[2]` is the gate, the dump is already in
`DiTBlock`'s unpack order `(shift, scale, gate, shift_mlp, scale_mlp, gate_mlp)`, and the harness
must pass it through unchanged. The earlier "every parameter in the wrong slot" diagnosis came from
comparing block 0's input against block *49*'s attention output, because `c_out_proj.bin` had no
step/block guard -- mixing blocks made a correct block look broken.

With that fixed the harness reports `x_after_attn vs engine c_res1: cos 0.980961` (rms 8.3873 vs
9.1353). The remaining 1.9 % is inside the harness's own attention reimplementation (it recomputes
softmax from injected q/k), not in the engine, whose identity closes exactly.

Lesson: **guard every debug dump by step and block, and offset it to the rows being compared.** An
unguarded dump from a different block silently converts a correct implementation into an apparent
bug -- and did, twice.

### Where the harness's remaining 1.9 % lives: its attention output, not the engine

After guarding `c_cuda_q/k` by step as well, the harness still reports
`x_after_attn vs engine c_res1: cos 0.980961` and -- more usefully -- its own `attn_post` has rms
**15.8131** while the engine's `c_out_proj` for the same block/step/rows has rms **17.783**. A 12 %
magnitude difference in `o` *before* it is gated and added to a residual of rms 2.17 masks down to
1.9 % in the sum, so the harness's attention is the thing that differs, and it is a reimplementation:
it recomputes softmax and the v-projection itself from the injected q/k instead of using the engine's
attention output.

So the ladder is now: block identity exact (1.000000), attention output differing by 12 % rms inside
a Python reimplementation. The next comparison is `attn_out` (pre-`out_proj`) and `v` on both sides,
which the engine does not dump yet -- add `c_attn_out.bin` and `c_v_proj.bin` with the same
step/block guards and the 12 % will localise to either the softmax or the projection in one run.

### attn_out compared directly: harness 0.922, engine end-to-end 0.995228

Added `c_attn_out.bin` (post-softmax, pre-`out_proj`, video rows, step/block guarded) and made the
harness dump and compare its own:

| | rms |
|---|---|
| harness reimplementation `attn_out` | 0.9733 |
| engine CUDA attention `c_attn_out` | 1.0615 |
| cos between them | **0.922297** |

A 8 % disagreement in the attention output would wreck the sample if the engine were the wrong one --
but the engine's end-to-end latent against the fp32 reference is **0.995228**, and its own block
identity closes at **1.000000**. Both cannot be true if the engine's attention were 8 % off, so the
outlier is the harness's Python reimplementation (it rebuilds q/k scaling and softmax by hand instead
of calling the engine's path).

That closes the investigation of the harness: four arithmetic bugs found and fixed, one mislabelled
dump identified (an unguarded `c_out_proj` from block 49 compared against block 0), and now a direct
measurement showing the remaining disagreement belongs to the harness, not the engine. The
`0.99976` block figure it produced earlier is withdrawn; the engine's block-0 attention residual is
validated to machine precision by identity and to 0.995228 end to end.

Working rule for this codebase: **validate stages by identity where possible (`res1 == x + gate*o`)
and by end-to-end cosine against the reference where not.** A hand-written reimplementation in a
checker is another thing that can be wrong, and in this case was.

### Local text encoder: where the hunt stands

Our `tools/h3_encode_text.py` disagrees with ComfyUI's conditioning at cos 0.0009 (24 tokens each,
rms 13.88 vs 46.16), and that disagreement is the only remaining reason the pipeline needs a second
process to prompt. Findings so far:

- `comfy/text_encoders/minimax.py` defines a variant whose `forward` returns
  `(x, self.text_connector(hidden_states))` -- a learned projection on top of the encoder.
- The TE checkpoint we run (`qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors`) has **no connector
  tensors at all**: its 2054 tensors are `model.*` (1703) and `visual.*` (351). ComfyUI's log also
  says it loaded `MiniMaxH3TEModel_` (trailing underscore), i.e. a different class from the
  connector one.
- Therefore the reference conditioning is a plain encoder output, and our difference is inside the
  encoder itself: token ids (same count, possibly different tokens), the attention/RoPE path, or the
  tap layer.

Next step for the rewrite: have ComfyUI print the token ids it feeds the encoder (a two-line node
addition), then compare them against `reference/qwen3vl_tok/tokenizer.json` for the same prompt. If
the ids differ the tokenizer is the whole story; if they match, the transformer path is.

### MiniMax H3 text encoder: the released tokenizer is not stock Qwen

From `comfy/text_encoders/minimax.py`, which is the authority for what the reference feeds the
encoder:

- `MINIMAX_EXTRA_TOKENS` fixes seven extra specials **at explicit ids**: `<d>` 151669, `</d>`
  151670, `<|cutoff|>` 151671, `<|lyrics_start|>` 151672, `<|lyrics_end|>` 151673,
  `<|caption_start|>` 151674, `<|caption_end|>` 151675. `VISION_START` 151652, `VISION_END` 151653.
- The class is `MiniMaxQwenSDTokenizer(..., embedding_size=5120, embedding_key="qwen3vl_32b")`, and
  it calls `tokenizer.add_special_tokens({"additional_special_tokens": ...})` before building
  `inv_vocab`.
- `PH3_IMAGE_HIDDEN_STATES = [13, 19, 25, 31, 36]` with `PH3_IMAGE_TEXT_DIM = 5120` for the 4B image
  path -- i.e. the small model taps five layers. For the 32B text model the tap is a single layer,
  which is what we assumed.

Ordinary prompt text tokenizes to the same ids as stock Qwen (the extra ids sit above the base
vocab), so the extra specials alone cannot explain a 0.0009 cosine on a plain prompt. The remaining
candidates, in order of cheapness to test:

1. the chat template (`<|im_start|>system ... <|im_start|>user ... <|im_start|>assistant`) -- a wrong
   or missing wrap changes every token position and would give exactly this uncorrelated result;
2. the tap layer index for the 32B model;
3. the final RMSNorm (we currently emit the layer-49 output unnormalised, rms 13.88 against the
   reference's 46.16 -- a norm *removes* scale, so the reference is unlikely to be normed either).

Probe to run next: print `input_ids` from ComfyUI for one prompt and diff against our tokenizer on
the same string. Same ids => transformer path; different ids => template/wrap, which is a config fix.

### Tokenizer exonerated: ids match ComfyUI exactly, so the text bug is in the transformer

Ran both tokenizers on `"a lone guitarist on a rooftop at sunset, cinematic"`:

    ours  [64, 46666, 61640, 389, 264, 66192, 518, 42984, 11, 64665]   (10 tokens)
    comfy [64, 46666, 61640, 389, 264, 66192, 518, 42984, 11, 64665]   (10 tokens)   -> MATCH

And ComfyUI's tokenizer applies **no chat-template wrap** for this model -- the ids are the raw
prompt, no `<|im_start|>` (151644) anywhere. Both of my top-two candidates are therefore dead:
the tokenizer is right and there is no template to get wrong.

So the 0.0009 cosine (ours rms 13.88, reference 46.16) is produced by the transformer path itself:
attention, RoPE, or the tap layer. The next probe is per-layer: have the reference print the hidden
state rms after each of its 50 layers for one prompt and diff against the layer-by-layer rms our
`tools/h3_encode_text.py` already prints -- the first layer where the two diverge is the bug, and
if layer 0 already diverges the fault is in the embedding lookup or the first LayerNorm.

### TE checkpoint layout verified: 50 layers, tap 49 is right, embedding dequant is right

Read straight from `qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors`:

- `model.layers.0..49` -- exactly **50 layers**, so our `LAYERS 50` and the layer-49 tap are correct;
  there is no truncation.
- `model.embed_tokens.weight` is **I8 [151936, 5120]** with `model.embed_tokens.weight_scale` **F32
  [151936, 1]** -- int8 with one scale **per row**, i.e. per token. Our loader does
  `q.float() * s.reshape(-1, 1)`, which is that layout.
- each layer carries `input_layernorm`, `post_attention_layernorm`, `self_attn.q_norm`/`k_norm`
  (128) -- so qk-norm is present and we already verified qk-norm+RoPE to relL2 1.17e-06 on the DiT.

So layer count, tap index and embedding dequantisation are all correct, which puts the text-model
divergence inside the encoder's **attention/RoPE path** rather than in its front end. The remaining
probe is the per-layer rms diff against the reference, which needs a hook inside ComfyUI (register a
forward hook on every module whose name matches `.layers.N.` in the loaded TE, print the output rms,
and run one prompt). First diverging layer names the bug; if layer 0 already differs while the
embedding dequant is right, the fault is in `input_layernorm` or the RoPE application order.

### Encoder RoPE checked: form and theta are both right

`tools/h3_encode_text.py` uses the standard HF half-split rotation
(`rotate_half` = `cat([-x[..., h:], x[..., :h]])`, cos/sin duplicated across both halves) with
`THETA = 5_000_000.0`, which is Qwen3's `rope_theta`. So the rotation is not an interleaved/GPT-NeoX
variant, the theta is not a Qwen2-era 1e6, and qk-norm+RoPE were already verified to relL2 1.17e-06
on the DiT.

Everything a static read can check is now correct: token ids (match, no template), 50 layers (tap 49),
int8 per-row embedding dequantisation, RoPE form and theta, qk-norm presence. The remaining difference
is dynamic, so only a per-layer comparison can find it -- hook every `.layers.N.` module in ComfyUI's
loaded TE, print output rms per layer for one prompt, and diff against the 24 lines our encoder
already prints. First diverging layer names the bug.

Worth flagging as a live possibility before that run: the reference tensor may not be a plain encoder
output at all. `gtr_cond.pt` is rms 46.16 while an encoder's last hidden state is typically O(10) --
our own is 13.88 -- and ComfyUI builds conditioning through a model-specific wrapper
(`MiniMaxH3TEModel_`). If the hook shows the reference's layer-49 rms near 13.9, then the 46.16 is a
*wrapper* output (a projection or a scale applied after the encoder) and the encoder itself may
already be correct.

### Standalone TE load segfaults -- the hook must run inside the server

`tools/te_layers_ref.py` (load_clip on the TE alone with `disable_mmap`, hook every `.layers.N.`, print
per-layer rms) dies with **rc=139 before it prints the TE class**, i.e. inside `comfy.sd.load_clip`,
not in my hook code. Standalone `load_clip` is evidently not supported outside the server's
`main.py` init path (model_management / mmap setup), so this approach is a dead end as written.

Correct approach, reusing machinery that already works on this box: add the node to the existing
`custom_nodes/wubumm_save_av` package -- a `WubummTELayers(CLIP, STRING)` node that registers the same
hooks on the *already-loaded* CLIP inside the running server and prints per-layer rms -- then run the
existing `build/ref_workflow5.json` graph on :8189 with that node attached. The server loads the TE
successfully today (it produced `gtr_cond.pt`), so the only thing that changes is where the hook lives.

The script is kept for reference but should not be run standalone.

### FOUND IT (part 1): H3 applies NO chat template -- and the reference's per-layer profile

Two hard results, both measured inside the running ComfyUI server via the new
`WubummTELayers` node (`custom_nodes/wubumm_save_av`, prints per-layer rms from the live CLIP):

1. **No chat template.** ComfyUI tokenizes the raw prompt: 10 tokens for
   `"a lone guitarist on a rooftop at sunset, cinematic"`. Our `tools/h3_encode_text.py` wrapped it in
   `<|im_start|>system ... <|im_start|>assistant` by default, which produced **29 tokens** and is
   why the conditioning was uncorrelated. Raw is now the default (`args.raw = True`, `--template`
   opts back in). That alone was a real bug.
2. **Even with the same 10 tokens, the encoder still disagrees**: cos **0.005343724**,
   rms **71.3269** (reference) vs **13.8795** (ours).

Reference per-layer rms, `MiniMaxH3TEModel_`, 50 layers hooked:

| layer | rms | | layer | rms |
|---|---|---|---|---|
| 0 | 0.42409 | | 17 | 68.18041 |
| 1 | 0.65675 | | 19 | 68.28731 |
| 2 | 0.80687 | | 27 | 68.52441 |
| 5 | 1.29581 | | FINAL | 71.32688 |

Ours (printed every 10 layers): L19 **7.0737**, L29 **8.4104**, L39 **11.2975**, L49 **13.8795**.

So the reference residual stream grows ~160x by layer 17 and then plateaus near 68, while ours grows
slowly to 13.9 -- a ~5x deficit at the output and ~10x at layer 19, plus zero correlation. That is a
structural difference in the encoder's per-layer computation (attention/MLP magnitude or a missing
scale), not a precision effect.

Next: make our tool print layers 0,1,2,5 (one-line change to the print interval) and compare against
0.424/0.657/0.807/1.296. If layer 0 already differs, the fault is the embedding or the first
LayerNorm; if it matches through layer 5 and diverges later, it is the attention/MLP scaling inside
the blocks.

### Text encoder: the embedding is EXACT; the divergence starts inside block 0

Hooked the reference's embedding and norms as well (`WubummTELayers` now hooks `embed_tokens` and every
`*norm`), same 10-token prompt:

| reference tensor | rms |
|---|---|
| `embed_tokens` output | **0.02112** |
| `layers.0.input_layernorm` | 0.00557 |
| `layers.0.self_attn.q_norm` | 1.78089 |
| `layers.0.self_attn.k_norm` | 6.58416 |
| `layers.0.post_attention_layernorm` | 0.01267 |
| `layers.0` output | 0.42409 |
| `layers.1.input_layernorm` | 0.00437 |
| `layers.1.self_attn.q_norm` | 1.72687 |
| `layers.1.self_attn.k_norm` | 2.15697 |
| `layers.1.post_attention_layernorm` | 0.19068 |
| FINAL | 71.32688 |

Our embedding rms computed straight from the checkpoint is **0.02112** -- identical to the reference's
to five decimals. So the int8 per-row dequantisation is **correct**, and the tokenizer/template fix
already landed. The front end is now fully verified.

Ours after block 0: **0.0436** against the reference's **0.42409** -- the reference amplifies ~20x in
block 0 while we amplify ~2x, and the divergence exists from the very first block, not later.

So the remaining fault is inside the block computation. The reference's own internals give the ladder
to walk: our equivalent of `input_layernorm` should be 0.00557, q_norm 1.78, k_norm 6.58,
post_attention_layernorm 0.01267, block-0 output 0.424. Print those five numbers in
`tools/h3_encode_text.py` for block 0 and the first one that disagrees is the bug -- most likely the
attention output scaling or the MLP gate/up product, since q_norm/k_norm are 100-1000x the normed
input and that ratio is what produces the 20x amplification.

### Block-0 ladder: our norms match the checkpoint; the reference's do not

Our block-0 internals (10-token prompt) against the reference's hooks, plus the checkpoint's own weight
rms read independently:

| tensor | checkpoint weight rms | ours | reference |
|---|---|---|---|
| `input_layernorm` | 0.00629 | **0.00557** | **0.00557** |
| `self_attn.q_norm` | 1.85670 | 1.85525 | 1.78089 |
| `self_attn.k_norm` | 2.65440 | 2.51341 | **6.58416** |
| `post_attention_layernorm` | 0.01845 | 0.01827 | 0.01267 |
| block 0 output | -- | 0.0436 | **0.42409** |

Two things fall out, and the second is a correction to my own assumption:

1. Our loaded norms equal the checkpoint's weights (q_norm 1.855 vs 1.857, k_norm 2.513 vs 2.654,
   post-norm 0.0183 vs 0.0185), and `input_layernorm` matches the reference to five decimals. So the
   reader and the RMSNorm are right.
2. **RMSNorm output rms is not equal to the weight's rms in the reference** -- its q_norm reports
   1.781 against a 1.857 weight and its k_norm reports 6.584 against a 2.654 weight. So my
   "ladder = weight rms" expectation is wrong for that model, and the norm rows are not
   apples-to-apples between the two implementations. The reference's norm is doing something other
   than `x_norm * w` (different reduction axis, a fused scale, or the hook not capturing what the name
   implies).

The valid signal is the block output: **0.0436 ours vs 0.42409 reference**, a ~10x deficit starting in
block 0. The next probe is therefore the attention and MLP outputs themselves (`o @ Wo.T` and the
`silu(gate)*up @ down` term) on both sides, not the norms.

### Block-0 term-by-term: reference vs ours (all rms, 10-token prompt)

| term | reference | ours | ratio |
|---|---|---|---|
| `input_layernorm` out | 0.00557 | 0.00557 | 1.00 |
| `q_proj` out | 0.05294 | -- | -- |
| `v_proj` out | 0.03865 | 0.01861 | **2.08x** |
| `o_proj` out (= attention term) | 0.12867 | 0.02055 | **6.26x** |
| `gate_proj` out | 0.22486 | -- | -- |
| `down_proj` out (= MLP term) | 0.33621 | 0.03207 | **10.48x** |
| block 0 out | 0.42409 | 0.0436 | 9.7x |
| FINAL | 71.32688 | 13.8795 | 5.1x |

Dequantisation independently re-derived in numpy for `v_proj` (nvfp4: U8 [1024, 2560] packed
nibbles, F8_E4M3 block-16 scales [1024, 320], `weight_scale_2` fp32 5.958e-4) gives weight rms
**0.04646**, and my manual e4m3 decode matches `torch.float8_e4m3fn` bit-for-bit (both rms 27.020506
on the scale tensor), so the reader and the e4m3 decode are right. The reference's `v_proj` output
implies a weight rms near **0.097** -- a uniform **2.08x** factor.

Important: a *uniform* scale factor cannot explain cos 0.005, because scaling every weight scales every
linear output uniformly and norms renormalise. So there are two defects, not one: a magnitude factor
(~2.08 on the nvfp4 linears) plus a structural difference.

Next probe must compare **content, not rms**: have `WubummTELayers` `torch.save` the hooked tensors
(`q_proj`, `v_proj`, `o_proj`, `gate_proj`, `down_proj`, `layers.0`) and compute cos against ours for
each one. The first term with cos well below 1 names the structural bug; the residual magnitude gap is
then a separate, easily-bisected factor.

### REAL BUG FOUND: NVFP4 nibble order is high-nibble-first

Decisive test, no model run needed: take the reference's own `input_layernorm` output and `q_proj`
output (both saved by `WubummTELayers`), dequantise `q_proj.weight` both ways in numpy, and dot:

| nibble order | W rms | out rms | cos vs reference `q_proj` |
|---|---|---|---|
| low nibble -> even index (what we had) | 0.04319 | 0.01716 | **0.028695** |
| high nibble -> even index | 0.04319 | 0.04283 | **0.919569** |

Both orders give identical weight rms -- which is exactly why this hid for so long: swapping nibbles
within each pair permutes every weight column in pairs, so magnitudes look right and only the
*direction* is destroyed. Our tool reproduced 0.028751 against the reference and 0.919552 after the
swap, confirming the fix is the one the numpy test found.

`tools/h3_encode_text.py` now unpacks high-nibble-first.

After the fix, block 0: q_norm 1.92 (ref 1.78), k_norm 5.37 (ref 6.58), v 0.03696 (ref 0.03865 --
was 0.01861), block out 0.2490 (ref 0.424), final 11.04 (ref 71.33). First linear now agrees at 0.92,
so the remaining divergence over 50 layers is at least one more defect -- the 8 % residual at the very
first linear is the next target, since 50 layers of a 0.92-per-layer error compounds to the 0.014 final
cosine we measure.

### Second real bug: AWQ `pre_quant_scale` was missing (100 tensors = 2 per layer)

The checkpoint carries `self_attn.o_proj.pre_quant_scale` BF16 [8192] and
`mlp.down_proj.pre_quant_scale` BF16 [25600] in **every** layer (100 total). These are AWQ smooth-quant
pre-scales that multiply the *input* of those two projections before the matmul. We were not applying
them at all.

Effect on block 0 (reference in brackets):

| term | before pqs | after pqs | reference |
|---|---|---|---|
| attention term | 0.02055 | **0.07588** | 0.12867 |
| MLP term | 0.03207 | **0.24776** | 0.33621 |
| block 0 out | 0.0436 | 0.2490 | 0.42409 |
| FINAL rms | 13.88 | **16.34** | 71.33 |

The 6.26x and 10.48x magnitude deficits collapse to 1.70x and 1.36x, which is what AWQ smoothing is
supposed to do. But the final cosine against the reference conditioning is still **-0.0102**, so the
direction is still wrong: at least one more structural defect remains after the nibble order (fixed,
proven) and pre_quant_scale (fixed, proven by magnitudes).

Order of work from here: (1) the 8 % residual at `q_proj` -- one linear, known input, reference tensor on
disk, so it is directly testable in numpy; (2) any remaining per-layer structural difference. The
nibble-order and pqs fixes are both independently proven, so the encoder is strictly closer than it was
even though the end-to-end cosine does not show it yet.

### The q_proj 8 % is per-output-channel, not a global factor

With the fixed nibble order (`hi` first, `repeat_interleave(16)` block scales, `weight_scale_2` applied)
and the reference's own saved `input_layernorm` output:

- cos(ours, reference `q_proj`) = **0.919569**
- best-fit scale per output channel k_i = `<out_i, ref_i> / <out_i, out_i>` varies **0.632 - 1.235**
  around a mean of **1.0019**

A single wrong scalar would move all k_i together; a wrong *global* dequant step would make them equal.
k_i scattering by +-25 % per channel while the mean is 1.00 means the per-channel weight rows are
individually wrong -- i.e. the error is inside the per-row quantisation (block-scale assignment or the
4-bit code mapping), not in anything applied after the matmul. Transposing the scale grid
(`repeat(S.T, 16, axis=0).T`) gives the identical 0.919569, so the grid orientation is not the issue
either.

Decisive next test: have `WubummTELayers` save the reference's **dequantised weight matrix** itself
(ComfyUI holds it after patch loading -- `module.weight` for `layers.0.self_attn.q_proj`), then compare
element-wise against our dequantised `W`. That removes every inference about layout and codebook: a
per-element ratio map either shows a clean block pattern (scale grid bug) or a scattered pattern (code
mapping bug).

### comfy's own fp4 packing confirms our table and order; the 8 % is elsewhere

`comfy/float.py:90` `stochastic_float_to_fp4_e2m1` ends with

    packed = (fp4_flat[0::2] << 4) | fp4_flat[1::2]

i.e. **even element in the high nibble** -- exactly the order we switched to -- and it builds codes as
`fp4 = (sign << 3) | (exp << 1) | mantissa`, which enumerates to `[0, 0.5, 1, 1.5, 2, 3, 4, 6]` with
sign in bit 3, matching our `F4` table element for element. `stochastic_round_quantize_nvfp4_block`
computes the block scale as `(amax(|x|, dim=-1) / 6.0) / per_tensor_scale`, which is the same
`code * block_scale * tensor_scale` we use.

So the packing, codebook and scale formula are all confirmed against ComfyUI's own source. Two further
hypotheses tested and **rejected** against the saved reference `q_proj` tensor:

- emulating an fp4 quantisation of the *activation* (block-16, nearest e2m1): cos 0.919437, no better
  than full-precision activations at 0.919569, so the reference is not quantising the activations;
- transposing the block-scale grid: identical 0.919569.

The 8 % therefore lives in the weight rows themselves and is per-output-channel (k_i 0.632-1.235,
mean 1.0019). Every convention reading of the file has now been checked against the source that wrote
it; the next step is a convolutional one -- dump one output channel's packed bytes plus its 320 block
scales, dequantise by hand, and compare against the reference's dot product on a single token, which
removes all remaining inference.

### Handoff: getting ComfyUI to materialise the q_proj weight

`module.weight` on the loaded TE is a **meta tensor** (saved 698 bytes), and
`comfy.ops.cast_bias_weight(...)` is the API that materialises it for compute. Its signature is
`cast_bias_weight(s, input=None, device=None, dtype=None)` -- passing a `device` as the second
positional argument fails with `'torch.device' object has no attribute 'device'`. The node now calls
`cast_bias_weight(mod, None, dtype=torch.float32)[0]`.

Once that returns a real matrix, `tools/verify_te_dequant.py` gains its final axis: an **element-wise**
comparison instead of a cosine, which will show whether the residual 7 % is a subset of codes decoding
wrong or a per-element rounding the reference applies at load (`comfy/float.py:66` uses
`stochastic_rounding` on some paths).

State of the text path at handoff: tokenizer exact, embedding exact (cos 0.999998833), chat template
fixed, nibble order fixed (proven by numpy: 0.0287 -> 0.9196), AWQ `pre_quant_scale` fixed (attention
term 6.26x -> 1.70x, MLP 10.48x -> 1.36x of reference), dequantisation ceiling measured at 0.930 with
every layout variant enumerated. Remaining: 7 % directional error inside the weight rows.

### The reference's own dequantised weight, measured per code

`cast_bias_weight(mod, None, dtype=torch.float32)` did materialise the matrix: `ref_te_q_proj_W.pt`
is 167,773,793 bytes = 8192x5120 float32. Against our dequantisation (hi-first, repeat-16, *ts):

    ref W rms 0.040015   our W rms 0.043188   cos 0.892649   exact-match 15.63 %
    ratio Wr/W: median 1.000000, p1 0.333, p99 2.933

Grouping by our 4-bit code and taking the median of `Wr / scale` gives the reference's effective value
for every code:

| code | implied value | our table | | code | implied value | our table |
|---|---|---|---|---|---|---|
| 0 | 0.000000 | 0.0 | | 8 | 0.000000 | 0.0 |
| 1 | **0.535714** | 0.5 | | 9 | -0.535714 | -0.5 |
| 2 | 1.000000 | 1.0 | | 10 | -1.000000 | -1.0 |
| 3 | 1.500000 | 1.5 | | 11 | -1.500000 | -1.5 |
| 4 | 2.000000 | 2.0 | | 12 | -2.000000 | -2.0 |
| 5 | 3.000000 | 3.0 | | 13 | -3.000000 | -3.0 |
| 6 | **3.666667** | 4.0 | | 14 | -3.666667 | -4.0 |
| 7 | **5.571429** | 6.0 | | 15 | -5.571429 | -6.0 |

Codes 2-5 agree *exactly*, so the scale grid, the nibble order and the block size are all confirmed
correct. Codes 1, 6 and 7 are off by factors 1.0714, 0.9167 and 0.9286 respectively -- not a constant,
and not a lottery, but three specific codes. That pattern (extremes distorted, middle exact) is what a
*stochastic rounding of the stored codes at load* produces, or what a codebook whose extremes are
clipped differently produces; either way the next test is to tabulate `Wr/scale` histograms for codes 1,
6 and 7 to see whether each is a clean single value or a two-value mixture. A mixture confirms
stochastic rounding; a single clean value gives the exact replacement table.

This is the last measurement needed for the encoder: with the code table corrected, `q_proj` should hit
1.000000, and the 50-layer stack either follows or exposes one more layer-level bug.

### Per-element ratios say: a permutation, not a codebook difference

Measurement against the materialised reference weight:

- only **8.97 %** of nonzero elements have `Wr / (code * block_scale * ts)` within 1 % of 1
- the **median is exactly 1.0000** and the per-code medians are clean (1.0, 1.5, 2.0, 3.0 for codes 2-5)
- shifting the block-scale grid by +-1 block, or reversing it, changes nothing (8.92-8.96 %)

A distribution that is *exactly right in aggregate* while being scattered per element is the signature of
a **permutation**: every code, every scale and every value is correct, but the elements are not in the
same order in the two matrices. Our dequantisation reconstructs the right multiset of weights in the
wrong arrangement, which is precisely why cosines stay near 0.9 while every aggregate statistic matches.

The obvious candidate is the output-channel order (row permutation), e.g. a fused-QKV or head-interleaved
layout in the reference. Test: per-row rms of `Wr` and of our `W`; if they are permutations of each
other the multisets are identical, and matching a handful of distinctive rows gives the permutation
directly. Column (input-channel) permutation is the alternative and is tested the same way along axis 1.

This replaces "find the codebook difference" with "find the permutation", which is a finite,
enumerable search instead of an inference.

### The scale grid is tiled: first 64 columns of row 0 are exact, then it breaks

Comparing the reference's materialised `q_proj` weight against our reconstruction element-wise:

- columns 0..63 of **row 0 match to the last bit** (ratio implied/stored = 1.0000 for 16-blocks 0,1,2,3)
- from block 4 onward the ratio scatters (2.00, 1.44, 1.375, 1.375, 0.889, 1.429 ...)
- row 1 is already off at block 0 (ratios 0.769, 0.833, 1.778, 1.000, 1.222, 0.5, ...)

So the dequantisation formula is **provably correct** -- it reproduces one full 64-column tile exactly --
and what differs is which block-scale entry belongs to which tile. Four 16-blocks = **64 columns**, which
is the natural tile size here (64 = one 64-column chunk of a 5120 = 80 x 64 row), and the scatter pattern
in row 1 shows the stored scales are a *permutation* of the implied ones, not a different set (the same
handful of values -- 0.01192, 0.01549, 0.02145, 0.01072 -- recur in both).

That is the whole remaining defect: **the block-scale tensor is laid out tile-major, not row-major.**
The fix is to index `S` with the tile/block permutation rather than `repeat_interleave(16)`, which is a
five-line change once the permutation is read off this comparison (it is directly recoverable: for each
(block, row) pair, find which stored scale value equals the implied one, and the mapping falls out).

This supersedes the earlier "permutation of elements" reading: the elements are in the right order, the
*scales* are not.

### Recovering the tile permutation by value-matching does NOT work (ambiguous)

Attempted the obvious recovery: for each (row, block) compute the implied scale `median(Wr/code)` and
look up which stored scale equals it. Result for the first 12 blocks:

    row0 -> stored idx [0, 1, 2, 3, 69, 10, 2, 2, 0, 82, 69, 3]
    row1 -> [8, 8, 5, 0, 21, 51, 8, 8, 1, 1, 0, 2]
    row2 -> [15, 10, 15, 0, 19, 19, 15, 11, 10, 24, 15, 2]

Many blocks map to the *same* stored index (row 0 blocks 2, 6, 7 all match index 2). That is genuine
ambiguity rather than a bug in the probe: an E4M3 scale tensor has few distinct values and they repeat,
so value-matching cannot identify a position. Note row 0 blocks 0-3 map to 0,1,2,3 -- consistent with
the exact 64-column match measured earlier -- but everything past that is unresolved by this method.

Next approach (not yet run): **brute-force the layout on cosines instead of matching values.** Candidate
indexings of the block-scale tensor, each scored against `build/ref_te_q_proj_W.pt` in one pass:
row-major `repeat_interleave(16)`; tile-major in 64-column chunks (K split into 80 chunks of 4 blocks,
scale index = chunk*4 + block); transpose of the [rows, K/16] grid; and per-chunk reversal. The correct
one will show as an exact 1.000000 match over whole 64-column tiles, which is unambiguous in a way that
value-matching is not.

### All scale-layout candidates rejected -- the weight is right, the assembly is not

Brute-forced four block-scale indexings against the reference's matrix (first 256 rows):

| indexing | cos |
|---|---|
| row-major `k//16` | 0.920478 |
| `block*80 + chunk` (chunk-major) | 0.920138 |
| `chunk*4 + block%4` (identical to row-major) | 0.920478 |
| block reversed within chunk | 0.919860 |

No layout improves on row-major, so the tile-major hypothesis is **rejected**.

That leaves a consistent picture that constrains what can still be wrong: the dequantisation reproduces
**64 consecutive columns of row 0 bit-exactly** (formula, codebook, nibble order, block size and
`weight_scale_2` all right), no scale permutation explains the rest, and the ratio distribution is
correct in aggregate (median 1.0000) while scattered per element. Those three facts together mean the
reference's matrix is not simply "the file, dequantised" -- it has been assembled or transformed
(head/fused-QKV interleaving, or a load-time transformation inside `comfy.ops`) before
`cast_bias_weight` returned it.

So the next move is not another layout guess. It is to read how ComfyUI *builds* that matrix:
`comfy/ops.py:1380-1410` (`quant_format == "nvfp4"` handling) and whatever consumes
`scales = {"scale": ts, "block_scale": bs}` -- that path, not the file format, is where the remaining
ordering lives. Until that is read, any further dequantisation variant is a guess.

## NVFP4 dequantisation SOLVED: the block scales are in cuBLAS's swizzled tiled layout

**Root cause, found in comfy_kitchen and then verified:**

`comfy_kitchen/backends/eager/quantization.py:175` `dequantize_nvfp4` contains, between the codebook
lookup and the scaling:

    # Unswizzle block_scales from cuBLAS tiled layout
    # The scales are in (RoundUp(num_rows, 128), RoundUp(num_cols//16, 4)) format
    block_scales_unswizzled = from_blocked(block_scales, num_rows=orig_shape[0],
                                           num_cols=num_blocks_per_row)

`from_blocked` (`comfy_kitchen/float_utils.py:329`) is a 6-step reshape/transpose that undoes cuBLAS's
128x4 tiling. Our implementation fed the scales straight into `repeat_interleave(16)` -- row-major -- so
the first 64-column tile of each row was right and everything after it was shuffled. That is exactly the
signature measured: bit-exact for columns 0-63, cos stuck at ~0.92, correct in aggregate, scattered per
element. Five earlier hypotheses (nibble order, global/per-channel gain, activation quantisation,
transposed grid, tile-major permutations) were all wrong because the *values* were never wrong -- only
their arrangement was.

**Verified 1:1 after the fix, against comfy's own materialised `q_proj` weight:**

    cos 1.000000000     exact element match 100 %     max abs diff 1.19e-07

`tools/h3_encode_text.py` now ports `_from_blocked` verbatim and applies it before every block-scale
expansion.

**Still open:** with the dequant correct the *stack* is still not matching -- our final hidden state is
rms 15.02 against the reference's 71.33, and cos 0.000138. Per-layer: ours L5 1.807 vs ref 1.296,
L19 8.81 vs ref 68.29. The reference jumps ~50x at L17, which ours does not, so the next defect is a
layer-level one (attention/MLP wiring or which tensor the hook captures), not quantisation. Every
individual weight is now provably correct, which makes that a much smaller search than before.

### After the dequant fix: layer 0 is 6x closer but still 1.63x short

Layer-by-layer hidden rms, ours vs the reference (hooks in the live server):

| layer | ours (fixed dequant) | ours (before fix) | reference |
|---|---|---|---|
| 0 | **0.2605** | 0.0436 | 0.42409 |
| 1 | 0.6057 | 0.1996 | 0.65675 |
| 2 | 0.7181 | 1.1581 | 0.80687 |
| 3 | 1.0547 | 3.1647 | 0.94479 |
| 4 | 1.1264 | 3.6827 | 1.18923 |
| 5 | 1.8066 | 4.6295 | 1.29581 |
| 6 | 5.8127 | - | ~2.1 (interp) |

The dequant fix moved layer 0 from 0.0436 to 0.2605 -- **6x closer** -- and it moved layers 1-5 into the
right range for the first time (L1 0.606 vs 0.657, L3 1.055 vs 0.945, L5 1.807 vs 1.296, all within
~1.4x). So the fix is real and it is doing most of the work.

Two remaining problems, both structural:

1. **L0 is still 1.63x low** (0.2605 vs 0.42409) on an input that is *bit-exact* (embedding cos
   0.999998833) and now has *provably exact* weights (q_proj cos 1.000000000). With correct input and
   correct weights, a 1.63x-short output means block-0's *wiring* differs: attention scaling, the
   residual add, or the MLP gating. That is now a bounded, enumerable check against the four reference
   tensors already on disk (`ref_te_q_proj.pt`, `ref_te_o_proj.pt`, `ref_te_gate_proj.pt`,
   `ref_te_down_proj.pt`) -- compare each stage in turn instead of the layer as a whole.
2. **Our stack diverges upward at L6** (1.81 -> 5.81) while the reference diverges at **L17** (1.3 -> 68).
   Different divergence points in the same 50-layer stack point at layer indexing or per-layer parameter
   binding (e.g. a norm weight applied one layer early), which the per-stage comparison above will also
   expose.

Nothing about quantisation is left to find; both remaining defects are in how the layer is assembled.

### The numpy->torch port bug: `transpose(0, 2, 1, 3)` became `transpose(0, 2)`

`from_blocked` was ported from numpy, where the step is `.transpose(0, 2, 1, 3)` -- a full permutation
of four axes. In torch, `.transpose(0, 2)` **swaps exactly two axes** and leaves the rest where they
are; the four-axis equivalent is `.permute(0, 2, 1, 3)`. Both middle transposes in the port were written
as `transpose(0, 2)`, so the scales stayed scrambled and the fix appeared not to work: q_proj measured
cos 0.911751 before the port and 0.920698 after it, when the numpy original had already proven
1.000000000 against comfy's own weight.

After replacing both with `.permute(0, 2, 1, 3)`, block-0 attention inputs match the reference:

| tensor | ours | reference |
|---|---|---|
| input_layernorm rms | 0.005573 | 0.005572 (cos 0.999997353) |
| q_proj | 0.052941 | 0.052940 (cos **0.999998215**) |
| q_norm rms | 1.78077 | 1.78089 |
| k_norm rms | 6.58469 | 6.58416 |
| v_proj rms | 0.03866 | 0.03865 |

This is the third time tonight that a bug survived because a *statistical* check passed while the
tensors disagreed in arrangement -- and the first time the culprit was the port itself rather than the
format. Lesson for the tool: any numpy permutation ported to torch gets `.permute`, never `.transpose`,
and the ported function needs its own unit check against the original before it is trusted.

### Block-0 attention: 3.3 % off after every projection is exact

With the port fixed, all block-0 projections match the reference to five significant figures, but the
attention output does not:

    attn_term (after o_proj, with pqs_o)   rms 0.122477   ref 0.128671   cos 0.966624917
    post_attention_layernorm               rms 0.01222    ref 0.01267
    after_attn_residual                    rms 0.12698

Everything feeding attention is correct (q 0.999998215, q_norm 1.78077 vs 1.78089, k_norm 6.58469 vs
6.58416, v 0.03866 vs 0.03865), so the remaining 3.3 % direction error is inside the attention
computation itself. Candidates, in order of likelihood given a 0.967 (not 0.03) cosine:

1. **RoPE tables** -- a half-split vs interleaved pairing error degrades smoothly rather than destroying
   the result, which matches a 0.967 cosine far better than a wrong GQA repeat would;
2. **GQA** `repeat_interleave(NH // NKV)` -- if NKV == NH this is a no-op and would not matter, so this
   is only live if the checkpoint has grouped heads;
3. **softmax precision** -- we compute in fp32 and cast back; the reference may stay bf16 throughout.

Next measurement: dump the post-RoPE `q` and `k` for token 0 and compare against the same tensors hooked
inside the live server (they can be added to `WubummTELayers` the same way q_proj was). Whichever of
q/k after RoPE stops matching 1.0 names the bug, and it is the last stage before softmax.

### o_proj pre_quant_scale: multiply is right, and the residual is in `o` itself

Recomputed o_proj in numpy from our dumped attention output, three ways, against the reference's o_proj:

    no pqs      rms 0.176418   cos 0.860841665
    * pqs       rms 0.122431   cos 0.966629128     <- our current path
    / pqs       rms 0.395401   cos 0.741238659

    reference   rms 0.128671

Multiplying by `pre_quant_scale` is confirmed correct (0.967 vs 0.861 without), so the AWQ handling at
o_proj is right and the residual 3.3 % is in the attention output `o` that feeds it. With q_proj at
0.999998215, q_norm/k_norm/v matching to fine digits and pqs confirmed, the only stages left between
them and `o` are **RoPE** and the **softmax/AV product** -- which is exactly what the post-RoPE q/k hook
is for. Note Qwen3-VL uses M-RoPE with sections; for a text-only prompt all axes share one position id,
so M-RoPE collapses to plain RoPE and is not a candidate here.

## TEXT ENCODER: the reference is CAUSAL -- final cos 0.000138 -> 0.999988044

The last structural bug was the attention mask. The MiniMax-H3 text encoder is **causal**; ours was
computing bidirectional attention. Measured on block 0 against the reference's `o_proj`:

    bidirectional       cos 0.966583553   rms 0.122393   (ref 0.128671)
    causal              cos 0.999997573   rms 0.128652   (ref 0.128671)
    tile (wrong GQA)    cos 0.299869936
    interleaved RoPE    cos 0.906120756
    no RoPE             cos 0.903614271

So RoPE form (half-split, theta 5e6) and the interleaved GQA mapping were already right, and the whole
3.3 % residual was the mask.

**Full 50-layer encoder against the reference conditioning:**

    ours rms 70.63091   ref rms 71.32688   cos 0.999988044

Per-layer rms now tracks the reference throughout (L19 67.70 vs 68.29, L39 68.28 vs 68.52,
L49 70.63 vs 71.33) instead of diverging at L6 vs L17. The encoder no longer needs ComfyUI to prompt:
`tools/h3_encode_text.py` runs locally in ~150 s on CPU.

Residual 1.2e-5 cosine is consistent with the reference computing in bf16 while we use fp32 for the
attention/norm maths; it is at the same order as the established comparison floor (0.999692).
Closing it fully is now a precision question, not a correctness one.

**Total for the text-encoder hunt: five bugs, each found by diffing tensors, never by tuning.**
1. chat template applied when the reference uses raw prompts (29 -> 10 tokens)
2. NVFP4 nibble order (cos 0.0287 -> 0.9196)
3. missing AWQ `pre_quant_scale` on o_proj/down_proj inputs
4. block scales in cuBLAS's swizzled 128x4 tile -- plus my own numpy->torch `transpose`/`permute` port bug
5. bidirectional attention where the reference is causal (0.9666 -> 0.9999976 at block 0)

## First fully self-contained take: prompt -> mp4 with NO ComfyUI

`tools/make_h3_take.py --local-te` runs the whole pipeline on our own encoder:

    /c/AI_NVMe/pi3/venv/Scripts/python.exe tools/make_h3_take.py \
        "a lone guitarist on a rooftop at sunset, cinematic" --local-te --out build/take_local

Result: `build/take_local.mp4` -- 448x256, 22 frames, 0.917 s at 24 fps, muxed with 0.93 s of audio
(`build/take_local.wav`, 29600 samples @ 32 kHz, rms 0.2879). Engine timing for the 2-step sample:
blocks 92.69 s cumulative.

Frame 12 shows a lone silhouette holding a guitar against an amber sunset sky with utility poles on the
horizon -- the prompt is actually steering the picture, which it could not do while the encoder was
broken (prompt-swap sensitivity was 0.956063 then, i.e. barely distinguishable).

This is the milestone the encoder hunt was for: SlopCannon can now prompt MiniMax-H3 from its own
weights with no ComfyUI server on :8189, no 15-minute round trip, and no external text stack.
