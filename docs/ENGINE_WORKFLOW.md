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
