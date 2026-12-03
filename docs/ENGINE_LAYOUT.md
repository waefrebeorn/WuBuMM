# ENGINE_LAYOUT — what is what in D:/WuBu/WuBuMM

Written 2026-12-03 after a session that lost an hour treating the CUDA side path as the
engine. Every claim below is from the files on disk, not from memory.

## 1. The canonical engine (the only true runtime)

Built by `build_tiled.sh` / `build_tiled.bat`, runs H3 diffusion:

```
h3vk2_safetensors_v2.c          host: weights, block loop, dispatch, gates, CLI
src/h3vk2_phase.c               phase timers (PHASE lines — see the timer warning)
src/h3vk2_rng.c                 sampler RNG
src/h3vk2_f16.c                 f16 helpers
src/h3vk2_pi3.c                 pi/DWD schedule
src/h3_geom.c                   tokens/latent geometry
src/h3vk2_wload.c               tensor -> VRAM staging
src/h3vk2_blockw.c              per-block weight load
src/h3vk2_ubatch.c              batched uploads (NOT token chunking)
src/wubu_hive.c                 cluster/ring weights
src/wubumm_vk_arena.c           VRAM arena
src/wubumm_vk2.c                Vulkan 1.4 runtime + shader registry (103 shaders)
src/wubumm_safetensors.c        safetensors reader
src/wubumm_convrot.c            int8 convrot dequant
src/wubumm_h3_text.c            text conditioning glue
src/wubu_sha256.c               hashing for gates
src/h3_text_cache.c             text embedding cache
src/h3_linear.c                 linear layer helpers
```

Output: `build/h3vk2_pi_tiled<geom>.exe`. Geometry is compile-time (`LATENT_T/H/W`);
`107 16 28` = 362 frames = T=13,190 tokens, HEADS=56, HDIM=128.

## 2. Second-tier binaries (real, each with its own build script)

| binary | source | role |
|---|---|---|
| `build/h3_vae_st.exe` | `wubumm_h3_vae_st.c` + `vae_core.c` | VAE decode (verified 1:1 vs reference) |
| `build/h3_vae_frames_c11.exe` | `vae_decode_main.c` + `vae_core.c` | VAE frames → images |
| `build/h3_vae_gpu.exe` / `_v3` | `h3_vae_gpu.c`, `h3_vae_gpu_v3.c` | older VAE GPU attempts (v3 supersedes) |
| `build/wubumm_qwen3vl_textenc.exe` | `h3_qwen3vl_textenc_gpu.c` | Qwen3-VL text encoder on GPU |
| `build/h3vk2_video*.exe` | `h3vk2_video.c`, `h3vk2_video_conditioned.c`, `h3vk2_video_debug.c` | video-conditioned/debug variants of the engine |
| `quantize_dit_weights.exe` | `quantize_dit_weights.c` | FP16 → INT8 weight conversion |

## 3. Probes and benches (never part of the runtime)

`test_*.c`, `check_mem.c`, `block0_ref.c`, `gen_ref_data.c`, `test_dispatch_main.c`.
Each goes with a `build_test_*.bat`. They exist to isolate one shader; keep them, they
are how divergence gets caught.

**`t.c` and `test.c` are one-line stubs** (`int main(){return 0;}`) that ~40 `.bat`
files still name in their compile line. Those scripts therefore build a no-op binary —
a labelling bug, not a test. Fix them as you touch them; do not trust a `build_*.bat`
without checking its source list.

## 4. Dead code, moved out 2026-12-03

23 unreferenced root sources went to `attic/root-deadcode/` (history preserved by
`git mv`): `bench_h3_step.c`, `encode_embeddings.c`, `h3_dit_cpu_clean.c`,
`h3_qwen3vl_textenc_fast.c`, `h3_weights_mmap.c`, `h3vk2_i8.c`, `h3vk2_v2.c`,
`h3vk2_v3.c`, `h3vk2_v4.c`, `test_fasth3_video.c`, `test_fp16.c`, `test_gauss.c`,
`test_gemm.c`, `test_gemm_i8.c`, `test_gemm_minimal.c`, `test_gemm_scale.c`,
`test_gemm_simple.c`, `test_gemm_simple8.c`, `test_gemm_small.c`, `test_mem.c`,
`test_tiny.c`, `verify_gemm.c`, `vk_memtest.c`. Verified zero references from any
`*.bat`/`*.sh` in the tree before moving. `h3vk2_v2/v3/v4` and `_i8` are superseded
engines kept for reference — do not revive them silently.

## 5. CUDA — optional accelerator, three files, not the project

`cuda_h3_attn.cu`, `cuda_h3_attn_tiled.cu`, `cuda_h3_attn_flash.cu` (root).

- Used only when `H3_CUDA_ATTN` is non-zero via the CUDA/Vulkan interop path.
- Default today is `H3_CUDA_ATTN=2` (tiled) because it beat the Vulkan attention
  shader 7.7x in November. That is a debt: the pure-Vulkan path (`H3_ATTN_VK=1`) must
  stay buildable and correct, and attention work belongs in `src/vulkan/`.
- `=3` is the wmma flash kernel: 24.6x faster than `=2` standalone (1,344 ms vs
  33,017 ms at T=13,190, cos 0.99999997) but **not gate-verified in-engine**. Opt-in only.
- Compiled with `nvcc -arch=sm_75 -ccbin <msvc>/bin/Hostx64/x64` (see
  `build_flash_attn2.sh`); `cmd //c` cannot run the `.bat` versions on this box.

## 6. Shader IDs that actually appear (verified from a VKPROF ledger, T=13,190)

| id | shader | count | gpu_ms | %gpu |
|---|---|---|---|---|
| 33 | `gemm_tiled` (f32, 64×64, 4×4 blocking) | 9 | 47,850 | **79.1%** |
| 87 | `convrot_i8_f32` (int8 → f32 dequant) | 7 | 3,747 | 6.2% |
| 64 | `h3_bcast` | 6 | 3,320 | 5.5% |
| 8 | `elementwise_mul` | 4 | 2,052 | 3.4% |
| 9 | `elementwise_add` | 4 | 1,731 | 2.9% |
| 53 | `readback_shader_data` | 2 | 1,356 | 2.2% |
| 21 | `swiglu` | 1 | 377 | 0.6% |
| 55 | `rmsnorm_generic` | 2 | 57 | 0.1% |

Alternative GEMM kernels exist in `src/vulkan/` and are **not** on the hot path:
`gemm_tiled_v7` (8×8 blocking), `v8` (v7 on shader-33's grid), `v9` (8×8 on float A/B —
drop-in for 33, no widen), `v10`, `v11`; plus `gemm_fp16_tc`, `gemm_i8_tiled`,
`gemm_dp4a`, `gemm_coopmat` (KHR 16×16×16 f16). Select by name with `H3_GEMM_KERNEL`,
which is currently honoured at the out_proj site only.

## 7. Environment switches

| var | effect |
|---|---|
| `H3_NO_DEBUG=1` | **required for any timing** (debug path is on by default, ~80x) |
| `H3_NBLOCKS=n` | limit block count (gate: `H3_NBLOCKS=1`) |
| `H3_DROP_BLOCKS=i,j` | *drop* physical blocks by index (not a limit) |
| `H3_TIMING=1` | prints `TIMING block … load+upload / compute / dispatches` |
| `H3_VK_TIME=1` | device-side VKPROF ledger per shader id |
| `H3_GEMM_KERNEL=<name>` | pick GEMM shader by name (out_proj site) |
| `H3_GEMM_F16`, `H3_GEMM_F32IN`, `H3_GEMM_T`, `H3_GEMM_TILE`, `H3_GEMM_TRACE` | GEMM path experiments |
| `H3_QKV_CMAT=1` | cooperative-matrix f16 QKV |
| `H3_ATTN_VK=1` | force the Vulkan attention shader (pure-C11/Vulkan path) |
| `H3_CUDA_ATTN=0/1/2/3` | off / per-head / tiled / wmma-flash |
| `H3_NO_GPU_WIDEN=1` | disable GPU widen |
| `H3_F16STAT=1`, `H3_RESIDENT_IMAGE=1`, `H3_R2X=1` | f16 stats, resident-weight image, r2 transpose |

## 8. Timers: which to trust

- `TIMING block …` — valid (sampled after `record_flush`).
- `VKPROF` ledger — valid (device timestamps per shader, plus idle gap).
- `PHASE …` — **not** valid for attribution: the fence lands after the next iteration's
  `phase_mark`, so async GPU work is billed to the following phase.
