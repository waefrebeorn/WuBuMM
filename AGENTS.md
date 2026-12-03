# AGENTS.md — read this before touching WuBuMM

**This engine is C11 + Vulkan.** Not CUDA, not Python, not ComfyUI. If you find yourself
reading a `.cu` file to answer a performance question, you are on the wrong path — see
"CUDA is optional" below. Full map: `docs/ENGINE_LAYOUT.md`.

## The canonical path

| layer | lives in | notes |
|---|---|---|
| host / engine loop | `h3vk2_safetensors_v2.c` (root, ~4.4k lines) + `src/h3vk2_*.c` | plain C11, `/std:c11`, MSVC + clamp |
| GPU device | `src/wubumm_vk2.c` (Vulkan 1.4 runtime, 103 shaders) | all dispatch, buffers, fences |
| kernels | `src/vulkan/*.slang` → `.spv` | Slang/GLSL compute, compiled to SPIR-V |
| math reference | `src/*_ref.c`, `tests/` | f32 CPU reference for parity |

If a fix changes numerics it goes in the Slang kernel + a C11 gate. Nothing else.

## CUDA is optional, and it is not the project

Root-level `cuda_h3_attn*.cu`, `-DH3_CUDA_INTEROP` and `H3_CUDA_ATTN` exist for **one**
reason: as of 2026-11 the CUDA tiled attention beat the Vulkan shader 7.7x, and the
default (`H3_CUDA_ATTN=2`) still points there. That is a wart, not the architecture.
Rules:

- No new math, no new kernels, no optimization work in `.cu`. If CUDA wins a benchmark,
  the fix is to close the gap in Slang, not to extend the CUDA file.
- `H3_CUDA_ATTN=3` (wmma flash) is opt-in and **unverified against the canonical gate**.
  Do not make it a default on the strength of a standalone bench.
- `H3_ATTN_VK=1` / `H3_CUDA_ATTN=0` is the pure-Vulkan path and must always build and run.

## Timing: three rules, learned the hard way

1. **`H3_NO_DEBUG=1` is mandatory.** The debugger is ON by default and costs ~80x.
   Any timing run without it is measuring readbacks and disk writes.
2. **`PHASE` lines lie.** The fence lands after the next iteration's `phase_mark`, so
   async GPU work gets billed to the wrong phase. Use `TIMING block` (stamped after
   `record_flush`) and `VKPROF` (device-side, per shader).
3. **Never attribute cost from a single run.** Warm up, then measure two block indices.

## Correctness gates

- Latent identity (label, copy, layout changes): md5 must match —
  `H3_NBLOCKS=1` → `c02f3faf5215050ccc4798251b3d8cd4`
- Genuine arithmetic changes (f16, CM, INT8): **cos ≥ 0.999** against the f32 path,
  and quote max|diff|. "It compiles" and "close enough" are failures.
- `knowledge/wubumm/WORKFLOWS.md` §5 lists shortcuts already tried and **retracted** —
  read it before "re-discovering" f16 GEMM or the int8 dequant path.

## Build

```bash
bash build_tiled.sh 107 16 28 _a16    # geometry T/H/W, then exe suffix
```
`cmd //c somefile.bat` on this box opens an interactive shell instead of running the
batch file — that is why `build_tiled.sh` exists. `build_engine.bat` still produces the
canonical binaries (`h3vk2_pi_tiled.exe`, `h3_vae_st.exe`, …) on the dev box.

Run: `build/h3vk2_pi_tiled_a16.exe <safetensors> <steps> [out.bin]`
Geometry is compile-time (`LATENT_T/H/W`); `LATENT_T=107` → 362 frames → T=13,190 tokens,
HEADS=56, HDIM=128.

## Where the time actually goes (measured 2026-12-03, T=13,190)

```
VKPROF 33 gemm_tiled     9 dispatches  47,850 ms  79.1% of GPU   (5,317 ms each)
       87 convrot_i8_f32 7              3,747 ms   6.2%
       64 h3_bcast       6              3,320 ms   5.5%
       8/9 elementwise   8              3,783 ms   6.3%
       53 readback       2              1,356 ms   2.2%
TIMING block 1: load+upload 4,522 ms | compute 55,379 ms | 33 dispatches
```

That is **~0.15 TFLOP/s**, where the same shader does **3.23 TFLOP/s at M=909**. The gap
is not the kernel — it is the transient footprint at M=13,190 (fc1 output alone is
13,190×14,336×4 B = 756 MB) no longer fitting in 8 GB of VRAM. The fix is M-tiling or
halving activations, not a new GEMM.

## Layout hygiene

No god files. New host logic gets its own `src/h3vk2_<thing>.c` + opaque struct header.
Kernels are one `*.slang` per algorithm, named for what they compute, and registered in
`src/wubumm_vk2.c` next to their siblings.
