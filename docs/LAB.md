# LAB — everything available to work with, in one place

This is the inventory. If a tool or asset is not listed here, it does not exist as far as
the next session is concerned. Add to it when you acquire something.

## Instruments (measurement)

| tool | path | used for |
|---|---|---|
| Nsight Systems 2023.4.4 | `C:/Program Files/NVIDIA Corporation/Nsight Systems 2023.4.4/target-windows-x64/nsys.exe` | timeline, CUDA kernels, NVTX. **Vulkan API tracing does NOT work on Windows** (L14) |
| Nsight Compute 2024.1.1 | `C:/Program Files/NVIDIA Corporation/Nsight Compute 2024.1.1/target/windows-desktop-win7-x64/ncu.exe` | per-dispatch kernel detail |
| `nvidia-smi` | PATH | link width/gen, replays, clocks |
| in-engine timers | env: `H3_UPLOAD_SPLIT=1`, `H3_SYNC_STAGES=1`, `H3_TIMING` | upload split, synced stages |

## Harnesses (this repo, `tools/`)

| file | proves |
|---|---|
| `test_gemm_layout.cu` | the row-major → cuBLAS convention (`OP_T,OP_N`, lda=ldb=K, ldc=N). Hand-checkable 2x3x4. **Run before any new GEMM.** |
| `gemm_parity.cu` | real ckpt weight × real RMSNorm dump: FP32 vs FP16-tensor cos + speed, with a CPU double-dot layout guard |
| `bench_gemm_tc.cu` | throughput sweep: FP16/f32acc, FP16/f16acc, BF16 (alpha/beta must be `__half` for 16F compute) |
| `pcie_bw.cu` | pinned 1 GiB H2D/D2H link ceiling (Gen3 x16 ≈ 13.1 GB/s measured) |
| `build_gemm_parity.bat` | MSVC+nvcc build recipe (`MSYS2_ARG_CONV_EXCL='*' cmd.exe /c "call ...")` |

In-engine gate: `H3_WIDEN_PARITY=1` dumps widened weights and diffs them against
`wubbumm_st_get_f32` element-for-element (block 0).

## Model adapters — Plato's Key (`models/pk/`)

20 closed-form Ridge adapters that map a small donor text encoder into MiniMax-H3's
native 5120-dim space. **See `models/pk/LAB.md`** for the full table with measured
cos/p10/R² per key, and `models/pk/manifest.json` for machine-readable metadata.

- Best small: `qwen3.5/minimax_h3_32b_pk_ridge_qwen3.5_0.8b.safetensors` (21 MB, cos 91.1%)
- Best cross-family: `gemma4/*_4layer_*` (93–95% cos, 4-layer concat)
- Tooling: `models/pk/tooling/` (reference implementation, calibration script, ComfyUI
  parity nodes) + `models/pk/tests/`

## Build environment

| thing | where |
|---|---|
| CUDA 12.4 (nvcc, cublas, **cublasLt**) | `C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.4/` |
| MSVC 14.42 | VS 2022 Community |
| Vulkan SDK 1.4.357.0 | `C:/VulkanSDK/1.4.357.0/` |
| Build: | `MSYS2_ARG_CONV_EXCL='*' cmd.exe /c "call build_tiled.bat"` |

## Truth docs

- `docs/STATUS.md` — what is true now (+ retraction list)
- `docs/DOCTRINE.md` — how things are proven
- `docs/LEDGER.md` — provenance per number (L01…)
- `docs/README.md` — entry point
- `.hermes/plans/2026-11-26_2145-h3-gains.md` — ranked execution plan (P0…P5)

## Reference arithmetic (do not re-derive)

- Gen3 x16 raw 15.75 GB/s → 13.1 measured; x4 3.94 → 3.2.
- FP16 tensor on this 2080 SUPER: 34–41 TFLOPS (f32 acc), 74–77 (f16 acc); **BF16 6.8–7.1**
  (no tensor path — it is a software fallback, slower than FP32 cores).
- 1-step latent golden: `eebe29c574f9…`; 2-step: `4d106bd70db5…`.
