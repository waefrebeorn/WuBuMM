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

**20/20 keys acquired and size-verified against the HF tree API (1.7 GB).** Closed-form
Ridge adapters that map a donor text encoder into MiniMax-H3's native 5120-dim space.
Full table with cos/p10/R² per key: **`models/pk/LAB.md`**; machine-readable:
`models/pk/manifest.json`.

**Picks, ranked by measured val cosine (from each file's own metadata):**

| use | key | donor | cos | p10 | size |
|---|---|---|---|---|---|
| best overall | `gemma4/*_4layer_gemma4_31b` | gemma-4-31B (4 layers) | 95.78% | 89.49% | 220 MB |
| practical cross-family | `gemma4/*_4layer_gemma4_e4b` | gemma-4-E4B (4 layers) | 95.14% | 87.91% | 105 MB |
| **best small (8 GB box)** | `qwen3.5/*_ridge_qwen3.5_0.8b` | Qwen3.5-0.8B | 91.11% | 84.44% | **21 MB** |
| avoid | `gemma4/*_ridge_gemma4_e2b` | gemma-4-E2B | 65.19% | **-6.32%** | 31 MB |

Two traps the card does not spell out:
- **Cross-family needs the 4-layer keys.** `gemma4_31b` single-layer is only 72.00%
  (p10 14.13%) while its 4-layer key is 95.78%. 4-layer keys concatenate the hidden states
  at `donor_layers` (e.g. `[-2,-15,-28,-40]`), so d_donor = 4 x d_model, and their `R` is
  **F16** (single-layer keys are F32) — the C11 port must handle both.
- **Ridge is load-bearing.** The Procrustes variant for qwen3.8_27b scores R² 0.0338 vs
  0.9846 for ridge, on the same donor. Do not "simplify" to Procrustes.

Tooling: `models/pk/tooling/` (reference math, calibration script to make our own keys,
ComfyUI parity nodes) + `models/pk/tests/`. Generator for the engine:
`tools/encode_text_pk.py`.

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
- `.hermes/plans/2026-11-26_2300-api-service.md` — **API endpoint** assessment: gaps for
  speed and accuracy when serving agents (residency, PK conditioning, queue, quality gate)

## Reference arithmetic (do not re-derive)

- Gen3 x16 raw 15.75 GB/s → 13.1 measured; x4 3.94 → 3.2.
- FP16 tensor on this 2080 SUPER: 34–41 TFLOPS (f32 acc), 74–77 (f16 acc); **BF16 6.8–7.1**
  (no tensor path — it is a software fallback, slower than FP32 cores).
- 1-step latent golden: `eebe29c574f9…`; 2-step: `4d106bd70db5…`.
