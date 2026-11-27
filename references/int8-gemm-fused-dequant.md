# INT8 Fused-Dequant GEMM — WuBuMM H3 Pipeline

**Date:** 2026-09-01
**Status:** ✅ Verified and integrated
**Speedup:** 1.65× per denoise step (180s → 109s)

## What It Is

A custom Vulkan compute shader (`gemm_i8.slang`, compiled to SPIR-V, registered as shader ID 25) that performs:
- INT8 → FP32 dequantization inline
- Matrix multiply (C = A @ B^T)
- All in a single GPU dispatch

Instead of the old CPU path:
1. Load INT8 weights + scales from disk
2. Multiply on CPU: `dequant[i] = (float)int8[i] * scale[i/N]`
3. Upload FP32 to GPU (4× more bandwidth)
4. Run FP32 GEMM shader

## The Shader

`C[M,N] = A[M,K] * dequant(B_i8[N,K], scale[N])^T`

- 4 INT8 values packed per uint32
- Per-row scale factor (one per output column N)
- FP32 accumulation in registers
- One thread = one C element

**Push constants:** `[M, N, K, 0, 0, 0]`
**Buffers:** `[A, B_packed, S, C]` (4 buffers vs old 3)

## Key Wins

- **4× less upload bandwidth** (INT8 vs FP32 weights)
- **Zero CPU dequantization** (was 0.39s/block of CPU work)
- **Same numerical accuracy** (max error 0.0157 vs FP32 — well within INT8 quant error)

## Integration Points in h3vk2_v2.c

Replaced 7 shader 20 (FP32 GEMM) dispatches with shader 25:
- Q projection (line ~240)
- K projection
- V projection
- Output projection
- FFN gate
- FFN up
- FFN down

Upload pattern changed from:
```c
dequant[i] = (float)(int32_t)raw[i] * sc[i/N];
wubumm_vk_buf_upload(vk, bq, dequant_buf, wq_sz * sizeof(float));
wubumm_vk_dispatch(vk, 20, {gpu_x, bq, gpu_q}, 3, ...);
```

To:
```c
wubumm_vk_buf_upload(vk, bq, raw_packed, wq_packed * sizeof(uint32_t));
wubumm_vk_buf_upload(vk, bqs, scales, N * sizeof(float));
wubumm_vk_dispatch(vk, 25, {gpu_x, bq, bqs, gpu_q}, 4, ...);
```

## Files Changed

- `src/vulkan/gemm_i8.slang` — the shader source
- `src/vulkan/gemm_i8_shader.h` — auto-generated SPIR-V header
- `src/wubumm_vk2.c` — MAX_SHADERS 24→32, shader 25 registration
- `h3vk2_v2.c` — weight buffer size change, 7 dispatches, upload pattern
- `test_gemm_i8.c` — verification harness

## Verification

```bash
build_h3vk2_msvc.bat && \
cl /O2 /std:c11 /Isrc /IC:\VulkanSDK\1.4.357.0\Include \
   /Fe:build\test_gemm_i8.exe test_gemm_i8.c src\wubumm_vk2.c \
   /link C:\VulkanSDK\1.4.357.0\Lib\vulkan-1.lib && \
build\test_gemm_i8.exe
```

Expected output: `Test PASSED (max_diff=~0.01, INT8 quant error expected)`

## Pitfalls

- `MAX_SHADERS` must be ≥26 (was 24 — caused silent registration failure)
- Shader headers MUST use `static const size_t` not `int` for the size var
- Push constants layout: `[M, N, K, 0, 0, 0]` — N is the inner dim, K is the contraction
- Buffer size for packed INT8: `(N*K+3)/4 * sizeof(uint32_t)` not `N*K * sizeof(int8_t)`
- Scale buffer: `N * sizeof(float)` (one scale per output row)
- The shader uses `gl_GlobalInvocationID.x` for row, `.y` for column
  - Dispatch as `(M, N, 1)` with local_size (1,1,1)
