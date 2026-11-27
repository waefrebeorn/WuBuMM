# WuBuMM H3 Video Pipeline Fixes (2026-09-02)

## Summary
Full end-to-end 50-block video generation pipeline completed successfully (22 frames @ 256x448, NaN=0). Three critical bugs fixed and verified with C rand() reference generation (srand(42)).

## Fixed Bugs

### 1. Use-after-free (patch_b)
**File**: `h3vk2_video.c` and `h3vk2_video_debug.c`
**Problem**: `free(patch_b)` occurred before CPU bias add, reading freed pointer garbage (e.g., -100.3 at element 2 instead of ~0.04)
**Fix**: Moved `free(patch_b)` to AFTER CPU bias add. Order: `free(patch_w)` after upload → then bias add → then `free(patch_b)`.
**Verification**: Patch output cos_sim=1.0 vs C reference after fix.

### 2. Bias Broadcasting (shader 9)
**File**: `h3vk2_video.c` and `h3vk2_video_debug.c`
**Problem**: Shader 9 `elementwise_add` reads `b[i]` where i ranges up to NUM_PATCHES*H, but bias buffer only has H elements → reads garbage from freed/out-of-bounds memory. Bias only applied to first row.
**Fix**: Replace shader 9 dispatch with CPU loop:
```c
for (int i = 0; i < NUM_PATCHES; i++)
  for (int j = 0; j < H; j++)
    cpu_x_buf[i * H + j] += patch_b[j];
```
Also applied to final-layer bias (gpu_fo/gpu_fb).
**Verification**: Bias now correctly added to all patches; modulate cos_sim=1.0 after fix.

### 3. Modulate Shader 17 (1+gamma)
**File**: `src/vulkan/adaln_modulate.slang`
**Problem**: Shader 17 used `gamma` directly instead of `1.0 + gamma` → pattern wrong (cos_sim=0.086 vs 1.0)
**Fix**: Added `(1.0 + gamma)` factor; updated RMSNorm epsilon from 1e-6 to 1e-5 to match PyTorch.
**Verification**: Modulate cos_sim=1.0 vs C reference after fix.

## Reference Generation Pattern: C rand() vs numpy

**Critical**: `srand(42)` / `rand()` in C produces a different random sequence than `numpy.random.seed(42)`. Do NOT use numpy random for reference generation when the C11 pipeline uses C rand().

**Pattern**:
```c
// C reference generator (matches pipeline)
srand(42);
for (int i = 0; i < N; i++) latent[i] = rand() / (float)RAND_MAX;

// DO NOT use:
np.random.seed(42)
latent = np.random.randn(N)  # DIFFERENT sequence!
```

**Verification outcome**: All stage cos_sim=1.0 when using matching C rand() reference; numpy reference gives ~0.29-0.31 cos_sim (different random patterns).

## Pipeline Statistics (50 blocks, 4 steps)
- Blocks processed: 50
- Frames generated: 22
- Resolution: 256×448 (per frame)
- NaN count: 0
- GEMM cos_sim: 1.00000000 (bit-exact)
- Weight upload max_diff: 0.00000000 (exact)
- Modulate cos_sim: 1.00000000 (verified)

## Files Modified
- `src/vulkan/adaln_modulate.slang` — fixed `1.0 + gamma`, epsilon 1e-5
- `src/vulkan/adaln_modulate.spv` / `.shader.h` — regenerated
- `h3vk2_video.c` — time embedding (`adaln_t_table`), CPU AdaLN, CPU bias add, `free()` order fixed
- `h3vk2_video_debug.c` — same fixes + intermediate saves
- `build/test_gemm_real.c` — real-weight GEMM verification
- `build/gen_ref_data.c` — C reference data generator (`srand(42)` matching pipeline)
- `build/verify_all_stages.py` — stage comparison script
- `build/h3_output_frame.png` (384×192, 181KB)
- `build/h3_output_v5.mp4` (22 frames @ 256×448)

## Performance Context
- RTX 2080 SUPER, 8GB VRAM
- Full 4-step video: ~8m36s per-dispatch (baseline); current pipeline verified correct
- CPU attention dominates; GPU GEMM verified bit-exact
- Next optimization: eliminate per-chunk `vkQueueWaitIdle`, RAM cache weights