# SPLIT LOG — de-monolithing the C11 tree

Rule for every split: **opaque structs, minimal includes, no god headers, one responsibility per module,
reuse instead of a second copy.** Every split must be proven by a *real link*, not by "the file compiles".

## 2026-11-29 — `h3vk2_safetensors_v2.c` (4,015 → 3,452 lines, 7 modules out)

| module | lines | headers | state |
|---|---|---|---|
| `src/h3vk2_phase.{h,c}` | 32 | none (stdio + win32/time only) | `h3_now_s`, `phase_mark` |
| `src/h3vk2_rng.{h,c}` | 56 | `<stdint.h>` | `spec_rng_seed/next/gauss`, `gauss_rand` |
| `src/h3vk2_f16.{h,c}` | 78 | `<stdint.h>` | `f2h`, `sim_i8_roundtrip_f16` |
| `src/h3vk2_ubatch.{h,c}` | 61 | `wubumm_vk2.h` | **opaque** `struct h3vk2_ubatch` (byte counter,
  open/flush state); `ub_begin/add/add_off/end`, `ub_bytes`, `ub_reset_bytes` — 20 call sites migrated |
| `src/h3vk2_blockw.{h,c}` | 290 | `<stdint.h>` + safetensors + wload | `BlockWeights` record,
  `h3vk2_blockw_load(wl, st, bi, dims, gpu_dequant, gpu_widen, bw)`, `h3vk2_blockw_free` —
  geometry (IH/H/FD/TE/HDIM/ADALN_SZ) now travels as data, not as six macros in the caller |
| `src/h3vk2_wload.{h,c}` | 92 | `<stdint.h>` + `wubumm_safetensors.h` | **opaque** `struct h3vk2_wload`
  holding `{i8_store, convrot}`; `is_i8`, `float_matrix`, `i8`, `f32`, `pick`, `dequant_rows` |
| `src/h3vk2_pi3.{h,c}` | 91 | `<stddef.h>` + `wubumm_safetensors.h` | pi3 adapter pointer,
  `pi3_has`, `pi3_key`, `pi3_apply_lora` — every call site unchanged |

Clean at `gcc -std=c11 -O2 -Wall -Wextra -Wshadow` (zero warnings) and at MSVC `/std:c11`.

### The build script was the real bug

`build_h3vk2_v2.bat` had not produced a working exe for days — the exe on disk was 616,960 B from
Nov 24. It printed `BUILD OK` **unconditionally**, because nothing checked `errorlevel` after `cl`.
What it was actually doing:

1. `fatal error C1083: wubu_hive.h` — the header lives in `include/`, but only `/I src /I src\vulkan` was passed.
2. Seven missing sources: `h3_linear.c`, `h3_text_cache.c`, `wubu_hive.c`, `wubu_sha256.c`, and the
   tiled CUDA kernel (`cuda_h3_attn_tiled.cu`, which defines `cuda_h3_attn_device_tiled`).
3. That `.cu` carries its own `main`; the guard already exists — it must be compiled `-DH3T_NO_MAIN`.

Fixed all three, plus a real `if errorlevel 1 exit /b 1` before `echo BUILD OK`.
**Result: `build/h3vk2_safetensors_v2.exe` rebuilt 2026-11-29 00:33 (1,078,272 B) and again at 00:35
after the pi3 split (1,077,760 B) 00:37 after the wload split, 00:38 after the blockw split (1,078,272 B), 00:40 after the ubatch split (1,081,856 B) — both real links, both from a script that can now fail loudly.** A build script that
cannot fail silently is worth more than the split that exposed it.

### Still monolithic (queue)

- `h3vk2_safetensors_v2.c` — remaining: pi3 adapter/name mapping, BlockWeights load/free, upload batching,
  the run loop with its `H3_DUMP_*` branches, `main`.
- `src/wubumm_vk2.c` — 3,612 lines.
- `code/WUBUMV/tools/c11_mir/c11_mir.c` 1,248 · `c11_voice/c11_voice.c` 1,118 · `c11_mir/json.c` 948 ·
  `c11_tsm/c11_tsm.c` 898 · `c11_flow/c11_flow.c` 799 · `c11_mir/hpss.c` 511.

## De-duplication: `h3vk2_safetensors.c` (v1) vs `h3vk2_safetensors_v2.c`

Measured on 2026-11-29: the two files share **9 top-level functions each, 1 shared NAME, 0 byte-identical
bodies** — i.e. they are a fork, not a superset. v1 carried its own copies of `load_st_i8`, `load_st_f32`,
`load_st_f32_direct`, `load_st_bf16_f32`, `load_block_weights`, `free_block_weights`, `gauss_rand`,
`_gauss_next`.

- **Done:** `load_st_f32_direct` and `load_st_bf16_f32` now live only in `h3vk2_wload`
  (`h3vk2_wload_f32_direct`, `h3vk2_wload_bf16_f32`); v1 includes the module and calls them (8 sites).
  `build_h3vk2_st.bat` needed `src\h3vk2_wload.c`, `src\wubumm_convrot.c`, `/Iinclude`.
  **That target had not built since 7 Sep (exe 355,328 B, Sep 7). It builds now: 604,160 B, 29 Nov 00:42.**
- **Still duplicated, queue:** v1's own `load_st_i8` / `load_st_f32` / `load_block_weights` /
  `free_block_weights` / `gauss_rand` / `_gauss_next` (the latter two are also referenced by
  `h3vk2_video.c` and `h3vk2_video_conditioned.c`, so `h3vk2_rng` needs a `gauss_next()` entry point
  before v1 can drop its copy).

Rule this establishes: a helper exists in exactly one module; a second file includes it or the helper
moves to the module. Two copies of a dequant path is how the block-0 qkv cosine bug survived a week.

## De-duplication 2: the 15-bit LCG was in three files

Same body (`_gauss_seed * 1103515245 + 12345`, `>>16 & 0x7FFF`, Box-Muller /32768) was copy-pasted into
`h3vk2_safetensors.c`, `h3vk2_video.c` and `h3vk2_video_conditioned.c`. It now exists once in
`src/h3vk2_rng.c` as `gauss_seed_set` / `gauss_next` / `gauss_rand_lcg`, and all three call it.

The build caught the second-order dependency: the files also *seeded* the deleted static
(`_gauss_seed = 42;`), so the rename had to become `gauss_seed_set(42);` in three places.

**Three targets rebuilt and verified in the same minute (00:43):**
| target | exe | before | after |
|---|---|---|---|
| `build_h3vk2_st.bat` | `h3vk2_safetensors.exe` | 355,328 B, Sep 7 (stale) | **604,160 B, Nov 29** |
| `build_h3vk2_video_only.bat` | `h3vk2_video.exe` | 290,304 B, Sep 3 (stale) | **598,016 B, Nov 29** |
| `build_h3vk2_cond.bat` | `h3vk2_video_cond.exe` | 328,704 B, Sep 6 (stale) | **601,088 B, Nov 29** |

Three experimental targets had been silently reusing September binaries. They compile today.

### De-duplication 3: v1's last two loaders are gone

`h3vk2_safetensors.c`'s `load_st_f32` and `load_st_i8` were **byte-identical** to `h3vk2_wload_f32` /
`h3vk2_wload_i8`. Deleted; the file calls the module (10 call sites). v1: **803 → 765 lines**, rebuilds
clean (`h3vk2_safetensors.exe` 603,648 B, 00:44). v1 now owns **zero** local loader implementations.

Remaining v1 duplication is only its `BlockWeights` record + `load_block_weights`/`free_block_weights`,
and that record is a *superset* of the v2 one (it carries `q_norm`/`k_norm`). Merging means the shared
record grows those two fields and `h3vk2_blockw_load` learns the optional per-head norm tensors — do that
before either file is deleted, or the fields get re-invented a fourth time.

## Next target measured: `src/wubumm_vk2.c` (3,613 lines, 107 top-level functions)

Split plan written to `docs/SPLIT_PLAN_wubumm_vk2.md`: ten modules with exact line ranges, ordered
bottom-up (arena first at 59 self-contained lines, device constructor last because it assembles the
other nine). Two duplications are named there for the extraction to resolve: the **triple upload API**
(`upload_batch`, `upload_batch2`, `upload_add`) and the **six coopmat GEMM variants** plus **six TAE conv
entry points**, all of which should collapse to one entry point with a variant/tiling parameter.

Blocker to note for whoever starts it: `wubumm_vk2.c` is compiled into **15 build scripts**, so every
extraction has to add its new .c to all of them or those targets silently keep linking the old object —
the same failure mode that left four binaries stale since September.

### Split 6: `wubumm_vk_arena` out of `src/wubumm_vk2.c` (module 8 of the plan, done first)

`src/wubumm_vk_arena.{c}` (66 lines, includes `<stdlib.h>` + `wubumm_vk2.h` only) now owns
`arena_create / suballoc / slice_free / reset / destroy`. `wubumm_vk2.c`: **3,613 → 3,569 lines**.

The cost was the build matrix, exactly as the plan warned: **33 build scripts** gained
`src\wubumm_vk_arena.c`. Three (`build_test_dispatch`, `build_test_gemm`, `build_test_gemm2`) did not match
the token pattern and need a manual look — the extractor printed their names rather than patching blind,
which is the behaviour to keep.

**Verified:** `h3vk2_safetensors_v2.exe` 1,084,928 B and `h3vk2_safetensors.exe` 606,720 B, both 00:46.
