# The f16 GEMM SIGSEGV was a missing prototype, not a GPU fault

## The defect

`wubumm_vk_shader_name` is defined at `src/wubumm_vk2.c:477` and had a prototype at `:466`, **inside the
same file**. No header declared it. `src/wubumm_vk2.h:129` mentions it only in a comment.

`h3vk2_safetensors_v2.c:3670` called it anyway. With no visible declaration, C compiles an **implicit int**
prototype, so the returned `const char *` was truncated to 32 bits and then sign-extended back to 64 for the
`%s` in `fprintf`. ASAN named the exact address:

    ERROR: AddressSanitizer: access-violation on unknown address 0xffffffffa38897e0
    The signal is caused by a READ memory access.
        #0 _stdio_common_vfprintf_s  (ucrtbase.dll)
        #1 fputs
    SUMMARY: AddressSanitizer: access-violation in _stdio_common_vfprintf_s

`0xffffffffa38897e0` is a sign-extended 32-bit value. That pattern **is** the signature of pointer truncation.

The default path never calls this function, which is why only `H3_GEMM_F16=1` died, and why every readback
guard stayed silent: the crash was never in the readback at all.

## Why it took so long to find

Three separate defects kept the instrumented build from ever running, so the one tool that could name the bug
had never worked:

1. `build_asan.bat` had no `/I include`, so it could not see `wubu_hive.h` or `wubu_sha256.h` (C1083).
2. It omitted `src/h3_geom.c`, `src/wubu_hive.c` and `src/wubu_sha256.c` entirely (LNK2019 on
   `h3_geom_verify`, `h3_geom_check_size`, `wubu_hive_create`, `wubu_hive_layout_h3`, `wubu_sha256_buf`,
   `wubu_sha256_fp`).
3. Redirected stderr is block-buffered by the CRT, so "the print never appeared" proved nothing about where
   execution stopped. Both GEMM16 diagnostics now `fflush`.

All three are fixed; `build_asan.bat` now links and produces `build\h3vk2_asan.exe`.

## The measurement it unblocked

`H3_NBLOCKS=1`, same model, same command line:

    default : blocks 9839.3 ms   total 21177.4 ms   md5 c02f3faf5215050ccc4798251b3d8cd4
    f16     : blocks 13509.3 ms  total 25077.7 ms

**The f16 GEMM is 37% slower in the blocks phase and 18.4% slower overall.** It completes now, so this is a
measurement rather than an assumption.

## Why it is slower, and what would actually make it fast

The kernel widens **per call**: A is converted f32->f16 (52 MB read, 26 MB written) and W is converted
per block (77 MB read, 38 MB written), i.e. roughly **193 MB of extra traffic for every GEMM**. Faster
arithmetic cannot pay for that.

So the conclusion is not "f16 is slow", it is **"conversion at the call site is the cost"**. To win, the data
must already be f16 where it is consumed:
- weights converted once in the load path (not per call), and
- the producer writing A in f16 directly instead of f32-then-widen.

Until one of those exists, the f16 GEMM path should stay behind `H3_GEMM_F16` (default off). `H3_VK_F16=1`, by
contrast, is a genuine 591 ms free win at identical bytes and is unaffected by this.

## Swept for the same class of bug

Checked every `wubumm_*`/`h3_*` call in the main translation unit (77 symbols) against all headers. Three are
still undeclared in headers: `wubumm_vk_buf_flush` (void), `wubumm_vk_rmsnorm` (int), `h3_build_block_map`
(no definition found - regex artefact). **Implicit int is only fatal for pointer returns**, and
`wubumm_vk_shader_name` was the only such case. The rest are latent style defects, not crashes.
