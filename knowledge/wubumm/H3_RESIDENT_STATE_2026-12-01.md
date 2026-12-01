# Resident INT8 weights — implementation state (2026-12-01)

## What was implemented

`H3_RESIDENT=N` in `h3vk2_safetensors_v2.c`: the first N blocks keep their **compact INT8
weights + scales pinned in VRAM** (385 MB/block), pointed at by the file-scope pointers that
`prepare_block_weights()` already swaps per block. f16 expansion stays in the shared buffers and
the dequant dispatch reruns each step, so N fits 16 blocks in 8 GB instead of 9.

Mechanism:
- `res_i8_*` / `res_sc_*` arrays + `res_state[]`, allocated up front in main (fails loudly if a
  `vkCreateBuffer` returns null, rather than assuming success).
- In `prepare_block_weights()`: repoint the 8 shared pointers to block `bl`'s slot when
  `bl < H3_RESIDENT`, skip the 8 weight uploads when `res_state[bl]` is set, always refresh the
  per-block norms (`gpu_qkw`, `norm1`, `norm2`) because those live in shared buffers.
- Non-resident blocks restore the saved shared pointers (`sh_i8_*`), so the default path is
  untouched.
- **Correctness guard**: `res_state[bl]` is only set when `wubumm_vk_r2x_mode != 1`. In r2x STAGE
  mode `wubumm_vk_upload_add` records a plan instead of executing it, so marking the block cached
  there would make the next step skip an upload that never happened and read stale bytes. With
  staging active, residency stays inert rather than silently wrong.

`build_tiled.bat` (MSVC) — **RETRACTED, see below.** An earlier note in this file claimed
"compiles clean: rc=0, no error C*, no error LNK*". That was **false**. `rc=0` came from the shell
wrapper's `echo`, not from the compiler:

```
build/build_resident.log : cl.exe invocations = 0, "BUILD OK" = 0
build/build_real.log     : cl.exe invocations = 0, rc=255
                          "The syntax of the command is incorrect."
build/h3vk2_pi_tiled_448.exe mtime = 22:34  (predates the residency patch)
```

Consequences that must not be glossed over:
1. **The residency code has never been compiled.** The segfault runs below therefore tested a
   binary that does not contain it, and say nothing about residency either way.
2. `build_tiled.bat` itself is broken in this environment — joining its `^` continuations and forcing
   CRLF did not fix it; `cl` is still never invoked. The 22:34 binary came from a *different* build
   path (the one that emits `.obj` files and links incrementally), not from this script.
3. Any future "build OK" claim must be backed by a non-zero `grep -c 'cl.exe'` on the log. A build log
   with no compiler invocation is not a build, whatever the exit code says.

## Blocker as originally observed (now known to be a stale-binary result)


## Blocker (independent of residency)

The rebuilt engine **segfaults at Block 1 for BOTH `H3_RESIDENT=8` and `H3_RESIDENT` unset**:

```
  Block 1/50: loading...
LOADSPLIT block 1 read=259.5ms          (342.6ms on the control run)
VK-UPLOAD-STG: memtype 4 flags=0xe system-RAM host-cached size=80 MB
VK-UPLOAD-STG: memtype 4 flags=0xe system-RAM host-cached size=142 MB
                       <-- SIGSEGV, rc=139, wall ~7-9 s
```

Because the control run crashes identically, the fault is **not** in the residency code: with
`H3_RESIDENT` unset the resident branch is never entered, the pointers are restored to the original
shared buffers, and `res_state[]` is unused. The crash is in the r2x/hive upload-staging path
(`VK-UPLOAD-STG`), or in whatever the rebuild newly included.

Hypotheses to test, in order:
1. `build_tiled.bat` links a different source set than the binary that last worked (the text-fix
   probe ran a binary built by a different script). Compare the object/source list.
2. The r2x staging allocator (`VK-UPLOAD-STG ... host-cached`) is being handed a size/pointer it
   no longer owns — `size=80 MB` then `142 MB` appears to be the fc1/fc2 staging regions.
3. A recent edit to `src/wubumm_vk2.c` (added `up_pipe_on` forward declaration) is benign and
   almost certainly unrelated, but it is the only other engine-side change in this window.

## RESOLVED — engine runs, residency verified (2026-12-01)

### The blocker was a use-after-free in the weight loader

`src/h3vk2_blockw.c` stored `bw->qkv_i8 = tmp` for the GPU-dequant path and then executed an
**unconditional `free(tmp)` before returning**. Every subsequent upload read freed heap, and
`h3vk2_blockw_free()` freed it a second time. On the release CRT the freed pages stayed readable, so
the engine "worked" while silently copying memory that could be reallocated underneath it — a latent
corruption bug, not merely a crash. On the debug heap it faulted at the first large copy.

Fixed by transferring ownership explicitly: `if (bw->qkv_i8 != (const int8_t *)tmp) free(tmp);`
(the free path in `h3vk2_blockw_free` already releases it).

### Build system

`build_tiled.bat`'s long inline `cl` command cannot be parsed by `cmd`, and `build_engine.bat`
inherited the failure through `call`. Replaced with a response file:

```
build_h3.rsp   (args; forward slashes; /link at the end)
build_rsp.bat  (vcvars + `cl @build_h3.rsp`)
```

Gate: `BUILD OK` in the log **and** the exe mtime advances. `grep -c cl.exe` is invalid — batch does
not echo commands.

### Measured result (verified)

```
                                    wall     PHASE weights     output
H3_RESIDENT=0    (stream all)       39 s     32,102 ms         md5 bab1a2dc0f235c128f1fddfb573dd03f
H3_RESIDENT=16   (5.75 GB pinned)   32 s     26,396 ms         md5 bab1a2dc0f235c128f1fddfb573dd03f
                                                            -> BYTE-IDENTICAL, 18% faster
```

Per-block weight cost drops from ~510 ms to ~310 ms for streamed blocks once 16 are resident; the
first block absorbs the 7.0 s resident load. These numbers are from an `/Od` debug build, so the
release figure should be better still.

### Secondary defect found and fixed on the way

`stg_copy_run()` sized `HANDLE th[16]` / `stg_copy_job_t job[16]` while `stg_copy_threads()` returns
the machine's core count; now clamped to `STG_MAX_WORKERS` and the handle array is zeroed.

## What is NOT claimed


Residency is **not measured in the engine**. The 3.30x / 32.46 s figure comes from
`tools/bench_int8_stream.c` (weight movement only, isolated). Until the engine runs a full take with
`H3_RESIDENT=0` producing a bit-identical latent, and `H3_RESIDENT=16` producing a faster one, the
feature is implemented-and-unverified. Do not quote it as an engine speedup.

## Measurement baseline to compare against

```
tools/bench_int8_stream.c, 4-step take, all 50 blocks
  resident=0   40.61 s    2.63x
  resident=16  32.46 s    3.30x   (5.75 GB, nvidia-smi peak 7533/8192 MiB at resident=24)
cold first pass 454.9 ms/block vs warm page cache 203.1 ms/block -- always state which.
```
