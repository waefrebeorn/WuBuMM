# Why the loader runs at 1.05 GB/s while the arena runs at 9.66 GB/s

## The mechanism, from the source

`h3vk2_safetensors_v2.c:227`: "Background weight prefetch: mmap'd safetensors is read-only/thread-safe."
The checkpoint is memory-mapped, so every per-block weight read is a **demand page fault**, not an I/O
request. 385 MB per block at a 4 KiB page is **98,560 faults per block**, and 50 blocks is 4.93 M faults per
step.

Two numbers from our own logs bracket the problem:

| path | throughput | per 19.25 GB |
|---|---|---|
| ST-ARENA prefetch, pure sequential touch | **9.66 GB/s** (19.5 GB in 2.2 s) | 2.0 s |
| per-block loader (block loop) | **1.05 GB/s** (19.25 GB in 18.36 s) | 18.4 s |

Same file, same API, **9.2x difference**. So mmap is not inherently slow here - and the published evidence
agrees it should not be:

- Himanshu, "554 million ticks and the wrong reason mmap loses": profiling 22 GB of CSV, **mmap beat `read()`
  by 1.2-1.3x while the data fit in RAM and fell to 0.78x only once it exceeded physical RAM**. 19.5 GB
  against 63.9 GB of RAM is inside the regime where mmap should WIN. The post's conclusion is the useful
  part: **"the fault policy, not the page size"** governs it, and once pages must come from storage **"every
  fault is a blocking trap, and a sequential scan produces a lot of them."**
- Crotty et al., CIDR 2022 ("Are You Sure You Want to Use MMAP in Your Database Management System?")
  recommends buffered reads over mmap for large scans, for the same reason.

Our block loop is the worst case for that fault policy: it touches a block's tensors **interleaved with INT8
dequantisation on the CPU**. The kernel cannot keep readahead ahead of a consumer that stalls on every fault,
so each of the 98,560 faults per block becomes a blocking trap. The arena prefetch, by contrast, does nothing
but touch pages sequentially, which is exactly the pattern readahead was built for - hence 9.66 GB/s.

## The fix, in order of expected value

1. **Decouple reading from consuming.** A dedicated reader thread does sequential buffered reads (or a
   sequential touch of the mapped range) into a staging ring of 2+ blocks, while the dequant thread consumes
   the previous slot. This restores the arena's access pattern without changing the data path. Target: the
   loader approaches the arena's 9.66 GB/s, i.e. 367 ms/block -> ~40 ms/block.
2. **`PrefetchVirtualMemory()`** (Windows, kernel32) on the next block's mapped ranges before it is needed.
   This is the API built for exactly this failure: it faults ranges in asynchronously so the consumer does not
   pay a blocking trap per page. Cheapest possible change - one call per block, no restructuring.
3. Only if both fail: copy from an arena-resident buffer instead of faulting the mapped file (host memcpy at
   ~10 GB/s, 385 MB = ~38 ms).

## What this is worth

At 40 ms/block instead of 367 ms: **50 x 327 ms = 16.4 s saved**, step 23.25 s -> **6.9 s (3.4x)**.
For comparison, every other lever in the project: residency 1.51 s, GEMM issue rate 3.96 s, looping ceiling
1.07x. The loader is worth more than all of them together, needs no model change, and its root cause is now
named rather than guessed.

## Test that decides it

`H3_WLOAD_SPLIT=1` (added this session) stamps `h3vk2_blockw_load` itself, so read+dequant is separated from
the rest of the 367 ms phase. If read+dequant is ~350 ms of the 367, the fault policy is the whole problem and
fix 1 or 2 applies. If it is small, the remainder is the VRAM upload and the target changes.

## MEASURED split (H3_WLOAD_SPLIT=1, latent a8e6515d, cum 23,265.3 ms)

| component | per block | x50 | effective rate | share of step |
|---|---|---|---|---|
| read + INT8 dequant (`h3vk2_blockw_load`) | **197.7 ms** | 9,687.9 ms | 385 MB / 0.198 s = **1.95 GB/s** | 41.7% |
| remainder: VRAM upload + prefetch wait | **169.5 ms** | 8,475.9 ms | 385 MB / 0.170 s = **2.27 GB/s** | 36.4% |
| weights phase total | 367.2 ms | 18,359.9 ms | 1.05 GB/s | 78.1% |

So the 367 ms is not one problem, it is two nearly equal ones, and they need different fixes:

1. **Read+dequant at 1.95 GB/s.** That is page-cache speed, matching the 2.20-2.57 GB/s measured earlier and
   confirming the mmap fault-policy diagnosis: the arena touches the same file at 9.66 GB/s. Fix is the
   reader/consumer decoupling or PrefetchVirtualMemory. Ceiling: 9.69 s -> ~2.0 s, **7.7 s saved**.
2. **Upload+wait at 2.27 GB/s.** This is not the loader at all - it is the host-to-device path, running at
   roughly one sixth of what the transfer probes measured (13.12 GB/s staged). Ceiling: 8.48 s -> ~1.5 s,
   **7.0 s saved**.

Together: **14.7 s of the 23.27 s step**, taking it to ~8.6 s (2.7x) - and both fixes are inside the
streaming path, not the model, not the math, not the loop.

## The fault hypothesis is DEAD. The 196 ms is CPU dequant.

Two runs, same binary, latent a8e6515d both times:

| configuration | WLOAD mean | weights phase mean | cum |
|---|---|---|---|
| baseline | 197.7 ms | 367.2 ms | 23,265.3 ms |
| `H3_PREFETCH_MMAP=1` (existing accessor-level prefetch) | 198.5 ms | 367.2 ms | 23,304.4 ms |
| `H3_PREFETCH_NEXT=1` (new: fault the whole next block in, one block of cover) | **196.0 ms** | **366.1 ms** | **23,192.3 ms** |

Prefetching the entire 369.8 MB next-block span a full block ahead moved the number by 1.7 ms. That is
within run-to-run noise, and it falsifies the page-fault diagnosis: if the loader were paying demand faults,
faulting the range ahead under 367 ms of cover would have collapsed it toward the arena's 9.66 GB/s.

**Conclusion: the pages are already resident and `h3vk2_blockw_load`'s 196 ms is CPU work** - the INT8 ->
f32/f16 repack with ConvRot rotation, done on the host for 369.6 MB per block. 196 ms x 50 = **9.6 s of the
23.2 s step is host CPU dequantisation.**

That is a much better position than a page-fault fix, because **the GPU version already exists and is already
verified**: the vectorised `convrot_i8_f32` kernel measures **19 ms/block, bit-exact**, and the f16 variant
passed its gate with `written 38535168/38535168` and cos 1.0000000. At 19 ms instead of 196 ms the read+dequant
half drops from 9.6 s to 0.95 s: **8.65 s saved**, without touching the model, the maths or the loop.

Combined with the 8.5 s upload half (170 ms/block at 2.27 GB/s against a measured 13.12 GB/s ceiling), the
whole weights phase is attackable: 18.3 s -> ~3.5 s, step 23.2 -> ~8.4 s (**2.8x**).

### Ordered next steps
1. **Wire the verified GPU dequant kernel into the block load path** - highest value, code exists, gate exists.
2. Then the upload half: 170 ms/block at 2.27 GB/s is one sixth of the measured staged ceiling.
3. Page prefetch is closed as a lever; leave `H3_PREFETCH_NEXT` in-tree but off.

## Correction: dequant is ALREADY on the GPU. So what is the 196 ms?

The engine's own line says `WEIGHT_DEQUANT: GPU` (and crucially it does NOT say "+ CONVROT UNROTATE", so
`convrot` is 0 for this checkpoint - the comfy_quant blob does not carry `convrot:true`, matching the loader's
own note that these int8 linears are plain and match the F16 checkpoint at cos 0.999896). The six
`wubumm_vk_convrot_i8_f32` calls at `h3vk2_safetensors_v2.c:701-718` are therefore dormant for this file, and
`gpu_dequant` is already 1.

So the earlier "the 196 ms is CPU dequant" is **wrong**, and the CPU-dequant fix is not the lever. The 196 ms
is inside `h3vk2_blockw_load` but it is not dequantisation. What remains in that call:

1. the INT8 bytes still have to leave the mapping - 369.6 MB per block, whether by fault, read, or copy;
2. `wubumm_st_get_raw(st, name, ST_DTYPE_F16)` (line 56 etc.) may perform a per-element dtype conversion on
   the host rather than a bulk copy, and a scalar loop over 369.6 MB lands squarely at the ~1.9 GB/s observed;
3. the staging upload into `scratch_f16`.

The page-fault explanation is already falsified by `H3_PREFETCH_NEXT` (196.0 ms with a full block of cover).

### The discriminating probe, cheap and decisive

Time a **bulk memcpy of one block's 369.8 MB range into a scratch buffer**, with nothing else running:

- if bulk copy is ~40 ms (9-10 GB/s) while the load is 196 ms, the remaining ~156 ms is a **scalar per-element
  conversion** on the host, and the fix is a bulk memcpy plus the already-verified GPU widen kernel
  (`convrot_i8_f16` / the widen path). Expected: 196 -> ~50 ms/block, **7.3 s saved**.
- if bulk copy is ~196 ms, the mapping itself is slow on this volume and the fix is a different read path
  (buffered `read()` into an aligned staging ring, which the mmap literature says wins once the fault policy
  is the limiter).

Either way the number is one probe away and it decides between two different rewrites, so it goes first.

## MEASURED: bulk copy from the mapping is 61 ms. The loader is 196 ms.

Direct probe against the same file the engine maps, best of 3, block-sized span:

    blocks.1  369 MB bulk copy  60.7 ms  = 5.93 GB/s
    blocks.25 369 MB bulk copy  63.8 ms  = 5.65 GB/s

So the mapping can move a block in **61 ms**, and `h3vk2_blockw_load` takes **196 ms**. The missing
**135 ms per block (69% of the call) is per-element work on the host**, not I/O, not page faults, and not
dequantisation (which the engine reports as already on the GPU).

### What that is worth, and what to change

| component | now | achievable | x50 |
|---|---|---|---|
| block read | 196 ms | ~61 ms bulk copy | 9.8 s -> 3.05 s (**6.75 s saved**) |
| conversion to the device format | inside the 196 ms | GPU widen (exists) | included above |
| upload + wait | 170 ms | <= 74 ms at the 13.12 GB/s measured ceiling | 8.5 s -> 3.7 s (**4.8 s saved**) |

Both together: weights phase 18.3 s -> ~6.8 s, step 23.2 -> **~11.7 s (2.0x)**, with no model change.

### The change, precisely

In `h3vk2_blockw_load`, replace the per-tensor `wubumm_st_get_raw(..., ST_DTYPE_F16)` element-wise path with
(a) one bulk copy of the block's contiguous 369.8 MB span into the staging buffer - the density measurement
proves a single memcpy covers it - and (b) the widen/convert step on the GPU, where `convrot_i8_f16` already
passes its gate at `written 38535168/38535168` and cos 1.0000000.

This is now a targeted refactor of one function with a measured target, not an investigation. Every hypothesis
between the phase table and here has been falsified in order: kernel setup (0.4 ms), batching (0 gain), timer
resolution (0.7%), page faults (1.7 ms with a full block of prefetch cover), CPU dequant (engine reports GPU).
What is left is a per-element loop that a memcpy and a verified kernel already replace.

## Addressing is the lever (user's point, confirmed in our allocation code)

`src/wubumm_vk2.c:227-239` allocates upload buffers by **preferring
`DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT` (BAR memory)** and only falling back to plain HOST_VISIBLE if
that fails. On a 2080 SUPER the BAR window is a fraction of the 385 MB block, so writing a block's weights via
a host pointer lands in the classic BAR-write trap: the host is streaming into a small aperture with no
copy engine involved, which is exactly the **2.27 GB/s** measured for the 170 ms upload half.

The engine already measured the alternative on this same rig: **13.12 GB/s** for staged copies - the same
bytes, a different address, 5.8x faster. So the upload half is not a bandwidth limit, it is an allocation and
addressing choice.

The same principle explains the read half. `tmp` is a plain `malloc` staging buffer filled by
`h3vk2_wload_i8`, and the whole block then has to leave the mapping into it; a bulk copy from the mapping
measures **5.93 GB/s (61 ms)**, while the engine achieves 1.95 GB/s (196 ms). Whatever the intermediate step
is, it is not a memcpy of aligned contiguous memory, and alignment plus width of the copy is what sets that
5.93 -> 1.95 gap.

### Consolidated target, both halves addressed properly

| path | now | with correct addressing | basis |
|---|---|---|---|
| block read | 196 ms/block | ~61 ms | bulk mapped copy measured at 5.93 GB/s |
| upload | 170 ms/block | ~30 ms | staged 13.12 GB/s measured on this rig |
| weights phase | 18.3 s | ~4.6 s | 50 x (61 + 30) ms |

Step 23.2 s -> **~9.5 s (2.4x)**, and neither change touches the maths: one is "stop writing through a BAR
aperture", the other is "copy contiguous aligned bytes instead of per-element work".

The general lesson for the rest of the engine, which is the user's point stated as a rule: **the same tensor at
a different address, alignment, or memory type runs at a different speed and exposes a different TFLOP
ceiling.** Buffer placement is a performance parameter, not an implementation detail.

## Probe correction: 1.91 GB/s is the signature of TWO copies, not of reuse

    one copy, mmap -> fresh buffer      59.9 ms   6.02 GB/s
    two copies, mmap -> temp -> buffer 188.2 ms   1.91 GB/s

The second arm is NOT evidence that a reused destination is slow - `buf[:] = mm[...]` allocates a 369 MB
temporary first, so it performs two copies. Read correctly, it is a calibration:

**1.91 GB/s == two 369 MB copies. The engine's loader runs at 1.88 GB/s, i.e. the same signature.**

So `h3vk2_blockw_load` is paying roughly two passes over every block, while one pass costs 59.9 ms. And it is
NOT `h3vk2_wload_i8`, which is already a plain `memcpy` (`src/h3vk2_wload.c:52`) - the duplicate pass lives
next to it. The documented candidate is the r2x staging path, which by its own comment does an
"mmap->host memcpy" and is active whenever residency is off.

Expected if the second pass is removed: 196 -> ~60 ms per block, **6.8 s off the step**, before the upload
half is touched at all.

### Next instrument (localises it in one run)
Four timers around the four matrix copies (qkv, out, fc1, fc2) plus one around the r2x staging memcpy, summed
per block. If the four copies total ~60 ms and staging is ~130 ms, the duplicate pass is named exactly and the
fix is to delete it or make residency the default.
