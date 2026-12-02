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
