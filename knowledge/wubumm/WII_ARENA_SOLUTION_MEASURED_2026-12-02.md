# The Wii answer, measured on this machine: expand once, serve from the image

The user's direction was to stop thinking about copying and organise so the copies disappear - the Wii
Virtual Console model, where `romcnv` "cache converts" content once into a pre-expanded image and the runtime
serves from it. Measured here, with two standalone tools that isolate the machine from the engine.

## The disk path is the ceiling, and no access method beats it

| method | throughput | 19.25 GB |
|---|---|---|
| mmap walk of the whole file (bench_mmap_read) | 2.07 GB/s wall, 2.38 GB/s copy-only | 8.1-9.3 s |
| `ReadFile` into `VirtualAlloc(MEM_COMMIT)` (bench_buffered_read) | **1.96-2.76 GB/s** | 7.0-10.0 s |
| engine per-block loader | 1.88-2.10 GB/s | 9.2 s |

All three land in the same band. **The engine was never defective here** - it is at the machine's
file-read limit. Two earlier conclusions are now corrected: "1.91 GB/s is two copies" was wrong (walking
19.5 GB simply costs that), and the arena's "9.66 GB/s" is the `PrefetchVirtualMemory` hint *returning*, not
I/O completing.

## The resident image is 5.5x faster than the disk path

| path | throughput |
|---|---|
| disk -> RAM, any method | 1.96-2.76 GB/s |
| resident buffer walk | **12.31 GB/s** |
| memcpy inside a resident 19.55 GB buffer | **10.86 GB/s** |

Full-size test: allocate 19.55 GB with `VirtualAlloc(MEM_COMMIT)`, fill it with `ReadFile` (**10.0 s,
one-off**), then serve blocks from it at 10.86 GB/s.

## What that does to the step

| phase | now | with a resident image |
|---|---|---|
| weights read | 9.15 s (183 ms/block) | **1.77 s (35 ms/block)** |
| weights upload | 8.5 s (170 ms/block, BAR writes at 2.27 GB/s) | ~1.5 s at the measured 13.12 GB/s staged rate |
| text | 3.87 s | 3.87 s (separate problem) |
| blocks | 1.02 s | 1.02 s |
| **step** | **23.2 s** | **~8.2 s (2.8x)** |

Cost: **10 s once** at startup, plus 19.55 GB of commit (63.9 GB of RAM, so it fits; the historical 37.5 GB
arena failed on commit limit, this one is half that).

## Why this is the Wii model exactly

`romcnv` does not make the optical drive faster. It pre-expands the content once into a layout the runtime can
consume directly, so the runtime never re-does the work. Here the "drive" is a 2 GB/s Windows file path and
the "runtime" is a 10.86 GB/s memory walk. Expanding once converts a per-step 9.15 s cost into a one-time
10 s cost plus a 1.77 s per-step cost.

## Implementation, in order

1. **Resident image loader**: one `VirtualAlloc` of the file size, filled by sequential `ReadFile` at startup
   (10 s, printe`d), and `wubumm_st_t` gains an optional `data_resident` pointer that `wubumm_st_find` returns
   offsets against. Every block read then becomes a 10.86 GB/s memcpy instead of a 2.38 GB/s fault walk.
2. **Staged uploads, not BAR writes**: `src/wubumm_vk2.c:227-239` currently prefers
   `DEVICE_LOCAL|HOST_VISIBLE|HOST_COHERENT` (BAR) for upload buffers. Stage through a pinned host buffer and
   `vkCmdCopyBuffer` at the measured 13.12 GB/s instead of streaming through a small aperture at 2.27 GB/s.
3. Keep the mapped path as the fallback when the image cannot be allocated.
