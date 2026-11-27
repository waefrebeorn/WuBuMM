# Streaming SSD → RAM → VRAM, and using the 64 GB properly

Everything here is measured on this rig (Ryzen 5 3600, 64 GB DDR4-3200, RTX 2080 SUPER
8 GB at Gen3 x16, NVMe) or taken from wubuwizard's own gated experiments
(`docs/STRATA_WEIGHT_STREAMING.md`, `docs/TANDEM_TIMING_CLOSED.md`).

## The four tiers, with their real costs

| tier | size | measured rate | notes |
|---|---|---|---|
| VRAM | 8 GB | ~12.6 GB/s over PCIe | resident block weights + activations |
| pinned system RAM | up to ~50 GB usable | RAM-speed once copied | must be locked or it can be paged out |
| page cache (NVMe, cached) | whatever fits | **5.97 GB/s** raw sequential on this ckpt | free, reclaimable, OS does read-ahead |
| NVMe cold | 38.4 GB ckpt | same 5.97 GB/s sequential, worse if random | 6.4 s to read the whole checkpoint once |

Link ceiling: **Gen3 x16 = 13.1 GB/s measured** (15.75 raw). The link is not the problem.

## Rule 1 — the source read is the bottleneck, not the destination

Measured in WuBuMM on a full 1-step run (50 blocks, 38.54 GB):

- CPU staging memcpy: **3.03 GB/s** (12.7 s) with write-combined host memory (memtype 3)
- the same code with HOST_CACHED memory (memtype 4): **2.69 GB/s — worse**
- raw sequential read of the same file: **5.97 GB/s**

Two conclusions that cost a hypothesis:
1. The write-combined destination was never the problem. For a pure streaming copy, WC
   writes avoid read-for-ownership traffic and are competitive with cached memory.
2. Staging is **fault-reading scattered per-tensor regions out of the mmap**, so it runs at
   half of raw sequential. Reading the block sequentially into a RAM buffer first is the fix.

(The dangerous variant is different and real: wubuwizard measured a Vulkan
`HOST_VISIBLE|DEVICE_LOCAL` mapping — VRAM over the BAR — as CPU staging at **125 s for
1 GiB**, 193x slower than a normal buffer. Never use BAR/device-local memory as a CPU
staging pool. WuBuMM now explicitly excludes DEVICE_LOCAL when choosing the staging type.)

## Rule 2 — pinned RAM is a real API call with real caveats

`wubu_pinned_pool.c` uses `VirtualLock` on Windows and `mlock` on POSIX, with an aligned
fallback when the OS refuses.

- **Windows refuses `VirtualLock` until the process working set is raised** with
  `SetProcessWorkingSetSize`. wubuwizard only got `pinned=1` after doing that.
- **Do not pin the whole 38.4 GB model.** Locking makes memory non-reclaimable; pinning
  ~38 GB on a 64 GB box invites the OS to thrash everything else. Pin a **sliding window**
  (8–16 GB, i.e. 10–20 blocks) and let the remainder live in page cache, which is free and
  reclaimable.
- Pinned pages are what make `vkCmdCopyBuffer` from host memory predictable: the OS can't
  evict the buffer mid-transfer.

## Rule 3 — overlap beats throughput

The tandem pipeline (stage A = read, stage B = upload) is worth real wall-clock:

- 1 GiB real-file A/B with a pinned 64 MiB ring: **sequential 0.641 s → tandem 0.462 s =
  1.38x** (3 runs).
- `wubu_tandem_submit()` must be a **zero-latency enqueue** (wait only for ring space, then
  return a frame id); a synchronous submit made 4×80 ms stages take 0.750 s. After the fix:
  16 frames 1.586 s vs ~2.56 s serial = **38% wall reduction, handoff gap 0.0 ms**.
- Backpressure belongs to the ring, not to each frame. Provide `wait_frame(id)` for results.
- Put `_Alignas(64)` on producer/consumer counters and per-island hot fields — sharing a
  cache line between two threads costs real time to MESI invalidation.

## Rule 4 — submission time is not throughput

Strata's own batched-DMA result: submission down **82.7%**, total transfer down only
**1.3%**, end-to-end tok/s unchanged. wubuwizard reproduced the lesson. Gate on
end-to-end chunk delivery time, never on enqueue latency.

## Rule 5 — know when prefetch cannot pay

wubuwizard instrumented H3 block loading: **block 1 load+upload 2083 ms vs compute
44822 ms (~4.4%)**. Prefetch can remove at most 4.4% when compute dominates, so it was
deprioritised. Prefetch only pays when the load is a meaningful fraction of the step —
which is exactly WuBuMM's case today (upload 5.8 s against ~43 s compute, ~13%), and even
here the ceiling is ~13%, not 2x.

## The 64 GB budget, concretely

```
 38.4 GB   f16 H3 checkpoint            (all 50 blocks; fits, live in page cache)
  8.0 GB   Windows + this agent + tools
  4.5 GB   VRAM-free headroom needed by the DiT path (measured elsewhere)
 ------
 50.9 GB   of 63.9 GB physical         -> ~13 GB slack
```

So the model **fits in page cache comfortably**, and the correct design for a resident
service is:

1. First request pays the cold read (~6.4 s for 38.4 GB at 5.97 GB/s).
2. Every later request reads from page cache — **do not re-open or re-mmap per request**.
3. Maintain a pinned sliding window of 10–20 blocks for the *next* blocks and stream
   RAM → VRAM asynchronously with a 2-deep ring.
4. Keep the DiT weights resident in VRAM where they fit; stream only what doesn't.

Expected gain on WuBuMM today: staging **12.7 s → ~3 s** per step once the source is a
sequential RAM read instead of scattered mmap faults, plus whatever the async ring hides.

## What to do, in order

1. **Read blocks sequentially into a pinned RAM buffer** (one 735 MB read per block), then
   upload from RAM. Gate: staging ≥ 10 GB/s and the latent hash unchanged (`eebe29c5…`).
2. **Pin a 10-block window** (`VirtualLock` + `SetProcessWorkingSetSize`), not the model.
   Gate: `pinned=1`, no paging, RSS stable across 3 runs.
3. **2-deep async ring** (enqueue returns immediately, `wait_frame` before compute). Gate:
   measured handoff gap ≈ 0 and staging fully overlapped with the previous block's compute.
4. Only then consider prefetch depth tuning. Measure stall time at block boundaries, not
   submission latency.
