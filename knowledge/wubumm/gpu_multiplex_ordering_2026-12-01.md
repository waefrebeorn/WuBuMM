# Ordering and multiplexing GPU work: what the measurements and the literature actually say

Sources read for this (2026-12-01):
  * Khronos Vulkan tutorial, "Maximizing Throughput: Identifying Overlap Candidates" -- pair
    LATENCY-bound work with COMPUTE-bound work; use a queue family with compute but NOT graphics for a
    truly async queue; use ONE TIMELINE PER ENGINE, not one global timeline, and coordinate only where
    strictly necessary.
  * nvpro-samples/vk_timeline_semaphore -- a binary semaphore cannot unblock two queues from one signal
    (implicit unsignal); timeline semaphores exist precisely for RAW/WAR pairs across queues.
  * LunarG "Concurrent Execution and Synchronization 2" -- asynchronous compute needs separate hardware
    engines; on one queue the GPU still overlaps internally, so "more queues" is not automatically
    "more throughput".
  * arXiv 2409.02227, "Global Optimizations & Lightweight Dynamic Logic for Concurrency" -- **running two
    GEMMs concurrently gives only ~10% geomean improvement over running them sequentially** (7% at 16
    concurrent). The gain that IS available comes from occupancy and wave management: smaller tiles /
    fewer waves let kernels share the CUs, and the paper measures 1.22x on two concurrent GEMMs from that
    alone. Kernels with big LDS/register footprints reduce occupancy and overlap both.

## What that means for OUR numbers

Measured today: VAE decode at 16581 tokens costs 3.921 TFLOP per block in 14.05 s = **279 GFLOPS, ~1.1%
of the 2080 SUPER's 26 TFLOPS fp16 peak**. Weight upload is 47 ms of a 14 050 ms block (0.3%).

So the ordering of effort is forced by arithmetic:
1. **279 GFLOPS is not a synchronisation problem.** A kernel at 1% of peak is not waiting on a semaphore;
   it is starved of work per SM or running fp32 shared-memory tiles instead of cooperative-matrix ops.
   Per the arXiv result, even PERFECT multi-queue GEMM overlap buys ~10%, while fixing occupancy and
   using tensor cores is the 36x. Multiplexing before that is arranging deck chairs.
2. **CPU threading cannot matter yet.** The CPU side of a block is ~0.3% (47 ms of 14 050 ms). Threading
   it now optimises noise. It matters AFTER the GPU is 10x faster, and its job then is bounded prefetch
   queues, not parallel maths.
3. **What multiplexing IS worth, once the kernel is fast:** overlap the 47 ms weight upload of block i+1
   with the compute of block i on a dedicated transfer queue with a timeline semaphore, and overlap the
   read+normalise of block i+2 on the CPU. Those overlap with COMPUTE -- which is exactly the Khronos
   "latency-bound next to compute-bound" rule. GEMM-next-to-GEMM is the 10% case, so it goes last.

## The concrete ordering, with the gate for each step

  1. `vae_gemm()` -> cooperative-matrix kernel (gemm_v9 contract: 3 buffers, push{6}).
     Gate: cos >= 0.999 vs the 36-block reference, and s/block measured.
  2. Tile/wave audit: at T=16581 and tile 128x64 the M dimension alone gives ~130 tiles, N=3072 gives 24 --
     check the grid actually fills the SMs and split K when a wave is mostly empty.
  3. Flash-style attention tiling (1126 of 1961 GMAC, plus the 1.1 GB materialised score matrix).
  4. Transfer-queue prefetch of block i+1 (timeline semaphore), overlapping the 47 ms upload.
  5. Two compute queues with per-engine timelines, ONLY for genuinely independent work (e.g. audio VAE
     while video VAE runs). Expect ~10%, not 2x.
  6. CPU pipeline with bounded queues (read/prefetch/hash/submit), one owner per staging slot.

Steps 1-3 are the speed. Steps 4-6 are the polish, and they only become visible after 1-3 land.
