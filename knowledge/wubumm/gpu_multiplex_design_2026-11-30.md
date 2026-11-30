# Multiplexing the H3 engine: GPU queue overlap + CPU task ordering (design, 2026-11-30)

Grounded in: Khronos Vulkan ML-Inference tutorial "Advanced Memory Management: Breaking the Memory
Wall" (ping-pong weight buffers + timeline semaphores for layer streaming), nvpro-samples
`vk_timeline_semaphore`, and Khronos "Maximizing Throughput: Identifying Overlap Candidates".
Our own numbers: 735 MB/block, load+upload 154 ms (4.8 GB/s, at bandwidth), DP wait 683-698 ms/block,
PHASE blocks 2196 ms per 2-step run.

## 1. The measurement that decides the design (do this FIRST, one run)

We have two contradictory figures for per-block GPU compute:
  * `TIMING block N ... compute=1056-1073 ms`
  * `PHASE blocks 2196 ms` for all 50 blocks (= 44 ms/block)
Both cannot be true. Until one is right, any overlap design is a guess. Instrument per block:
`t_submit -> t_fence_signaled` (pure GPU time) vs `t_fence -> t_next_submit` (CPU gap).
Expect the answer to be ~44 ms compute + ~600 ms of something that is NOT compute -- most likely the
current code waits for a fence per block and the "wait" absorbs upload of the *same* block that was
submitted earlier (serialised), or includes the dequant batch.

## 2. GPU: ping-pong weight buffers + timeline semaphores (per Khronos ML tutorial)

Structure, per the reference architecture:

    transfer queue:  upload(block i+1) -> signal timeline T=t(i+1)
    compute queue:   wait T=t(i)  -> GEMMs(block i) -> signal C=c(i)

  * Two weight buffers (A/B). While compute reads A (block i), the DMA engine fills B (block i+1).
  * One timeline semaphore for "weights ready", one for "compute done". No binary semaphores: they
    cannot unblock two queues from one signal, which is exactly this pattern.
  * CPU is never in the loop for GPU-GPU sync; it only submits.
  * Memory: 2 x 735 MB = 1.47 GB for the ping-pong pair. On 8 GB with activations, that fits -- but
    measure peak before committing, and fall back to ping-pong per matrix (qkv/out/fc1/fc2) if not.

Expected gain, honestly bounded by our numbers: **at most the transfer time, 154 ms/block (7.7 s/step)**,
and only if compute per block is >= 154 ms. If compute really is 44 ms/block, overlap hides ~29 % of the
transfer and the rest is exposed -- which is why #1 must be measured before building #2.

## 3. GPU: order the GEMMs to multiplex the SM (within a block)

Per block the matrices are qkv (21504x5376), out (5376x7168), fc1 (28672x5376), fc2 (5376x14336).
Today they are dispatched serially. Two structural wins:
  * **Split-K on the wide ones**: fc1/qkv produce far more rows than the SM count can fill; split K into
    2-4 slices with atomics or a reduction pass so the last wave is not 30 % empty. Tile 64x64 with 4x4
    registers already exists in gemm_i8_rb.slang -- add split-K there rather than a new kernel.
  * **Two concurrent GEMMs on two queues** only pays if each is under-occupied. Given measured compute is
    small relative to transfer, this is the LAST thing to try, not the first.
  * **Never `vkQueueWaitIdle` between dispatches inside a block** -- record the whole block into one
    command buffer and submit once with a single fence. (The code comment already says a one-submit
    refactor exists for the weights; apply the same to compute.)

## 4. CPU: thread and order the tasks (the memory-accelerator role)

The CPU's job per the owner's directive is: page-cache reads, pinned staging, prefetch, hashing. Order
matters more than threads:

    1. reader threads (2-4): mmap/page-cache read of block i+2 shards -> staging slot (bounded queue)
    2. hasher thread (1): integrity/scale validation, off the critical path
    3. submit thread (1): records + submits per block, never blocks on fences
    4. main thread: only decides order and handles the sampler

Rules that keep it honest:
  * Bound every queue. An unbounded prefetch queue turns a 64 GB machine into a swap storm.
  * One thread owns each staging slot (no two threads memcpy into the same slot).
  * CPU must never touch the f16 weight buffer after it is submitted -- that is the GPU's.
  * Measure with per-thread timers, not wall clock: the win is in overlap, and wall clock hides which
    thread was idle.

## 5. Order of work (each gated on a measurement)

  1. Resolve per-block compute vs wait (#1). One run, prints two numbers.
  2. If transfer is exposed: ping-pong + timeline semaphores (#2). Gate: same latent, bit-identical.
  3. Split-K on qkv/fc1 in gemm_i8_rb (§3). Gate: PHASE blocks drops with cos = 1.0.
  4. CPU task pipeline (§4) only after 2-3, because the CPU is <3 ms/block today and cannot be the
     bottleneck until the GPU side stops stalling.
