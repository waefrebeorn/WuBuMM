# HIVE RING FIFO — per-block weight slots

Status: design + core allocator implemented (`src/wubu_hive.c`, self-tested).
Not yet wired into the H3 block loop.

Derived from **NV64 Ring Buffer** (`wubuwizard/MADE_AGENTICALLY_BY_HERMES.md` §7.5) — the
"CPU/GPU tandem pipeline using ring buffer for continuous compute" design that was never
implemented. This is that idea applied to the one place WuBuMM actually needs it: per-block
weights that must stream from the page cache into VRAM faster than the block computes.

## The problem it replaces

Today each per-block weight tensor gets its own buffer and its own parity expression:

    scratch_f16   PAR_BY(bl)      qkv, out (and fc1/fc2 on the non-f16 path)
    fg16          FG_BY(bl)       fc1 first half
    f1_16         F1_BY(bl)       fc1 second half
    f2_16         F2_BY(bl)       fc2

Four buffers, four macros, four chances to disagree. They did disagree: the GPU-widen path
reads `bq/bk/bv/bo`, the DMA writes `scratch_f16`, and with parity on they resolved to different
halves — a deterministic wrong latent (hash `00efeb5b`) plus a 50 s run from denormal arithmetic,
and **the wrong answer did not change across three different fixes** (L165). That is the signature
of a class of bug, not a bug: the slot decision is spread across the code instead of made once.

## The hive

One arena, N slots, fixed intra-slot layout:

    hive buffer
    ├── slot 0  [ qkv | out | fc1_gate | fc1_up | fc2 ]
    ├── slot 1  [ qkv | out | fc1_gate | fc1_up | fc2 ]
    └── slot N-1 ...

* **Intra-slot offsets are computed once** at create time from the model geometry and never
  change. Every tensor's address inside a slot is a constant.
* **The slot index is chosen once per block instance**, at the single point where a block is
  scheduled. Everything downstream — DMA destination, widen destination, GEMM weight argument —
  uses `hive_addr(off) = slot_base + off`. No per-buffer macros, no per-buffer parity.
* This is what kills the bug class: there is exactly one decision, in one place, and it is
  impossible for the widen path and the GEMM path to disagree because neither of them computes
  an address.

## Ring discipline (the FIFO part)

Blocks are consumed in order, so a simple ring is correct:

    slot(i) = i % N                      where i = monotonically increasing block instance

    upload(i + 1) writes slot((i+1) % N)  while  compute(i) reads slot(i % N)
    a slot may be reused only once the block that occupied it has COMPLETED

`N = 2` is plain double buffering. `N = 3` absorbs jitter (a slow DMA does not stall the next
upload) at the cost of one more slot of VRAM. Measured per-block weights ~735 MiB staged and
peak VRAM 4523–5257 MiB of 8192, so `N = 2` fits comfortably (~1.5 GB) and `N = 3` is the
ceiling to check with nvidia-smi before enabling.

Reuse is guarded by a completion tick per slot, not by a CPU fence wait: a slot is released only
when its block's completion tick has been observed. That is the whole point — the CPU never
blocks on the transfer, it just refuses to reuse a slot still in flight.

## What the slot contains (H3 geometry, f16 path)

| tensor | elements | note |
|---|---|---|
| qkv | 3 * IH * H | widened into the slot for the coopmat GEMM |
| out | H * IH | widened |
| fc1 gate | FD * H | raw f16, tensor-core FFN |
| fc1 up | FD * H | raw f16 |
| fc2 | H * FD | raw f16 |

`IH = 7168, H = 5376, FD = 14336`.

## Wiring plan (next unit of work)

1. Create the hive at engine init with `N` from `H3_HIVE_SLOTS` (default 2), publishing the
   five intra-slot offsets.
2. Replace the four buffers with hive accessors; delete `PAR_BY/FG_BY/F1_BY/F2_BY` entirely.
3. Choose the slot once per block in the block loop (`hive_slot_for(i)`), store it in the loop's
   own state, and pass it down as an argument — never recompute it from an index inside
   `prepare_block_weights`, which is where the physical-vs-logical mix-up came from (L165).
4. Submit the replay DMA for block `i+1` and wait only on `i`'s completion before its first
   weight read. That is the 6.8 s.
5. Gate on bit-identical `4a18d01e` with `H3_HIVE_SLOTS=1` (single slot = today's behaviour)
   AND `=2`, then measure the wall.

Step 5 is the important one: **slots=1 must reproduce today's exact bytes.** If it does not, the
hive layout is wrong and the whole measurement is meaningless — the same trap the deferred-wait
experiment fell into when it changed the hash and nearly got read as a speedup.
