# H3 residency: measured, correct, and net-negative on 8 GB (2026-12-01)

## What was wrong before, in three layers

1. **Wrong tier.** `H3_RESIDENT` originally pinned the INT8 *source*. Proved by probe that the
   INT8-path GEMM reads the dequantised buffers, not the source:
   `FILL dst=…0FD0 scratch=…2F50` (different allocations) and the coopmat f16 view path never
   executes for an INT8 checkpoint (no `VIEW` line, no `W-BRANCH`).
2. **The skip was missing.** `res_state[bl]` was set *before* the dequant, and the dequant
   dispatches ran unconditionally, so a "cached" block still paid full price.
3. **Buffers were twice the size they needed.** `convrot_i8_f16` declares
   `layout(binding=2) writeonly buffer OBuf { uint out16[]; }` — packed f16, two halves per uint —
   but `bq..bf2` were allocated with `sizeof(float)`. Allocating `sizeof(uint16_t)` recovers
   **~770 MB per block of VRAM with a bit-identical latent** (`bab1a2dc0f235c128f1fddfb573dd03f`).

## The measured result after all three fixes

```
N=4  block 1: 4266.9 -> 2186.8 ms   cached: -2080 ms
N=4  block 2:  514.5 ->  397.8 ms
N=4  block 3:  323.3 ->  307.1 ms
N=4  block 5: 1133.7 -> 1117.6 ms   NOT resident, 3.7x slower than N=0's 304.6
N=0  block 1: 4107.4 -> 2835.0 ms   page-cache warming alone: -1272 ms

weights total:  N=4  38426.7 ms
                N=0  37187.0 ms     <- residency is net NEGATIVE
wall:           N=0 44 s, N=4 45 s, N=5 48 s
latent md5:     d47610667bd0e1af7fe81620b948483d  for N=0/4/5  (correct)
```

Real per-block saving is ~800 ms (2080 minus the 1272 the OS page cache gives for free). But
pinning 4 blocks costs 2.94 GB, and on an 8 GB card that pushes the *streamed* blocks into
spilling: 304 ms -> 1133 ms. The loss on the many outweighs the gain on the few.

## Rules learned

- **Per-block INT8 pinning is required under r2x staging.** Uploads are recorded as a plan and
  `prepare_block_weights()` returns before the dequant, so a later pass reads this block's INT8
  bytes. Sharing one INT8 slot let block N overwrite block N-1's source; the latent changed to
  `30492ef67bd6…`. Caught by md5, reverted.
- **`convrot_i8_f16` writes f16, regardless of the C parameter names.** Size weight buffers with
  `sizeof(uint16_t)`.
- **Judge residency by total `PHASE weights`, never by the cached block alone.** Every N tested
  showed a handsome per-block saving and a worse total.

## Where the lever actually is

Not residency on this card, and not PCIe (skipping 385 MB of upload per block changed nothing).
The remaining per-step cost is the `convrot_i8_f16` dequant dispatch itself. The direction that
does not depend on VRAM headroom is **fusing the dequant into the GEMM** (`SHADER_GEMM_I8`, id 27,
4 buffers `{A, B_packed, scale, C}`, push{6}) so the f16 tier is never materialised at all.

Default stays `H3_RESIDENT=0`. Use 2-3 only when measuring, and expect single-digit seconds.
