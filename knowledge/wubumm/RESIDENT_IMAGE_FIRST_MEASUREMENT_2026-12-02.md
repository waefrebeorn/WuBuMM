# Resident image: reads 5.5 s faster, uploads 6 s slower, net -2.06 s/step steady state

`H3_RESIDENT_IMAGE=1` is implemented (allocate the file size, `ReadFile` it once, serve every tensor read
from committed memory, fall back to the mapping on failure). First measurement, latent `a8e6515d` unchanged:

     RESIDENT-IMAGE: 19.55 GB in 8.4 s (2.51 GB/s), served at memcpy speed

| metric | mapping | resident image | delta |
|---|---|---|---|
| WLOAD (read+copies) per block | 196.0 ms | **83.9 ms** | **-112 ms (5.5 s over 50)** |
| copies inside it (WDEEP) | 183 ms | **83-143 ms** | -100 ms |
| weights phase mean | 366.1 ms | **376.1 ms** | **+10 ms** |
| upload half (weights - WLOAD) | 169.5 ms | **~292 ms** | **+123 ms (6.1 s)** |
| PHASE text | 3,872 ms | **9,720 ms** | +5,848 ms (= the 8.4 s expand) |
| cum | 23,192 ms | 29,531 ms | +6.3 s |

**The read half did exactly what was predicted.** The prediction that failed is the upload half: writing through
the BAR aperture now reads out of a 19.55 GB anonymous buffer that Windows can trim, instead of out of a
page-cache-backed mapping, so the driver's source access got slower (169 -> 292 ms/block).

Steady state, subtracting the one-time expand: 29,531 - 8,400 = **21,131 ms vs 23,192 ms = 2.06 s faster per
step**, with the 8.4 s amortised after the first step. That is much less than the 7.4 s the read improvement
alone promised, because the upload regression eats 6.1 s of it.

## What this proves and what it does not

- PROVEN: serving weights from resident memory instead of the mapping is worth **112 ms/block**. The read half
  is solved.
- NOT SOLVED: the upload half is still a BAR-aperture write, and it is now the single largest term in the
  weights phase (292 of 376 ms per block, 14.6 s of the step).
- The two changes are coupled: you cannot take the read win without fixing the upload source, because the
  resident image is a worse BAR source than the mapping was.

## Next, in order

1. **Stage the upload** through a small pinned ring buffer and `vkCmdCopyBuffer`, so the source is a 8-16 MB
   tightly-wound buffer that stays hot, at the measured 13.12 GB/s, instead of a host pointer into a 19.55 GB
   allocation. Expected upload 292 -> ~30 ms/block (1.5 s), read 1.77 s, weights phase ~3.3 s.
2. `VirtualLock` the resident image (or the current block window) if staging alone does not stop the trimming;
   needs the working-set quota raised, so it is second.
3. Then the step is text 3.87 + weights ~3.3 + blocks 1.0 = **~8.2 s**, matching the earlier projection - but
   only with both halves fixed.
