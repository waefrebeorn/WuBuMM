# The step is 79% weight-streaming. Attribution from the engine's own phase table.

The whole-step phase table was in the log the entire time. Summed from `build/_q_tmr2.log` (2-step INT8,
448x256, latent a8e6515d, cum 23,251.6 ms):

| phase | ms | share |
|---|---|---|
| text (Qwen3-VL-32B layer-50 encoder) | 3,872.4 | 16.7% |
| **weights (50 block loads)** | **18,363.6** | **79.0%** |
| blocks (the actual transformer compute) | 1,015.0 | 4.4% |
| vae + save | 0.7 | 0.0% |
| total | 23,251.7 | 100% |

Per-block weights phase: n=50, mean **367.3 ms**, min 288.0, max 2,372.4 (the first block is the outlier,
matching the earlier 2,372 ms cold-start seen across runs).

## Why this settles every open question

- **It resolves the "13.3 s outside the profiled window".** The profiler window covers ~9.9 s; the weights
  phase is 18.4 s of host-side work with only part of its upload visible in the device clock. There was never
  a mysterious GPU bubble - the missing time was the loader.
- **It explains the impossible ledger arithmetic** (kernels + gap + copies = 20.0 s inside a 9.9 s window):
  the gap accumulator spans phases whose host-side time the device clock does not see.
- **It contradicts the "memory-bound / PCIe-bound" framing in the research.** The research computed one
  checkpoint pass at 13.12 GB/s = 1.47 s. That is the pure DMA cost. The loader is taking 18.4 s for the
  same bytes: **19.25 GB / 18.36 s = 1.05 GB/s effective**, eight times worse than the link.
- **It makes looping worth almost nothing and the loader worth everything.** Looping at B=4 removes 46 of 50
  loads: 46 x 367 ms = **16.9 s** of the loader. But the same saving is available WITHOUT changing the model
  at all, by making each load run at the speed the engine already achieves elsewhere.

## The engine already demonstrates the target speed

`ST-ARENA: prefetch OK (19.5 GB in 2.2 s, 9.66 GB/s)` appears in the same log. The arena reads the entire
checkpoint at **9.66 GB/s** - 9.2x faster than the per-block loader path - and then the per-block path
appears to re-read/re-dequantise it anyway.

At 9.66 GB/s the same 19.25 GB costs **2.0 s instead of 18.4 s: a 16.3 s saving, step 23.25 -> 6.9 s (3.4x)**.
That is larger than every other lever in this project combined, and it needs no looping, no distillation, no
merge and no retraining.

## Also flagged: a dequant dump printing zeros

The log contains `QKV dequantized (first 10): 0.000000 ...` for both the first 10 and 100-110 ranges. Either
the dump reads a buffer before dequantisation lands, or the dequant output is genuinely zero there. The latent
md5 is correct, so the main path is producing right answers - which points at the dump reading the wrong
buffer - but it must be confirmed, not assumed, because a zeroed dump would hide a real defect.

## Next measurements, in order

1. Split the 367 ms weights phase into **read / dequant / upload** with three stamps. That number decides
   everything: if read is the bulk, the arena must be wired into the block loop; if dequant is the bulk, the
   CPU INT8 path is the target; if upload is the bulk, the transfer queue configuration is.
2. Compare one block's weights phase with `H3_ST_ARENA=1` versus off, same latent gate.
3. Only then revisit looping, which now competes against a 16.3 s loader fix rather than being the only lever.
