# Looping → residency → tensor cores: the chain, with our own numbers

The question: do looped transformers give WuBuMM a speed-up? The arithmetic says looping does not
reduce FLOPs at equal depth — 50 block-passes cost 50 block-passes whether the blocks are distinct or
repeated. What looping changes is **how many DISTINCT weight sets must cross the bus and fit in VRAM**,
and on this rig that is the constraint that has been setting our ceiling all along.

## Measured baseline (448x256 step, byte-identical latent a8e6515d)

| term | time | note |
|---|---|---|
| GEMM (7 per block x 50) | 8.63 s | 4.06 of 11.15 TFLOP/s, issue-bound |
| buffer copies | 1.55 s | 550 copies at 13.12 GB/s |
| INT8 dequant | 0.88 s | vectorised, 17.6 ms/block |
| other (incl. inter-dispatch idle) | ~12.3 s | batching ruled out submit overhead |
| **step** | **23.42 s** | |

Block-LRU cache of weights: **0.0% hits**, because each of the 50 blocks is touched exactly once per
step — reuse distance exactly 50, so no replacement policy can do better (Belady included).

## The same depth from B unique blocks looped 50/B times

| B unique | loops | INT8 on disk | f16 in VRAM | fits 6.8 GB? | reuse distance |
|---|---|---|---|---|---|
| 50 | 1 | 19.5 GB | 39.1 GB | no | 50 |
| 25 | 2 | 9.4 GB | 18.8 GB | no | 25 |
| 17 | 2 | 6.4 GB | 12.8 GB | no | 17 |
| 10 | 5 | 3.8 GB | 7.5 GB | barely no | 10 |
| **8** | **6** | **3.0 GB** | **6.0 GB** | **YES** | **8** |
| 5 | 10 | 1.9 GB | 3.8 GB | YES | 5 |
| 4 | 12 | 1.5 GB | 3.0 GB | YES | 4 |
| 2 | 25 | 0.75 GB | 1.5 GB | YES | 2 |

At B <= 8 the whole model in f16 fits VRAM. That is the threshold that matters, because it is what
turns three separate costs off at once:

1. **Streaming → 0.** 1.55 s becomes one block's upload, ~0.03 s.
2. **Dequant → 0.** 0.88 s becomes zero, because the resident form is already f16.
3. **Tensor cores become available at all.** The f16 cooperative-matrix path measured 7.72 TFLOP/s on
   this card against shader 33's 4.05, so the 8.63 s GEMM lands near 3.45 s at 1.9x (loop-5 of the
   earlier research ranks the full coopmat path far higher, but 1.9x is the conservative local number).

So looping is not the speed-up by itself. **Looping is what makes the model small enough to become
resident, and residency is what makes the f16 tensor-core path possible.** The cache idea and the
tensor-core idea only compose if the distinct working set collapses first.

## What is honestly blocked

H3 ships as 50 distinct blocks. We own the checkpoint, not the training run, so we cannot retroactively
tie its weights. Two things follow:

- We cannot get B=8 on H3 without either retraining or **reusing a subset of existing blocks extra
  times at inference** (post-hoc looping), which is a quality change and must clear cos >= 0.999
  against the reference latent, or a perceptual gate if the latent alone is not the whole story.
- The residency chain above is still worth building now, because it pays on a smaller or looped model
  the moment one exists, and because the *f16 resident* path can be exercised today on the blocks we
  do hold: 8 blocks of f16 = 6.0 GB, which fits, and would let us measure the tensor-core GEMM on real
  weights instead of waiting for an architecture change.

## Next local step, independent of the papers

Build the f16 resident path on 8 of the 50 blocks and measure: does the cooperative-matrix GEMM reach
the 7.72 TFLOP/s that the f16 FFN path reported, on real H3 shapes at M=909? That number decides how
much of the 8.63 s is recoverable, before any looping question is settled.
