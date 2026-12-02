# Looping vs the engine's own numbers: the five loops joined, and what they actually say

Five research loops landed (LOOPED_TRANSFORMERS_1..5_*.md, 36-row paper ledger, all dates machine-checked).
Joined against our own measurements, they **invert the plan I was building**. Recorded as measured, not
defended.

## What the record says, in order of certainty

1. **H3 is not looped and no looped H3 exists.** Official model card: 33B-parameter dense single-stream
   Transformer, roughly 13B of it in AdaLN branches, no loop and no weight tying. Our own 0.0% block-cache
   hit rate over a 50-block cycle was the same fact measured from the other side.
2. **Post-hoc looping is weak.** Bare x <- block(x) "usually degrades". The only replicated win is DAMPED
   looping, x <- (1-1/K)x + (1/K)g(x), worth +2.64 pp MMLU-Pro on Qwen3-4B but ~0 pp at 9B, and LoopTitan
   reports that parameter revisit itself "buys almost nothing". Shipped loop counts are 2, not 50.
3. **Training-time tricks do not retrofit.** Sandwich norm, 2h -> h re-injection, 1/N residual scaling, and
   the absence of step conditioning are all properties of how a looped model was TRAINED. None applies to a
   frozen checkpoint, and H3's per-block AdaLN makes a re-run block at a new timestep a different function.
4. **Distillation is where loops actually come from.** Dooop distilled SD3-medium into a 0.756B looped
   student, 37% of teacher parameters, matching the teacher at 2-4 loops, 58% of the compute at 2 loops,
   trained on 2x H200. BK-SDM gives the cost anchor for a block-removed diffusion student: 0.22 M pairs and
   13 A100-days for FID 13.05 -> 15.76/16.98/17.12. No looped-student distillation for a VIDEO model was
   found (UNVERIFIED).
5. **No engine has a revisit primitive.** vLLM, SGLang and Transformers all UNROLL loop visits into unique
   cache-layer indices while keeping one copy of the weights; llama.cpp has no Huginn or Ouro architecture
   at all (verified negative by grep). KV semantics change on revisit: Huginn reserves 256 layer slots per
   token page and never writes 124 of them, 48.4% dead.

## What that is worth in this engine, computed

| lever | measured basis | value | share of 23.42 s |
|---|---|---|---|
| weight residency (looping until B<=8 fits) | 19.25 GB at 13.12 GB/s = 1.467 s, 94.7% of the 1.55 s measured | **1.51 s (1.07x)** | 6.4% |
| GEMM issue rate 4.06 -> 8.0 TFLOP/s | 8.63 s at 4.06; f16 cooperative matrix measured locally at 7.72 | **3.96 s** | 16.9% |
| the unattributed gap | 12.27 s of 23.42 s is neither kernel nor copy | **unknown, largest** | 52.4% |

The residency win is real but **bounded at 1.07x**, because 13.12 GB/s is already 83% of PCIe 3.0 x16's
15.75 GB/s and the stream is one full checkpoint pass. The GEMM lever is **2.6x more valuable than the
entire residency win**, and it needs no model change at all.

## The three negative results I now own, from my own runs

1. **Batching 31 dispatches into one submit: 0 gain, and the bytes changed.** Not submit granularity.
2. **Kernel setup/teardown: 0.4 ms in total across 352 dispatches.** Not kernel boundary overhead - so the
   Hazy megakernel result does not transfer here, and a fused kernel would have bought microseconds.
3. **Process timer raised from 15.6 ms to 1 ms: 23,254.9 ms vs 23,423.1 ms, 0.7%.** Not OS quantisation.
   (This run also exposed a bug I had introduced: with the top-of-buffer stamp gated off, the gap column
   subtracted a timestamp that was never written and reported 0.0. Fixed to subtract the dispatch-start
   stamp, which exists in both modes.)

Three cheap explanations for 52% of the step are now dead, which makes the gap the highest-value unknown
rather than a detail.

## What is left to test on the gap

The gap sits **before the command buffer starts executing** on the device clock, the host is busy 97.2% of
the host span, and the GPU work plus gap already accounts for 9.65 s of a 10 s window. So the remaining
candidates are: host-side recording and submission latency that the device clock cannot see; a driver-side
submission queue that batches at some coarser interval than the timer; and the desktop compositor or another
process holding the queue. The discriminating experiment is to submit BEFORE waiting on the previous fence
(two-deep submission), because that removes host submission latency from the critical path without changing
a single kernel.

## Verdict

- **Looping is not the speed-up in THIS engine.** Its measured ceiling is 1.07x, and the post-hoc quality
  evidence is weak to negative. The user's mechanism is right - distillation is how loops get made - but the
  price is a 13 A100-day class student pipeline with no video precedent, for a win smaller than fixing GEMM.
- **Rank order of work:** (1) identify the 52% gap, (2) raise the GEMM issue rate toward the 7.72 TFLOP/s
  already measured on the f16 path, (3) residency as a bonus once B<=8 exists, (4) distillation only if a
  looped student is wanted for its own sake.
