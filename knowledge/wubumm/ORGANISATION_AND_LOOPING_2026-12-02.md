# Organisation + looping = the speed: what the literature says, and how it maps onto our measurements

Two bodies of work answer "organisation and looping" directly, and the first one explains a negative
result we already measured.

## 1. Organisation: kernel boundaries are the bubble

"Look Ma, No Bubbles! Designing a Low-Latency Megakernel for Llama-1B" (Hazy Research, 27 May 2025,
hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles, code at github.com/HazyResearch/Megakernels):

- In a strongly memory-bound low-latency single-sequence workload, **vLLM and SGLang use at most 50% of
  H100 bandwidth**.
- Their diagnosis: a forward pass is split into roughly **a hundred separate kernels**. Each kernel has
  setup and teardown during which no useful work happens, and critically **the loading of model weights
  stalls** during those periods.
- Their fix: fuse the entire forward pass into a single megakernel that eliminates kernel boundaries.
  Result: **78% of memory bandwidth used, over 1.5x faster** than existing systems.
- FlashFormer (arXiv 2505.22758, submitted 28 May 2025, revised 3 Dec 2025) does the same for
  low-batch inference across model sizes and quantisation settings and reports non-trivial speedups.

### Why this matters: it predicts our own null result

We measured that recording a whole block into ONE command buffer (all 31 dispatches, one submit) gave
**no speedup and changed the output bytes** (23,883 ms vs 23,074 ms). That looked like a failed idea.
The megakernel result says it was the *wrong granularity*: batching removes SUBMITS, but the 31
dispatches inside that submit are still 31 separate kernels with 31 setup/teardown bubbles. Their
measurement is that the bubble lives at the **kernel boundary**, not at the submit boundary. So our
experiment tested the wrong thing and its null result is exactly what their thesis predicts.

Our ledger agrees on the size of the prize: 1,554 dispatches, and the inter-dispatch gap on the device
clock is **8,947.8 ms** of a 23,423 ms step. If a meaningful part of that is the same bubble Hazy
measured, then the fix is fewer kernels, not fewer submits.

## 2. Looping: recurrence is what makes weights resident

"Persistent RNNs: Stashing Recurrent Weights On-Chip" (Diamos et al., ICML 2016,
proceedings.mlr.press/v48/diamos16.pdf) is the canonical statement of the closed-form version of the
idea the user has been pushing: if a model is recurrent, its weights are reused every timestep, so the
weights can be **stashed on-chip and never re-read**. That is looping turned into a memory-organisation
property rather than a compute property.

For a transformer the same logic gives: the smaller the number of DISTINCT blocks, the more of the
weight set can live permanently on the device, and the less the kernel has to re-fetch. Combined with
the megakernel result, the two compose cleanly:

- **Looping** decides how many distinct weight sets exist (B unique blocks, looped 50/B times).
- **Organisation** decides how many kernels exist (one whole-block kernel, or one whole-model kernel).
- Weight residency is the intersection: with B <= 8 the f16 model is 3.0-6.0 GB and fits an 8 GB card,
  so a persistent kernel can hold the weights it needs instead of streaming them.

## 3. What this implies for WuBuMM, in order

1. **Measure the bubble properly.** We have 8,947.8 ms of inter-dispatch gap. Before rewriting anything,
   split it into (a) time waiting for a dependency, (b) time in kernel setup/teardown, (c) time genuinely
   idle. The megakernel claim says (b) is large; our numbers cannot yet separate (b) from (c).
2. **Fuse one block's 31 dispatches into one kernel** with a software barrier, and measure. That is the
   smallest experiment that tests the megakernel thesis on our engine, and it does not require looping,
   redistribution or a new model. Our existing per-block structure is already the natural unit.
3. **Then apply looping** so that the fused kernel can keep the block's weights resident across its
   loop iterations, which is the Persistent RNNs result applied to a transformer.
4. Only then reach for tensor cores, because the f16 path is much easier to justify once the kernels are
   fused and the weights are resident.

## 4. Vulkan-specific honesty

CUDA megakernels rely on a grid-wide barrier (cooperative launch). Vulkan has no cooperative-launch
equivalent; a persistent kernel has to get its global synchronisation from an atomic counter with a
spin, or from splitting into a small number of kernels at the points where a full barrier is needed.
That is a real constraint and it shapes step 2: a fused kernel can be built per STAGE BOUNDARY (for
example one kernel for the seven weight GEMMs, one for attention, one for the FFN) without any grid
sync at all, and each stage boundary removed is one bubble removed. That is strictly easier than a
whole-model megakernel and is the version I would build first.
