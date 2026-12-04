# Kernel coverage — corrected

**Retraction:** the first version of this file claimed `convrot_i8_f16`, `elementwise_mul_rows` and
`swiglu` had "no shader at all" and totalled 9.81 s of unkerneled host time. **That was wrong.**
It was produced by listing `shaders/*.comp`, which is not the source of truth in this tree.

The truth:

- **113 embedded shader headers** live in `src/vulkan/*_shader.h`; `src/wubumm_vk2.c` makes
  **90 `register_shader` calls**. Only 33 `.comp` sources exist, so most kernels have no `.comp`
  in the tree at all.
- `convrot_i8_f16` -> `wubumm_vk_convrot_i8_f16` (`src/wubumm_vk2.c:3187`), header
  `convrot_i8_f16_shader.h`. **Already on the GPU.**
- `swiglu` -> `swiglu_shader`, registered `:3796`.
- `elementwise_mul_rows` -> `elementwise_mul_rows_shader`, registered `:4041` as
  `wubumm_vk_mul_rows_id`.

## What this means for "everything gets GPU"

Every op named in the `H3_HOSTGAP` ledger already has a kernel. So the ~19 s host gap is **not
missing kernels** — a "write three more .comp files" plan would have been three wasted kernels.

The gap has to be re-explained. Candidates, each needing measurement rather than a guess:

1. Host-side staging: packing i8/f16 into a staging buffer and `vkCmdUpdateBuffer`/map+copy before
   the dispatch — the dispatch is cheap, the upload is not.
2. Waiting: `vkQueueWaitIdle` / fence waits inside the block loop, so GPU time is billed to the host
   ledger by construction.
3. An op that genuinely runs on the CPU under a *different* name than the ledger label — the label is
   an attribution string, not a symbol.

## Rules this leaves behind

- **Shader inventory = `src/vulkan/*_shader.h` + `register_shader` calls.** Never `shaders/*.comp`.
- **A ledger label is not a symbol.** `convrot_i8_f16` in the timing output had to be traced to
  `wubumm_vk_convrot_i8_f16` before any claim about it was admissible.
- The gate is unchanged and still right: `H3_HOSTGAP=1` with no rows left. The next move is to
  instrument *inside* one of those rows to find upload vs wait vs compute.
