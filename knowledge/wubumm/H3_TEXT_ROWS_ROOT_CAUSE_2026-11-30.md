# H3 ROOT CAUSE FOUND — text rows not re-injected between sampling steps

**Date:** 2026-11-30 (late session)
**Engine:** `h3vk2_safetensors_v2.c`, 448 geometry (`build/h3vk2_pi_tiled_448.exe`)
**Status:** root cause identified by measurement; FIX NOT YET APPLIED

## The defect

At every sampling step after the first, the **17 text-conditioning rows in `gpu_x` are never
rewritten**. They still hold the previous step's residual stream, which by the end of 50 blocks is
enormous. The video rows are correctly re-projected from the fresh latent and the audio rows are
correctly re-packed — only the text rows are stale.

Measured from provenance-stamped dumps (`build/dump_manifest.jsonl`):

```
step 0:  block_input  rms   2.09   text 2.23      audio 1.14   video 2.16
step 1:  block_input  rms 966.05   text 6930.69   audio 0.76   video 2.25
                                   text absmax 107,172.52
```

The latent entering step 1 is healthy: `latent_up` rms 1.0216, Euler `max_abs 4.64`,
`step_size 0.9965 -> 0.1284`. So the sampler and the latent are not at fault; the token assembly is.

## Why this produces the confetti

Block 0's attention sees 17 "text" keys with values ~100,000× larger than real embeddings
(absmax 107,172 vs ~35 for video rows). Softmax over keys three orders of magnitude out of scale
saturates every attention weight onto those garbage rows, so the output decorrelates from the model.
This is resolution-independent (448 and 768 both), survives every decode-path check, and leaves
every individual component looking correct in isolation.

## Where to fix

`gpu_x` text rows are written once, before the step loop (`h3vk2_safetensors_v2.c:~1683`:
`cpu_x[i] = text_emb[i] * text_scale`), and never again. The per-step refresh must also re-upload
the text rows from `text_emb` (or `text_emb_backup`, kept at `:1300-1303` for exactly this purpose)
next to the patch re-upload at `:2337` and the audio repack at `:2293`.

`text_emb_backup` exists and is already populated — it was created to preserve the pre-refinement
embedding, and it is the natural source for a per-step re-injection.

## Verification plan

1. Add the per-step text-row re-upload.
2. Re-run 448 with `H3_DUMP_STAGE=1 H3_FORCE_DEBUG=1`.
3. Assert `block_input` rms at step 1 == step 0 (2.0921) and text-region rms == 2.23.
4. Then re-run the stage oracle: `x1_attn` cos vs reference must rise from 0.947 toward >0.999.
5. Only then spend a 768p take.

## Provenance note

Every dump is now named `build/<tag>.t<time>.s<step>.b<block>.n<seq>.bin` with a matching line in
`build/dump_manifest.jsonl` (tag, bytes, step, block, rms, t). Before this existed, three different
"localisations" of this same defect were reported and retracted in one night because fixed dump
filenames were silently overwritten by successive engine invocations. Any comparison must take both
tensors from the same run.
