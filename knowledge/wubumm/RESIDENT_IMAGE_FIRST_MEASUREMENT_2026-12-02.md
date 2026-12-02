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

## Why staging has never been exercised: it is disabled exactly on our path

`h3vk2_safetensors_v2.c:1693-1703`:

    const char *r2 = getenv("H3_R2X");
    if (r2 && atoi(r2) != 0) {
        if (gpu_dequant) fprintf(stderr, "R2X: disabled (INT8 dequant path needs its own dispatches)\n");
        else if (wubumm_vk_r2x_reserve(vk, (size_t)820 * 2 << 20) == 0) r2x_on = 1;
        ...

Our checkpoint runs with `gpu_dequant` on (the engine prints `WEIGHT_DEQUANT: GPU`), so **`H3_R2X=1` is a
no-op for every weight upload in this run**. The staged-copy path - the one that measured 13.12 GB/s - has
never been applied to the weights we actually load. That is why the upload sits at 2.27 GB/s through the BAR
aperture: not because staging is missing, but because staging is explicitly excluded from the INT8 path.

`wubumm_vk_r2x_reserve(vk, 820 * 2 MB)` is host-visible/coherent/cached host memory with no DEVICE_LOCAL, so
adding the INT8 buffers to the staging plan costs no VRAM - the reservation already exists and is sized for two
whole blocks.

### The change, precisely

The staging plan (`r2x_plan[2][R2X_MAX_ITEMS]`, `wubumm_vk_r2x_stage_begin/end`) already records
`{dst, dst_off, size, src_off}` items per block parity and issues `vkCmdCopyBuffer` from the staging ring at
fence time. What it needs for the INT8 path is for the four weight buffers (`qkv_i8`, `out_i8`, `fc1_i8`,
`fc2_i8`) plus their scale buffers to be registered as staging items instead of being written through the
mapped BAR pointer - and for the dequant dispatch to consume the staged copy exactly as it consumes the BAR
write today, which it does, because by dispatch time both are just device-local buffers with identical
contents.

That is the whole fix: **remove the `if (gpu_dequant) disabled` branch** and register the INT8 buffers in the
plan. Expected upload 292 -> ~30 ms/block at the measured 13.12 GB/s, weights phase 376 -> ~114 ms/block,
step ~21.1 -> **~9.2 s** steady state.

## Correction to the previous section: it is not a guard to delete, it is a branch to add

`src/h3vk2_ubatch.c` contains **no r2x references at all**. `h3vk2_ub_add(ub, vk, buf, host_ptr, bytes)`
always writes through the mapped BAR pointer, in every mode. The r2x staging machinery exists only on the F16
path, which uploads through `h3vk2_ub_add_off` into `scratch_f16` under a different code path.

So the INT8 upload is not excluded by one `if` in `h3vk2_safetensors_v2.c:1693`; that `if` merely refuses to
turn r2x on, and turning it on would change nothing, because `h3vk2_ub_add` would keep writing BAR regardless.
The real work is **a staging branch inside the upload batcher**.

### Why the number is worth the work

The staging ring is `HOST_VISIBLE|HOST_COHERENT|HOST_CACHED` host memory (no DEVICE_LOCAL, VRAM unaffected).
A memcpy from a resident image into that ring runs at the measured **10.86 GB/s**, and `vkCmdCopyBuffer` then
moves it device-side at the measured **13.12 GB/s**, asynchronously, on the copy engine.

So the host-side cost of an upload stops being "stream 385 MB through a BAR aperture at 2.27 GB/s (292 ms)" and
becomes "memcpy 385 MB into a hot ring at 10.86 GB/s (~35 ms)", with the device transfer overlapped under the
previous block's compute. **That is an 8x reduction in the host stall**, and it is the same idea as the
resident image one layer down: give each copy a fast source and a fast destination instead of a big cold buffer
and a narrow window.

### The exact work

1. `h3vk2_ub_add`: if `wubumm_vk_r2x_mode == 1`, memcpy the payload into the staging ring at the running cursor
   and record `{dst, dst_off, size, src_off}` in `r2x_plan[parity]` instead of writing the BAR pointer.
2. `h3vk2_ub_end`: end the batch exactly as today, so `R2X_MAX_ITEMS` overflow still forces a wait and a fresh
   batch rather than dropping an upload (the bug already documented at lines 640-650).
3. `wubumm_vk_r2x_stage_end(parity)`: issue the recorded `vkCmdCopyBuffer`s and let the existing fence for that
   parity order them before the dequant dispatches.
4. Remove the `if (gpu_dequant) disabled` branch at 1693 so `H3_R2X=1` can turn staging on, and keep the
   `wubumm_vk_r2x_mode == 1` early return at the dequant site only for the pass that has not been copied yet.
5. Gate: latent must stay `a8e6515d`. If it does not, the ordering in step 3 is wrong, not the idea.

Expected: upload 292 -> ~35 ms/block, weights phase 376 -> ~119 ms/block, step 21.1 -> **~9.4 s** steady state.
