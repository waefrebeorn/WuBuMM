# Correcting the correction: the kernel really does execute. The crash is in the readback, after a completed GEMM.

## What `wubumm_vk_queue_wait` actually does

    void wubumm_vk_queue_wait(wubumm_vk_ctx_t *ctx) {
        if (g_rec) wubumm_vk_record_flush(ctx);      // submits the open recording
        if (ctx && ctx->queue) vkQueueWaitIdle(ctx->queue);   // and waits for the GPU
    }

So the `T4b GEMM RETIRED` marker printed **after a real submit and a real `vkQueueWaitIdle`**. The v7/v8/v9/v10/v11
kernel was submitted to the device and the queue went idle without error. **It executes.** My earlier claim that
"dispatch returned only proves submission" was right in general but wrong here: the fence I added after it does submit
and does wait.

## The sequence, now unambiguous

    T1 f32in=1 / widen A            ok
    T2 widen A RETIRED              submit + waitIdle ok
    T3 widen W done                 ok
    push M=3635 N=5376 K=7168       correct
    T4b GEMM RETIRED                submit + waitIdle ok  <- the GEMM ran and completed
    T4 dispatch returned
    <exit 139>                      <- dies in the readback that follows

The kernel is not crashing the device. The process segfaults in the debug readback, and the `VK-DOWNLOAD-CLAMP`
diagnostic did not fire, so the guarded `memcpy` received an in-range size.

## What that leaves in the readback

`wubumm_vk_buf_download` has three paths and only one has been instrumented:

1. `if (buf->mapped) memcpy(data, buf->mapped + buf->offset, size)` - **size now clamped, clamp did not fire, so
   `size` is in range; but `buf->mapped + buf->offset` is still an unchecked pointer arithmetic on a pointer of
   unproven provenance**
2. the staging path with a 4 MiB chunk buffer - `ctx->staging` may be destroyed and recreated mid-call
3. `vk_rec_flush_if_open` at entry - the recording is already closed by `T4b`, so this should be a no-op

Path 1's pointer is the untested one: the clamp validates the **length** and says nothing about the **base**. If
`gpu_o->mapped` is not a host pointer for that buffer, `mapped + offset` is garbage and the `memcpy` dies - and it
dies *after* a perfectly good dispatch, which is exactly the shape of this failure.

## Next, one run

Print in `wubumm_vk_buf_download` before the memcpy:

    fprintf(stderr, "DL buf=%p mapped=%p off=%zu size=%zu\n", (void*)buf, (void*)buf->mapped,
            (size_t)buf->offset, size);

If `mapped` is non-NULL for a device-local buffer, that is the bug and it is a one-line fix: only take the memcpy path
when the buffer was created host-visible, otherwise use the staging path.

## Status

Five kernels (v7, v8, v9, v10, v11) all execute and all die in the same readback. Every one is opt-in; the default
path remains byte-identical at `a2f7fd129f165975995d1b5f907e9b4e`.
