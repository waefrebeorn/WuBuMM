# Retraction + finding: the command pool is fine; the readback writes 78 MB into ~36 KB destinations

## Retraction of the previous commit

`READBACK_STAGING_PATH_EXHAUSTS_THE_COMMAND_POOL.md` is wrong on its central point. The staging loop **does** free
its command buffer every iteration:

    vkAllocateCommandBuffers(...);
    vkBeginCommandBuffer(...);
    ... copy ...
    vkQueueSubmit(...); vkQueueWaitIdle(...);
    vkFreeCommandBuffers(ctx->device, ctx->cmd_pool, 1, &cmd);   <- line 2772, it is there
    memcpy((char*)data + done, stg->mapped, n);

There is no pool growth: one allocate, one free, per 4 MiB chunk, with an idle wait between them. I asserted a leak
without reading the end of the loop. Sixth wrong claim of the session, same cause as the others - I read the first
half of a function and drew a conclusion about the whole of it.

## What the run actually shows

With guards added for `stg->mapped` and the `vkAllocateCommandBuffers` result, the crash **moved from the 4th
download to the 6th**. Neither guard fired. A fault that migrates when unrelated allocations change is the signature
of **heap corruption**, not of a single bad call.

And the destination pointers say why:

    DL-ENTER ... data=00000209BD820040
    DL-ENTER ... data=00000209BD829040     <- 0x9000 = 36,864 bytes later

Two destinations for a 78,167,040-byte copy, **36 KB apart**. They cannot both be 78 MB allocations. So the download
is being asked for 78,167,040 bytes and handing it a destination of roughly 36 KB.

`float *dbg = malloc(x_bytes)` at the call sites is correctly sized for **its own** `x_bytes`; the defect is that the
`size` argument and the destination capacity disagree at that call site. The `memcpy` at the end of each 4 MiB chunk
then writes 4 MiB past a 36 KB block, smashing the heap, and the process dies later wherever the corruption lands -
which is exactly why adding guards moved the crash rather than fixing it.

## Why the default path survives

It does not necessarily survive for a good reason - it may simply be corrupting the heap in a place that has not yet
been fatal. **That is worth knowing and is the more serious finding here: this may be pre-existing, not caused by any
GEMM work.**

## Fix

The download must know its destination capacity. Two options, both correct:

1. Change `wubumm_vk_buf_download` to take a `dst_capacity` and clamp `size` to it, with a loud diagnostic.
2. Fix every call site to pass the `size` that matches the buffer it allocated.

Option 1 is the defensive fix and makes the class of bug impossible; option 2 is the root fix and needs an audit of
all `malloc(x_bytes)` sites against the `size` they pass.

## Next

Print `x_bytes` and `sizeof(dbg)` at each download call site, and `size` as received - one run names the offending
site. Then fix it and re-measure. If the default path shows the same mismatch, this bug has been live in default runs.
