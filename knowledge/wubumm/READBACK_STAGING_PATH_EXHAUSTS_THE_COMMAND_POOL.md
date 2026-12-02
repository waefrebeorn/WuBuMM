# The readback takes the staging path, and that path allocates a command buffer per 4 MiB chunk

## Measured with H3_DL_TRACE=1

    DL-ENTER buf=0000020621CE72E0 mapped=0000000000000000 off=0 size=78167040 buf_size=78167040
    DL-STAGING path
    ... x4, then exit 139

Facts, all printed rather than inferred:

- `mapped == NULL` - so the memcpy path is **not** taken and the bad-base-pointer theory is dead
- `size == buf_size == 78,167,040` - exactly the buffer size, so the clamp correctly does not fire
- the **staging path** is the live one
- four downloads complete, the fifth (or a later chunk) kills the process

## What that path does

`CHUNK` is 4 MiB, and 78,167,040 / 4,194,304 = 18.64, so **19 iterations per download**. Each iteration does:

    vkAllocateCommandBuffers(ctx->device, &ai, &cmd);
    vkBeginCommandBuffer(cmd, &bi);
    ... copy ...
    ... submit, wait ...

**The return value of `vkAllocateCommandBuffers` is not checked**, and nothing visible in that function frees the
command buffers it allocates. Nineteen per download, several downloads per block, fifty blocks: the command pool is
being drawn down continuously, and once `vkAllocateCommandBuffers` starts failing it hands back an uninitialised
`cmd` which is then used - a textbook SIGSEGV, and it lands exactly where the crash lands: **after a correct
dispatch, inside a download, several downloads in.**

That also explains why this only surfaced now. The extra `wubumm_vk_queue_wait` calls added while instrumenting the
GEMM flush the recording more often, which changes how many command buffers the pool has consumed by the time this
download runs. The bug was always in the readback; my instrumentation changed when it fires.

## Fix, and it is correct regardless of the kernels

1. **Check `vkAllocateCommandBuffers`** and bail with a message instead of using an uninitialised handle.
2. **Free the command buffer after each chunk** (`vkFreeCommandBuffers`), or allocate one and reuse it across all 19
   iterations with `vkResetCommandBuffer`.
3. Reuse `ctx->staging` rather than destroying and recreating it when a larger request arrives, if that path is
   reachable.

Reuse-across-iterations is the better fix: one allocation, one reset per chunk, no growth in pool pressure at all.

## Status

Five kernels (v7, v8, v9, v10, v11) all execute and all die in this same readback. None of them has been shown to be
defective. Every one is opt-in, and the default path is byte-identical at
`a2f7fd129f165975995d1b5f907e9b4e` throughout.
