# The hang is the completion wait after v7, not the call itself

The block tail immediately after the out_proj dispatch:

    if (do_debug) {
        wubumm_vk_buf_download(vk, gpu_o, dbg, x_bytes);     /* waits on the queue */
        ...
        fprintf(stderr, "    After out_proj: first 100 vals range=[%.4f, %.4f]\n", ...);
    }

Observed: `After attention` prints, `After out_proj` never does, and the markers prove the dispatch returned:

    GEMM16 T3 widen W done, dispatching 42x29
    GEMM16 T4 dispatch returned
    <nothing>

`wubumm_vk_dispatch` returns after **submitting**. The fence wait lives in the download. So the correct statement is:
**the v7 work is submitted and never completes** - the GPU either faults on it or never retires it.

## Why this is not the same as "the kernel is broken"

Standalone, the identical shape completes and is exact:

    3712 x 5376 x 7168 -> cos 1.000000000, worst rel 5.815e-05, GATE PASS

So the kernel terminates when its inputs are the bench's. In the engine the inputs are the widened attention output
and the widened out_proj weights. The remaining differences that can make a kernel fault only at run time:

1. **`gpu_o` capacity.** v7 writes `C[grow*N + gcol]` with N=H and grow < total_tokens. If `gpu_o` is smaller than
   `total_tokens * H` floats, that is an out-of-bounds *write* - which faults asynchronously and presents exactly as
   a fence wait that never returns.
2. **Descriptor range on `x16`/`bo16`** differing from the buffer size, so the shader's tail reads fall outside the
   bound descriptor.
3. A missing barrier between the widen and the GEMM leaving the read unordered - less likely to hang, more likely to
   give wrong numbers, so lower priority than 1.

**Item 1 is checkable in one line** and should be checked before anything else: assert `gpu_o->size >=
total_tokens*H*sizeof(float)` at the call site and print the three buffer sizes.

## Lesson

"Dispatch returned" is not "work completed". Two of my recent wrong turns came from treating a return value or a
banner as evidence of execution; the completion point is the only evidence, and here it is a fence that never
signals.
