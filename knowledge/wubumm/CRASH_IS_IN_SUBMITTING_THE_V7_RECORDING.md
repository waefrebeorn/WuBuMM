# The readback memcpy is innocent; the crash is in submitting the recording that contains v7

## Run with the new bounds check

    GEMM16 T1 widen A elems=26055680 (reading CUDA-exported attn buf)
    GEMM16 T2 widen A RETIRED
    GEMM16 T3 widen W done, dispatching 42x29 | bytes A=52297728 W=77070336 C=78446592
    GEMM16 push M=3635 N=5376 K=7168 (IH=7168 tokens=3635 H=5376)
    GEMM16 T4b GEMM RETIRED
    GEMM16 T4 dispatch returned
    CLAMP: no line printed
    After out_proj: 0 lines
    exit 139

**`VK-DOWNLOAD-CLAMP` never printed**, so the `memcpy` received a `size` within `buf->size - buf->offset`. The
guarded memcpy is not the crash. The guard stays anyway - it is correct and it converts a future host crash into a
diagnostic.

## What the crash is now bracketed between

`GEMM16 T4 dispatch returned` prints, then the very next code path runs `vk_rec_flush_if_open(ctx)` inside
`wubumm_vk_buf_download` - that is, **it submits the recording that contains the v7 dispatch** - and the process dies
before `After out_proj` can print.

So the sequence is: record v7 dispatch (returns fine) -> submit the recording -> SIGSEGV in the driver.

## Why the bench does not crash

The bench submits v7 in a context with three freshly created buffers and no prior command history. The engine
submits it into a recording that already contains a CUDA-interop attention, two large widen dispatches and the
engine's own barrier bookkeeping. Something in that combination makes submission fatal rather than merely wrong.

That is a driver-level fault, and it is not diagnosable by further log instrumentation - every log line that could
be placed before it already prints.

## Next instrument, in order

1. **Bound the submit**: call `wubumm_vk_queue_wait` immediately *before* the download's flush, so the recording is
   submitted at a point already proven safe elsewhere in the block, and see whether the crash moves or disappears.
2. **Validation layers** on the v7 path only: a VUID naming a bad descriptor or a pipeline-layout mismatch is worth
   more than any further bisect.
3. **Disable the CUDA-interop attention for one run** (`H3_CUDA_ATTN=0`) with v7 on. If the crash vanishes, the
   combination of interop and v7 in one recording is the trigger, and that is a synchronisation bug to fix properly
   rather than a kernel defect.

## Status

v7: numerically exact standalone at 128x128x16, 3712x5376x7168 and 3635x5376x7168; retires in-engine with correct
push constants; crash occurs on submission after a correct dispatch. Default path byte-identical at
`a2f7fd129f165975995d1b5f907e9b4e` on every run, including all ten in this batch. v7 remains opt-in.
