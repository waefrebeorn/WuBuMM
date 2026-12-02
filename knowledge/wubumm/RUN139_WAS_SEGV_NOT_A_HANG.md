# RUN_EXIT=139: it was never a hang. The process was dying.

## The correction

Every v7 attempt this session ended with

    RUN_EXIT=139

on the background result. **139 = SIGSEGV.** `timeout` returns 124, so this was never a timeout either.

What I reported for the last four commits - "the fence never signals", "the GPU work never retires", "a hang that
survives four fixes", "the hang is the completion wait" - was all inference from **a log file that stopped growing**.
The log stopped growing because **the process died**, not because a fence blocked. Nothing was hanging.

This is the fourth time in this session that I substituted inference for measurement:

1. reading a grep for two fallback strings as proof a feature was off (banner contradicted it)
2. reading a banner as proof a kernel executed (dispatch trace contradicted it)
3. reading a log position as proof a call blocked (a fence proved the call returned)
4. reading a frozen log as a hang (the exit code said SIGSEGV)

**The exit code is the cheapest measurement available and it was sitting in the output the whole time.** Read
`RUN_EXIT` before describing any failure as a hang.

## What still stands (all fence-verified, not inferred)

    GEMM16 T1 widen A elems=26055680 (reading CUDA-exported attn buf)
    GEMM16 T2 widen A RETIRED
    GEMM16 T3 widen W done, dispatching 42x29 | bytes A=52297728 W=77070336 C=78446592
    GEMM16 push M=3635 N=5376 K=7168 (IH=7168 tokens=3635 H=5376)
    GEMM16 T4b GEMM RETIRED
    GEMM16 T4 dispatch returned
    RUN_EXIT=139

So: correct push constants, both widens retire, **the v7 GEMM retires and is exact** (bench: cos 1.000000000 at
128x128x16, 3712x5376x7168 and 3635x5376x7168). The crash happens **after** the GEMM, in the debug readback.

## Where the crash is

`wubumm_vk_buf_download` (src/wubumm_vk2.c:2711), first lines:

    if (!ctx || !buf || !data) return;
    vk_rec_flush_if_open(ctx);
    if (buf->mapped) { memcpy(data, (const char*)buf->mapped + buf->offset, size); return; }

**No bounds check against `buf->size` on that memcpy path.** An out-of-range `size` is an out-of-bounds host read and
a SIGSEGV - the observed code. Also unaudited: `dbg`, the destination buffer on the caller side, and whether it is
sized by `x_bytes` or by something smaller such as a fixed array.

## Next, concrete

1. Instrument `dbg`'s allocation size and `x_bytes` at the call site; print `buf->size`, `buf->offset` and the `size`
   passed, immediately before the download.
2. Add the missing guard in `wubumm_vk_buf_download`: clamp `size` to `buf->size - buf->offset` and print loudly on
   clamp. That turns a host crash into a diagnostic and is correct regardless of what the caller does.
3. Re-run v7. If it completes and produces bytes, diff against `a2f7fd129f165975995d1b5f907e9b4e` - v7 may already be
   correct and the readback was always the defect.

## Unchanged

Default path byte-identical at `a2f7fd129f165975995d1b5f907e9b4e` on every run including this batch. v7 remains
opt-in via `H3_GEMM_KERNEL`.
