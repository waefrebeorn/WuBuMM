# The f16 GEMM looks ~40% faster and then hits the pre-existing readback SIGSEGV

## What was measured, and what was retracted

A first run of `H3_GEMM_F16=1` printed `cum 17966.2 ms` and I nearly reported 25.6% faster. That was wrong:
comparing phases showed it had died inside the weights phase, so the cumulative covered *less work*, not
faster work. **A partial run is not a measurement.** Retracted before it was quoted as a result.

The same mistake in the other direction: I then said "converting at load costs more than it saves" - also
an assumption, drawn from a run that never completed a single GEMM.

## The bad code that was found and fixed

The out_proj f16 path widened the weights and then issued an **unconditional full GPU drain on every
block**:

    wubumm_vk_widen_f16(vk, bo16, bo, H * IH, 0, 0);
    wubumm_vk_queue_wait(vk);          <-- 50 blocks x 1 drain

The weight buffer is written by Vulkan, and the widen and the GEMM that consumes it go to the **same
queue**, which executes in submission order - so the dependency was already guaranteed and the drain was
diagnostic scaffolding left in the hot path. It is now behind `H3_GEMM_TRACE`, default off.

The A-widen keeps its fence, because that source buffer really is written by the CUDA interop path.

**Default path unchanged: md5 `a2f7fd129f165975995d1b5f907e9b4e` at NBLOCKS=3, reproduced after the change.**

## What actually happens with the f16 GEMM

    H3_GEMM_F16=1 H3_NBLOCKS=1, timeout 150
    EXIT=139        <- SIGSEGV, reproducible

with the log ending at:

    GEMM16 T4b GEMM RETIRED
    GEMM16 T4 dispatch returned

So the GEMM itself retires and the crash is in what follows it - the out_proj readback/download, which is
the **same pre-existing SIGSEGV** that has been open all session with nondeterministic download counts and
every guard silent (`VK-DOWNLOAD-CLAMP`, `NOMAP`, `ALLOC-FAIL`, `DST-CLAMP`).

**Consequence: the f16 GEMM cannot be benchmarked end-to-end until that crash is fixed.** Any speed number
for it right now is fiction. This makes the readback SIGSEGV the single blocker on both correctness and
speed measurement, and it should be the next target rather than more kernel work.

## Rejected along the way

- The crash was *not* a NULL from `wubumm_vk_shader_name`: that function returns `"-"` for an invalid id
  (src/wubumm_vk2.c:477-480). Checked before patching; no change made.
- `head = tail = &v12` style pNext bugs are already fixed; 16-bit storage is live.
