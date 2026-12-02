# VKPROF ledger: shader 33 is the tiled GEMM and owns 88.3% of GPU time

3-block run at T=82 (M=9,309), device-side timestamps:

    id  count  gpu_ms    avg_ms    %gpu          (names added this run)
    33    23  41019.1   1783.44   88.3%   <- tiled GEMM ("Patch proj GEMM dispatch (shader 33)")
    82    21   5259.5    250.45   11.3%   <- attention
    8     12     48.3      4.02    0.1%
    59    18     38.1      2.12    0.1%

    copies: 8 x vkCmdBuffer, 4.4 ms total = 0.0% of wall

23 GEMM dispatches over 3 blocks is 7.7/block, i.e. the qkv / out / fc1 / fc2 GEMMs plus the patch projection.
So the engine's compute is **the tiled GEMM, at 1.78 s per call**, and everything else - attention, norms, copies -
is rounding error.

## The number that condemns it

qkv GEMM at M=9,309, N=5,376, K=5,376:

    FLOPs = 2 * 9309 * 5376 * 5376 = 0.538 TFLOP
    time  = 1.78 s
    rate  = **0.30 TFLOP/s**

Same shader at M=909 (T=7): **3.23 TFLOP/s** overall compute. A **10x collapse in efficiency for a 10.2x larger
M**, on a kernel whose work grows linearly in M.

## Why: the VRAM-spill hypothesis, and how it is consistent with everything measured

At T=82 the run peaks at **7,580 of 8,192 MiB, 408 MiB free** (nvidia-smi, measured during the run). At M=9,309
the transients are:

    qkv output   9309 * 5376 * 4  = 200 MB
    fc1 output   9309 * 14336 * 4 = 534 MB
    x / res / rms_out / temp      = 200 MB each

A single 534 MB buffer does not fit in 408 MB of free VRAM. When allocation fails or the allocator is forced to
WDDM-managed memory, the buffer lives in host RAM and every GEMM read/write crosses PCIe. **0.30 TFLOP/s is
exactly the signature of a GEMM that has become memory-bound over the bus**, and it explains why the collapse is
in the GEMM and not in attention (attention's per-head working set is far smaller).

This is testable in one run: measure VRAM headroom and TFLOP/s at two M values with everything else fixed. If
free VRAM is the discriminator, the fix is the transient footprint - f16 activations (halves every buffer),
and/or spatial tiling - not the kernel.

## What this changes

- Not attention. Not the loader (0.13 s of an 18.5 s block, solved).
- **The tiled GEMM at large M, most likely because the transient buffers no longer fit in VRAM.**
- Windowing plus spatial tiling keeps M in the 3-4k range, where this same shader already delivers 3.23 TFLOP/s -
  a 10x step in effective speed without touching the kernel at all.
