# First 10.29-second generation completed - and it overturns the "compute-bound" call

`build_tiled.bat 82 16 28 _t82`, 247 frames, LATENT_T=82. Exit 0, no errors, 50 of 50 blocks.

    output : build/_q_t82.bin  3,526,664 bytes  md5 e9b53585c550c063e0cc8678d534065f
    total  : 953,936.2 ms = 15.9 minutes for one denoise step

## The phase table, which is the important part

| phase | n | sum | per block |
|---|---|---|---|
| weights | 50 | **924.0 s** | **18.48 s** |
| blocks (compute) | 1 | **21.3 s** | 0.43 s |
| text | 1 | 8.7 s | - |
| vae+save | 1 | ~0.0 s | - |

**The compute phase is 21.3 seconds total across all 50 blocks. The weights phase is 924 seconds.** The step is
97% "weights" and 2% compute.

## This corrects the previous document's conclusion

The previous document said the T=82 block was "compute-bound, exactly as the token scaling predicted". That was
wrong, and the phase table is what proves it: compute is 21 s of a 954 s step.

What is actually true is worse and more interesting: the weights phase is 18.48 s/block at T=82 versus 347 ms at
T=7 - a 53x growth for a duration change - while the three things that phase is *supposed* to contain are all
T-independent:

    load     ~0.085 s   (resident image, measured)
    upload   ~0.042 s   (staged, WSTAT mean 41.7 ms for this run)
    dequant  ~0.019 s   (measured at T=7)
    --------------------------------
    accounted ~0.15 s
    UNACCOUNTED ~18.3 s per block  = 915 s of the 954 s step

So 96% of a 10-second step is **M-dependent work that is being attributed to the weights phase**. It scales with
the token count (909 -> 9,309) rather than with the 385 MB of weights per block.

The candidates, none yet confirmed: CUDA interop attention preparation (measured at 1.29 s/block, so at most 65 s
of the 915), per-block M-sized buffer clearing or re-binding, or an M-sized readback/sync sitting inside the
weight path. It is now the only thing worth chasing: the entire session's loader work touched ~0.13 s/block of a
18.48 s block.

## What the 10-second milestone does establish

- The engine produces a valid 247-frame latent on an 8 GB card, VRAM peak 7.58/8.19 GB, no OOM.
- Weight streaming is a solved, small term at this duration (0.13 s of 18.5 s per block).
- Compute is not the problem (0.43 s/block).
- The single dominant term is an M-scaling cost miscounted into the weights phase, and it is the next thing to
  instrument - not the GEMM, which I was about to spend the session on.
