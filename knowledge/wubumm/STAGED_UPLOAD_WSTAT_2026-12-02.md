# Staged upload IS 32 ms - the forecast was right, the subtraction was wrong

`H3_TIMING=1` prints the real per-block split, which retro-corrects the previous document:

    WSTAT bl=0 upload=94.6ms dequant=23.2ms      (cold block)
    WSTAT bl=1 upload=30.7ms dequant=18.5ms
    WSTAT bl=2 upload=31.0ms dequant=18.6ms
    n=50  upload mean 32.1 ms   dequant mean 18.9 ms      cum 26,386 ms

**Upload is 32.1 ms against the 35 ms forecast.** The staged branch did exactly what it was built to do: an 8x
win over the 170 ms BAR path. The previous document's "262 ms, 7x short of the forecast" was wrong because it
estimated upload as `weights_phase - WLOAD`, which is not a decomposition of that phase.

## The subtraction being invalid exposes the actual biggest term

    weights phase mean        347 ms
    load (WLOAD)               85 ms
    upload (WSTAT)             32 ms
    dequant (WSTAT)            19 ms
    --------------------------------
    accounted                 136 ms
    UNACCOUNTED               211 ms/block   = 10.5 s of the step

So 211 ms out of every 347 ms in the weights phase is not the read, not the upload, not the dequant. It sits
between `h3vk2_blockw_load` returning and `t_w0` being stamped, or after `t_wdeq`. That is now the single
largest unattributed cost in the engine and it is bigger than everything this session has fixed so far.

## Corrected ledger (steady state, excluding the 7.6 s one-time image read)

| version | cum | steady state |
|---|---|---|
| mapping, BAR uploads | 23,192 ms | 23,192 ms |
| + resident image | 29,531 ms | ~21,900 ms |
| + staged upload | 27,349 ms | ~19,750 ms |
| + staged upload, WSTAT run | 26,386 ms | **~18,790 ms** |

4.4 s/step faster than the start of the session, with the forecast mechanism confirmed. The next 10.5 s is the
unaccounted 211 ms, not any of the things already fixed.
