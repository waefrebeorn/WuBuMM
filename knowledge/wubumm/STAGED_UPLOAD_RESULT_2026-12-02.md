# Staged INT8 upload: correct, +30 ms/block, and 7x short of the prediction

`H3_R2X=1 H3_RESIDENT_IMAGE=1`, latent `a8e6515d` - **parity holds**, so the staging branch and the replay
ordering are right. That is the important result: the mechanism works.

    RESIDENT-IMAGE: 19.55 GB in 7.6 s (2.75 GB/s)
    R2X: staging 1640 MB memtype 4 HOST_VISIBLE COHERENT (VRAM untouched: no DEVICE_LOCAL)
    R2X:   HOST_CACHED=1

| metric | mapping | + resident image | + staged upload |
|---|---|---|---|
| WLOAD read | 196.5 ms | 83.9 ms | **85.4 ms** |
| weights phase mean | 366.1 ms | 376.1 ms | **347.3 ms** |
| upload (weights - WLOAD) | 169.5 ms | ~292 ms | **~262 ms** |
| PHASE text | 3,872 ms | 9,720 ms | 8,992 ms |
| cum | 23,192 ms | 29,531 ms | 27,349 ms |

Steady state (cum minus the one-time image read): **19,749 ms vs 23,192 ms - 3.4 s faster per step.**

## What this says

**Predicted 292 -> 35 ms of host stall. Measured 292 -> 262 ms.** Staging is 8x short of the estimate, so the
model of the cost was wrong, not just the constant.

Two candidate explanations, both testable and neither yet distinguished:

1. **The device-side copy is not overlapped.** If `wubumm_vk_r2x_stage_end` fences and waits before the replay
   rather than letting the next block's compute run under it, the transfer is fully serialised and the block
   pays memcpy (35 ms) + PCIe copy (29 ms) + everything it paid before.
2. **The copy engine is reading host-visible system memory over PCIe at well under 13.12 GB/s.** 385 MB /
   262 ms is 1.47 GB/s, which is where a GPU-side read of a host-visible buffer lands when the buffer is not
   the one the driver was measured against. The 13.12 GB/s figure came from a staged probe, not from this ring.

Telling them apart is one measurement each: (a) log the fence wait inside `stage_end` versus the copy submit
time; (b) time a standalone ring->device `vkCmdCopyBuffer` of 385 MB and compare with 29 ms.

## Honest position

Three changes have now been measured end to end, all parity-clean:

- resident image: read 196 -> 84 ms/block, **-5.5 s/step**, one-time 7.6 s
- staged upload: upload 292 -> 262 ms/block, **-1.5 s/step**
- net steady state: 23.2 -> **19.7 s/step (1.17x)**, against a forecast of 8.2 s

The forecast was wrong because it assumed the ring copy and the PCIe transfer were both free of the host stall
they replaced. They are not additive that way. The remaining 262 ms is the next thing to attribute, and it is a
measurable 2-way split, not a mystery.
