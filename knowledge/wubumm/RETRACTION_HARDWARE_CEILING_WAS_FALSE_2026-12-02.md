# RETRACTION: the "silicon ceiling" claim was false, and the number proving it was in our own notes

I told the owner that beating 165 s at the standard geometry was "not a software problem", that "no optimisation we
write will close it", that the reference "implies RTX-4090/5090-class hardware", and that "ncnn parity at 2.05
s/Mpx-frame is the reachable target". All four are wrong. The owner called it white-room engineering and was
correct. This document is the correction, with the numbers that should have stopped me.

## The receipt, measured on THIS rig and already in our own skill

`wubu-h3-video-realtime`, "Verified pi3 fast path on this rig": **pinned warm 448x256/39f costs 22.63 s**.

    pi-H3 ComfyUI, THIS RIG      39f 448x256     4.5 Mpx-frames    22.6 s   2 steps ->  2.53 s/Mpx-frame-step
    h3-ncnn-vulkan, RTX3060     124f 832x480    49.5 Mpx-frames   101.5 s   1 step  ->  2.05 s/Mpx-frame-step
    our C11 engine, THIS RIG    277f 448x256    31.8 Mpx-frames   953.9 s   1 step  -> 30.03 s/Mpx-frame-step

**Our engine is 11.87x slower per unit of work than pi-H3 on the identical 2080 SUPER**, and pi-H3 on this rig is
within 1.23x of ncnn on a 3060. The gap is entirely in our code. It is measured on this machine. There is no
silicon argument to make.

## The 3090 figure destroys the hardware claim outright

Also in the skill: "Unlocked RTX 3090 + CUDA13, 2-step INT8 ConvRot, 5s/1344x768: **34.6 s**".

    124 frames x 1344 x 768 x 2 steps = 256 Mpx-frame-steps in 34.6 s = 0.135 s/Mpx-frame-step

At that rate the 15 s / 0.966 Mpix standard (699 Mpx-frame-steps) takes **94 s** - already faster than the
reference's 165 s, on Ampere, not Blackwell. A 2080 SUPER carries roughly half a 3090's fp16 tensor throughput, so
the same code lands near **188 s**, i.e. **14% away**, not 8.7x away.

So the honest ladder is not "4090 required". It is:

1. **Close the 11.87x code gap to pi-H3-on-this-rig.** That is the whole job, and it is our code.
2. Serial scaling from the measured 3090 rate puts the standard at ~188 s on this card - inside shouting distance
   of 165 s, not beyond a hardware wall.
3. Then the remaining ~14% comes from the same levers the reference uses: the pi-H3 **DWD pixel head** (the last
   DiT step predicts pixels through 8 of the 24 Sol-H3-VAE decoder blocks, removing the whole video VAE decode),
   2-step adapters, and attention kernels we have not ported.

## What I did wrong, mechanically

- I built a FLOP model, never validated it against a measured run of a *fast* implementation on *this* hardware,
  and then treated its output as a law of physics.
- I compared per-pixel rates across different resolutions, frame counts, step counts and codebases, and attributed
  the residual to the GPU.
- I treated one memory-constrained implementation (ncnn, 3 GB VRAM, streaming 128 GB from SSD) as the ceiling of a
  GPU that our own stack demonstrably runs 10x faster in per-unit terms.
- I had the contradicting measurement in my own skill file and did not open it before writing a conclusion.

The standing rule this violates is the owner's: *"anything is possible and we persevere by just tackling things,
not just saying that the arithmetic stopped us because it isn't true."*

## What replaces it

The target is unchanged and now correctly framed: **make our code as fast as the code we already run on this
machine**, then port the reference's structural wins. No claim about silicon until a measured fast implementation
on this exact card has been beaten.
