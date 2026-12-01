# Why residency saves nothing: the f16 materialisation is the cost (2026-12-01)

## The measurement that ended the residency hypothesis

`H3_RESIDENT=16` **works**. Instrumented output proves blocks pin and are reused:

```
RES bl=0 cached=0 r2x=0     <- step 1: uploads, pins
RES bl=1 cached=0 r2x=0
RES bl=0 cached=1 r2x=0     <- step 2: upload skipped
RES bl=1 cached=1 r2x=0
```

And it changes nothing:

```
cached blocks (step 2, bl 0-5):   5809  683  326  322  330  310 ms
non-cached  (same positions):     4130  553  305  304  303  301 ms
PHASE weights total: 40381.8 ms (resident=16)  vs  38777.7 ms (resident=0)
```

Skipping 385 MB of PCIe upload per pinned block made the block **no faster**. So `PHASE weights` is
not upload time.

## What it actually is: INT8 -> f16 materialisation in VRAM

`prepare_block_weights` runs five `wubumm_vk_convrot_i8_f16` dispatches per block (q, k, v, out,
fc1 split in two, fc2). Each reads INT8 and writes f16, with the ConvRot inverse fused in:

| tensor | INT8 read | f16 written |
|---|---|---|
| qkv (3 x IH x H) | 115.6 MB | 231.2 MB |
| out (IH x H) | 38.5 MB | 77.1 MB |
| fc1 (2 x FD x H) | 154.1 MB | 308.3 MB |
| fc2 (FD x H) | 77.1 MB | 154.1 MB |
| **per block** | **385 MB** | **770 MB** |

**1.155 GB of VRAM traffic per block**, x50 blocks = **57.8 GB per sampling step**. At the observed
~310 ms/block that is ~3.7 GB/s of effective VRAM traffic — consistent with the measurement, and
independent of PCIe entirely.

That is why residency cannot help: the weights are already in VRAM (pinned or not), and every step
pays to expand them into f16 again.

## The actual lever: do not materialise f16 at all

`SHADER_GEMM_I8` (id 27, `gemm_i8`, INT8 dequant fused into the GEMM) exists in the shader registry and
is used by `h3vk2_i8.c`. Switching the main path to it removes:

- the 770 MB f16 write per block, and
- the corresponding f16 read by the GEMM,

leaving only the 385 MB INT8 read. Per block that is 1.155 GB -> ~0.39 GB, and per step 57.8 GB -> ~19 GB.

This is the same conclusion the isolated benchmark reached from the other direction: shrinking bytes
(INT8 vs f16) buys 1.18x, but *not creating the f16 copy* is where the factor lives.

## What this retires

- **`H3_RESIDENT`**: correct, working, and worthless while f16 materialisation remains. Keep the code
  (it is properly gated at 0 by default and proven bit-identical) but stop expecting it to pay.
- **The residency curve in `C_SSD_STREAMING_PLAN.md`** (40.61 s -> 32.46 s) measured *weight movement in
  isolation*. Inside the engine, movement is not the bottleneck, so that number does not transfer. It
  remains a valid statement about PCIe, not about WuBuMM's runtime.

## Next step

Convert the block path to fused INT8 GEMM:
1. Confirm `SHADER_GEMM_I8`'s buffer contract and push constants against `h3vk2_safetensors_v2.c`'s
   existing GEMM call sites (the registry comment says 4 buffers `{A, B_packed, scale, C}` and `push{6}`).
2. Run one block both ways and compare the GEMM output bit-for-bit before touching the loop.
3. Only then switch, and gate the whole run on the unchanged latent md5
   (`bab1a2dc0f235c128f1fddfb573dd03f`).
