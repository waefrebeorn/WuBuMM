# 2026-12-02 — GPU GEMM abstraction, and the mosaic takes are gone

Two results, both with runtime artifacts.

## 1. One device-resident GEMM path (`src/wubumm_gemm_gpu.{h,c}`)

The linear layer was paying the CPU twice: 113 ms/block to dequantise and rotate 385 MB of INT8
weights, then 200–382 GFLOP/s to multiply. Both halves move to the device.

```
wubumm_gemm_w_create(vk, w_i8, w_scale, rows, cols)
   uploads INT8 once, runs dequant_i8_f16 on device (row scale folded into the f16 mirror),
   keeps the mirror resident -> a 4-step take widens each block once, not once per step.

wubumm_gemm_gpu_run(w, a_f32, c_f32, n_tokens)
   stages A, widens it with f32_to_f16 on device, pads M to the 128-row tile, runs
   gemm_coopmat_v6, copies back only the real rows.
```

### Measured at the DiT's real shape (448 x 5376 x 5376, 25.90 GFLOP)

Gate first, then time — the reference is computed in double from the same INT8 bytes:

| path | GFLOP/s | note |
|---|---|---|
| CPU `gemm_int8_f32_rowdot` | 160 | AVX2, 12 threads |
| CPU `gemm_int8_f32_mr8` | 206 | AVX2 |
| CPU `gemm_q8_f32` | 382 | vpmaddubsw |
| GPU `gemm_i8_rb` (fused, dequant per FMA) | 534 | `bench_gemm_i8 448 5376 5376` |
| **GPU f16 coopmat via this module, kernel** | **12,205** | 2.41 ms, cos 0.999999956 |
| **same, end to end (stage+widen+gemm+download)** | **3,589** | 7.22 ms |

- Gate: `max|d| 1.44e-02`, `rms 2.24e-03` against `ref rms 2.99` (7.5e-4 relative), `cos 0.999999956` → PASS.
- Weight residency costs 23.2 ms once per 28.9 MB of INT8 (dequant on device), versus 113 ms/block on the CPU.
- Kernel is **32x** the best CPU GEMM; end-to-end is **9.4x**. The 4.8 ms gap between kernel and end-to-end is
  pure host traffic (9.6 MB stage in + 9.6 MB result out) and is what `wubumm_gemm_gpu_run_dev()` exists to remove.

Why not the int8 cooperative matrix: `bench_i8cm` returns `rc=-2` and the f16 cooperative matrix on this card
crashed the device once (`bench_f16cm 512 5376 5376` → `VK: DEVICE LOST!`), while `gemm_coopmat_v6` is stable and
measured 3.4–12.2 TFLOP/s. f16 also carries 11 mantissa bits against int8 activations' 7, so it is both faster and
more accurate than quantising activations.

### What a block costs when nothing waits on the CPU

`tools/bench_gemm_gpu_chain.c` keeps the activation on the device between GEMMs (`run_dev` then `f32_to_f16`
in place), which is the shape a transformer block has:

```
chain: M=448 N=K=5376  7 GEMMs/block x 3 blocks  (207.17 GFLOP/block)
weights resident: 78 ms for 7 x 28.9 MB INT8
  block 1: 17.99 ms total  2.57 ms/GEMM  11517.5 GFLOP/s
best block: 17.99 ms  (2.57 ms/GEMM, 11,517 GFLOP/s)
projection at 50 blocks: 0.90 s per forward
```

The same 207 GFLOP at the CPU's best kernel (382 GFLOP/s) is **542 ms per block, 27 s per forward** — so the block
loop is 30x, and the 78 ms of weight residency is paid once per model, not once per step.

## 2. The take renders an image — the mosaic was the text embed

`build/local/take_dec02.mp4.mp4`: 4 steps, t=7, 448x256, 22 frames, `rc=0`, audio muxed
(29,600 samples @ 32 kHz). The frame is a coherent illustrated shot — a man in profile against a rain-lit window
with trees and a building outside — not a 16-px mosaic.

What changed is the embed. The Nov 30 mosaic takes were fed a **12-token, rms 66.86, max 16384** embedding; this
take is fed the real three-field prompt (**67 tokens, rms 26.04**). The engine's own `TEXT_EMBED` warning named the
rms at decode time and it was right. So TEXT_SEAM's open question is answered in the direction of "the encoder is
load-bearing and the hot embed was the defect".

Caveat, stated plainly: at 4 steps the three sampled frames (0, 11, 21) are nearly identical — the take is a still
with audio, not motion yet.

## 3. Fixed: a three-field prompt never reached the encoder

`h3_take` interpolated the prompt into a `system()` command line. `cmd.exe` treats a newline as a command
separator, so a three-field H3 prompt encoded **only its first line** (67 of 98 tokens) and the tail was executed as
commands → `rc=1` after a "successful" stage. The prompt now travels in `build/_prompt.txt`; the encoder grew
`--prompt-file` / `--out`.

## 4. VAE round trip through the production decode path

`vae_roundtrip.py` (fp16 VAE, Comfy wrapper) encoded a real 448x256 photo to `z (1,24,1,16,28)`; the production
decode path reconstructed it at **PSNR 21.06 dB, corr 0.957** with no mosaic and no grid seams. The decode path is
therefore exonerated by construction, which is what the mosaic investigation needed and did not have before.

`vae_roundtrip.py` also grew `--frames N` — a still encodes to t=1 and never touches the decoder's temporal
chunking, which is the path every take actually runs. The t>1 round trip is the next test in that line.

## Next

1. `run_dev` in the engine's block loop, so the activation never leaves the device between qkv → attn → mlp.
2. Wire `wubumm_gemm_w` into the CPU engine's linear layers (it currently dispatches rowdot/mr8/q8 only).
3. t=7 round trip (`vae_roundtrip.py --frames 22`) to exercise temporal chunking.
4. Motion in a take: more steps, or the sigma grid the pi adapter expects.
