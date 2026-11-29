# STATUS — WuBuMM (MiniMax H3 / Music3, C11 + Vulkan + CUDA)

**One page. Everything here is a measurement or explicitly marked retracted.**
History lives in `knowledge/IMPROVEMENT_BACKLOG.md`; this file holds only what is true now.
Last verified: **2026-11-26**.

## How to gate any change

1. Latent must match the reference exactly (copy/conversion changes) **or** cos >= 0.999
   (genuine arithmetic changes) — see `docs/DOCTRINE.md`.
2. Quote the number with its provenance row in `docs/LEDGER.md`.
3. A performance claim needs the phase split, not a wall clock.

```bash
# 1-step golden run (H3, f16 ckpt on C: NVMe)
H3_NO_DEBUG=1 ./build/h3vk2_pi_tiled.exe \
  "C:/AI_NVMe/models/h3/minimax_h3_pi2step_f16.safetensors" 1 build/h3_dit_output_vae_format.bin
sha256sum build/h3_dit_output_vae_format.bin    # expect eebe29c574f9...
```

## Machine (this is the box every number below was measured on)

Ryzen 5 3600 (Zen2, AVX2, no AVX-512), 64 GB DDR4, RTX 2080 SUPER 8 GB (TU104, 48 SMs,
sm_75, **PCIe Gen3 x16 in the CPU slot since 2026-11-26**), checkpoints on C: NVMe.

## H3 measured state (1 step = 50 blocks, 944 tokens)

| quantity | value | ledger |
|---|---|---|
| wall, 1 step | **77.3 s** | L07 |
| wall, 2 steps | **126.0 s** (F32 ref path: 172.7 s) | L08 |
| upload link rate | **12.60 GB/s** (per-block 61.2 ms) | L05 |
| host staging | 12.7 s/step, disk-bound (raw read ceiling 5.97 GB/s) | L06 |
| compute | ~61 s/step (upload ~16 s + compute, so compute dominates) | L07 |
| latent, 1 step | `eebe29c574f9…` (== CPU F32 reference) | L09 |
| latent, 2 steps | `4d106bd70db5…` (F16 path == F32 path) | L08 |

## What is proven and must not be re-litigated

- The GPU F16->F32 widen path is **exact**: every block-0 weight buffer matches
  `wubbum_st_get_f32` with `exact == n`, `max_abs == 0.0`, `cos == 1.000000000`
  (`H3_WIDEN_PARITY=1`). Do not re-open "is the widen right".
- The card is at Gen3 **x16** (bus 08:00.0, CPU root port GPP8). 34/34 samples at 16x
  under load, 0 replays, 3.19 -> 13.155 GB/s on the same harness binary.
- Upload batching into one staging buffer is safe and is what bought 140.8 -> 102.4 s
  historically; the dangerous failure was growing the staging buffer mid-batch.
- Turing **has** FP16 tensor cores (34-41 TFLOPS measured on H3's shapes) and **no**
  native BF16 tensor path (6.8-7.1 TFLOPS, i.e. slower than FP32 cores). The old
  "F32 weights only on Turing" note is **retracted**.

## Open problems, in order

1. ~~**~43.8 s recurring first-block cost per step**~~ **RESOLVED 2026-11-26: it was the
   debugger.** `do_debug` runs (block 1 only, on unless `H3_NO_DEBUG=1`) full buffer
   downloads and `.bin` writes: block 1 compute is 23,663 ms with debug vs **296 ms**
   without (L16). Pipeline cache and CUDA interop were red herrings; the cost was readback.
   Every speed number before L16 is void. Clean: 2 steps **80.6 s**, steady step **~23 s**,
   init ~34 s one-time (L17).
2. **Compute is the bottleneck** (~61 s of 77 s). The biggest lever is the GEMM: the
   Vulkan FP32 path runs ~3.6 TFLOPS vs **34-41 TFLOPS** available on FP16 tensor cores.
   **Gate PASSED on real data (L10):** real ckpt weight x real RMSNorm dump gives
   `cos 0.999999987` at **8.2x** the FP32 cuBLAS time. Not yet wired into the engine —
   the next step is one block end-to-end, gated on the latent (cos >= 0.999), because
   this changes arithmetic and cannot be byte-identical.
3. **Host staging is disk-bound** (3.03 GB/s vs 5.97 GB/s raw). Sequential read into a
   pinned buffer, or a host-resident F16 cache (38.4 GB into 51.5 GB free RAM).

## Standing corrections (each cost a session)

- "Velocity rms looks right" is not a correctness oracle: a run on uninitialised VRAM
  printed `rms 1.09029` (closer to the documented "expects ~1.0") while the correct
  value was `2.24061`.
- **The debugger is ON by default and costs 80x.** Any timing run without
  `H3_NO_DEBUG=1` is measuring readbacks and disk writes, not the engine. This invalidated
  every baseline from L07/L08 (latents remain valid - debug only reads).
- `wubumm_vk_upload_add` used to write every copy at `buf->offset`, so N uploads into
  one buffer stomped each other. Fixed via `_add_off`; the signature is cos ~0 in the
  first region and exactly 0 for the rest.
- Wall-clock is not a link measurement: two runs with different batch counts/paths can
  have equal walls and a 4x different link rate. Compare bytes/transfer_seconds.
- A fresh reboot makes the first host-side timing look 2.6x worse (cold page cache).
- Bills-of-materials style claims need the file, flags and machine recorded, or they
  get re-litigated next session (see `docs/LEDGER.md`).

## Content lanes — the WuBuTV aggregation (2026-11-28)

Four lanes decide what the engine is *for*: **SLOPCANNON** (music video), **brainrot**
(volume), **fruit soap opera** (serial), **forehead numbers / "number on head"**
(one-rule story series). Aggregated links + measured sauce:
`docs/wubutv/LINKS_AND_SAUCE.md`. Gap register with named gates:
`docs/wubutv/GAP_REGISTER.md`. Both written 2026-11-28 after a hard freeze; every link in
the list returned HTTP 200 on that date, and the SLOPCANNON contract figures were pulled
live from `api.slop.cc/v1/capabilities` (they rent **H3**, 5–15 s scenes at 2K, 24 kHz mono
scene audio, 8 credits/output second).

The single biggest content blocker is not a model: **Kokoro parity is 1:1 but the C11
engine has no G2P and no `voice/*.pt` loader**, so it cannot narrate arbitrary text yet
(`GAP_REGISTER.md` §B1). That gate is first in the action list.

## Serving (new objective, 2026-11-26)

WuBuMM is to become an HTTP inference endpoint for other agents (shitpost clips,
slopcannon). Current state: **no server code exists at all** — zero sockets/HTTP in
`src/`, `tools/` or the driver. Every run is a fresh process that loads 38 GB.

Per-request pieces measured: DiT 77.3 s (1 step) / 126.0 s (2 steps). **Unmeasured and
probably dominant: the 26.7 GB 32B text encoder on CPU** (`tools/encode_text_wan2gp.py`
does `model.to("cpu")`), plus VAE decode and MP4 encode. Measure those three before
optimising anything else — see `.hermes/plans/2026-11-26_2300-api-service.md`.

Note the convergence: the ~28 s/step unaccounted cost (see open problem 1) is probably
per-process init, so **model residency is simultaneously the biggest serving win and the
resolution of that mystery**. Do them as one job.
