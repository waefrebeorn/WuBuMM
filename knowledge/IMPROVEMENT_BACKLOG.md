# WuBuMM Improvement Backlog
Priority: P0 critical → P3 nice-to-have. Last updated 2026-08-27 05:30 EDT.

---

## P0 — MUST FIX FOR REALTIME OR BLOCKER

### [x] SageAttention Turing sm75 kernel patch (VERIFIED)
### [x] Training memory fix — gradient checkpointing + window=8 (VERIFIED)
### [x] Turbo-VAED loss recipe implemented (VERIFIED — 10k steps done, l1=0.0017)
### [x] Disk cleanup — freed ~112GB
### [x] ComfyUI benchmark — Spectrum wins at 1.76× (150s vs 264s baseline)

### [ ] WuBuMM C11 Music3 inference path (CORE ENGINE)
- Music3 pipeline fully implemented in C11 (wubumm_music3.c)
- Needs: Qwen3 GGUF loading + Flow-VAE decode + RVQ decoder
- Weights available: MiniMax-Music3-GGUF-Q4 (18GB total)

### [ ] WuBuMM C11 H3 video inference path (CORE ENGINE)
- H3 model loader + DiT + VAE decode in C11
- Needs: GGUF DiT + video VAE + audio VAE

### [ ] stable-diffusion.cpp integration
- C/C++ diffusion inference — model-agnostic
- Can replace ComfyUI for H3 generation
- github.com/leejet/stable-diffusion.cpp

### [ ] ACE-Step 1.5 for Music generation
- 3.5B params, 8GB VRAM, <10s per song on RTX 3090
- 100× speedup via distillation (50→8 steps)
- GGUF version available (calcuis/ace-gguf)
- ComfyUI node installed (ComfyUI_ACE-Step)
- Beats Suno on eval metrics, Apache 2.0 license

---

## P1 — SPEED STACK (ComfyUI — verified benchmarks)

### Benchmark Results (RTX 2080 SUPER, 0.2MP, 4-step, 5s clip):
| Config | Time | Speedup | Notes |
|---|---|---|---|
| Baseline (turbo LoRA v1.0) | 264s | 1× | New LoRA is better than old |
| + Spectrum | **150s** | **1.76×** | 🏆 WINNER on Turing |
| + CacheDiT | 195s | 1.35× | Needs >4 steps to amortize |
| + SLA Attention | 190s | 1.39× | Needs SM80+, falls back on SM75 |
| + Spectrum + CacheDiT | 150s | 1.76× | CacheDiT doesn't help at 4-step |
| + Spectrum + SLA | 150s | 1.76× | SLA doesn't help on Turing |
| + All three | 405s | 0.65× ❌ | Conflicts! |

### Installed Custom Nodes (20+):
✅ TE-Speed-MiniMaxH3-OSS (block-cache, ~45% speedup — needs model.py patch)
✅ ComfyUI-H3-CAB-Sampler (low-step solver)
✅ ComfyUI-H3-Fused-Kernels (modulation fusion)
✅ ComfyUI-H3-NVFP4-Fused-MLP (7% speed + 712MB VRAM)
✅ ComfyUI-H3-Long-Sequence (15s video on 16GB)
✅ ComfyUI-H3-Optimization-Controller
✅ ComfyUI-H3-Step-Profiler
✅ ComfyUI-CacheDiT (inter-step cache)
✅ ComfyUI-PlagueKind-Nodes (H3 SLA Attention)
✅ ComfyUI-Spectrum-MiniMax-H3 (spectral cache — WORKS)
✅ ComfyUI-sol-attn (Sol-Attn — Triton unavailable)
✅ ComfyUI_ACE-Step (music generation — needs librosa)
✅ H3-Optimizations (sparse attention)
✅ ComfyUI-MiniMax-H3-Turbo (core)
✅ ComfyUI-DaSiWa-Nodes (MiniMaxH3Cache)
✅ + 5 more utility nodes

### Installed LoRAs:
1. lightx2v/minimax_h3_fl2v_turbo_4step_v1.0_768p_comfyui_bf16 (1.9GB) — turbo 4-step
2. flashgen/minimax_h3_4step_lora_flashgen_v1.0_768p_bf16 (1.3GB) — VSD 4-step
3. lightx2v/MiniMax-H3-FL2VA-Acc-8Step (1.3GB) — PDD 8-step
4. minimax_h3_fl2v_turbo_4step_v0.1_768p_sla_comfyui_bf16 (1.9GB) — SLA 4-step
5. ACE-Step GGUF (downloading) — music generation

---

## P2 — RESEARCH FINDINGS (Seven Degrees of Kevin Bacon)

### Degree 1: Direct H3 optimizations
- SageAttention (Turing patched) ✅
- Spectrum (1.76× on Turing) ✅
- CacheDiT (1.35× at 4-step) ✅
- SLA (needs SM80+) ⚠️
- TE-Speed (45% — needs model.py patch) 🔧
- CAB-2 (12-step = 40% faster) 🔧

### Degree 2: Alternative models
- ACE-Step 1.5 — 3.5B, 8GB VRAM, <10s/song, beats Suno ✅ DOWNLOADED
- DiffRhythm 2 — 28× realtime, block flow matching
- stable-fast — compiles any diffusion pipeline (Linux only)

### Degree 3: C11 inference engines
- stable-diffusion.cpp — C/C++ diffusion inference
- llama.cpp — C/C++ LLM inference (Qwen3 for Music3)
- ggml-bridge — connects llama.cpp to sd.cpp
- vla.cpp — unified VLA runtime on ggml

### Degree 4: Music generation SOTA
- MiniMax Music 3 — 8B+0.6B+2.4B+123M, 5min songs, 32kHz
- ACE-Step 1.5 — fastest open-source, 100× distilled
- DiffRhythm 2 — 28× realtime
- YuE — 6B, 3-4min songs, Apache 2.0

### Degree 5: Video generation SOTA
- SPEED — one-step pixel diffusion, 63% faster
- RAVEN — real-time autoregressive (needs 24GB)
- PDD — parallel decoding distillation (8-step)
- FlashGen — VSD 4-step

### Degree 6: Compilation/acceleration frameworks
- stable-fast — diffusion pipeline compiler
- Pruna — model compression (stable-fast, x-fast, GPTQ)
- TensorRT — NVIDIA optimization (dozens of min compile)

### Degree 7: Hardware-specific
- Turing SM75: SageAttention works, SLA falls back, Spectrum wins
- Blackwell SM120: Sol-Attn beats Sage, NVFP4 fused MLP
- AMD: ROCm + ACE-Step native

---

## P3 — NICE TO HAVE

### [ ] Token reduction (24% speedup) — needs model modification
### [ ] 2-step distillation training
### [ ] Audio VAE swap for faster audio decode
### [ ] WuBuMM C11 engine parity with ComfyUI
### [ ] stable-diffusion.cpp integration for H3
### [ ] ggml-bridge for Music3 (Qwen3 in llama.cpp → flow matching in sd.cpp)

### STANDING DIRECTIVE (2026-08-26, user)
"for every single [component] that we can, we need to do this [tiny-distillation /
speed-replacement]. Research online recursively for speed. This is the way."

---

## 2026-11-26 — H3 C11 single-step time: measured breakdown (f16 pi2step)

Harness: `build/h3vk2_pi_tiled.exe <ckpt.safetensors> 1`, one Euler step,
`h3_dit_output_vae_format.bin` hashed after each run for bit-identity.

| Run | Checkpoint location | Step wall | Read/block (median) | Read sum |
|---|---|---|---|---|
| baseline | D: HDD | not timed (reads 259.5 s) | 5621 ms | 259.5 s |
| baseline | C: NVMe | **2m20.8s** | 1064 ms | 47.7 s |
| batched uploads | C: NVMe | **1m42.4s** | — | 24.8 s |

- **Landed** (`45f7f3e`): chunked weight upload batching (`UB_CAP` 768 MB) replaced
  10 × (vkQueueSubmit + vkQueueWaitIdle) per block. −27 % step time, latent
  SHA-256 unchanged (`eebe29c574f9…`), Euler `max_abs` 8.2631 in both runs.
- **Bug found by the hash gate:** `wubumm_vk_upload_add()` grew the staging buffer
  mid-batch, destroying a VkBuffer that already-recorded `vkCmdCopyBuffer` calls
  referenced → silent weight corruption (max_abs 6.3588 vs 8.2631). Fixed with
  `wubumm_vk_upload_reserve()` up-front + refuse-to-grow-mid-batch.
- **Correction to the 2026-11-25 note:** "upload-bound, not disk-bound" held only
  with a warm page cache. Cold, the D: HDD costs 5.6 s/block (50 blocks → 260 s),
  so checkpoint location dominates every kernel tweak. Keep the f16 checkpoint on
  NVMe; do not re-run it from D: and conclude uploads are the problem.
- **Next lever (not yet done):** the FP32 path converts f16→f32 on the CPU and then
  stages ~1.5 GB/block (~75 GB/step of PCIe + conversion). Upload f16 and convert
  in the dequant/GEMM shader, or drive the baked-INT8 checkpoint with GPU dequant
  (`H3_NO_GPU_DEQUANT` unset; note convrot checkpoints force host dequant +
  unrotate today, so they still pay the full 1.5 GB).

### 2-step run (same binary, C: NVMe) — 4m25.4s total
- reads are NOT the barrier once the page cache is warm: step1 22.8 s, step2 12.8 s
  (median 236-442 ms/block) for a 37.5 GB checkpoint in 64 GB RAM.
- wall: 1 step 1m42.4s, 2 steps 4m25.4s -> the second step costs ~163 s, i.e. the
  per-step cost is NOT flat: every step re-reads and re-uploads all 50 blocks.
- stage attribution in the 2-step run is UNRELIABLE (`compute` jumped from
  0.29 s/block to ~0.73 s/block without the queue draining at the boundary):
  always pass `H3_SYNC_STAGES=1` before quoting per-stage numbers.
- next lever: stop re-reading 38.5 GB per step. 38.5 GB fits in this rig's 64 GB
  RAM, so a host-resident weight cache (the repo already has `wubu_pinned_pool` /
  `wubu_weight_stream`) serves every step after the first from RAM; failing that,
  the baked-INT8 checkpoint halves the bytes to re-read.

### Per-block budget after batching (1 step, f16 ckpt on C: NVMe, warm cache)
50 blocks, medians: read **449 ms** + upload **591 ms** + compute **290 ms** = **1330 ms**
→ 66.5 s of real block work per step, plus a **~43.8 s one-time cost in block 1's
compute stage** (block 2 onward is 287-291 ms; no `bl == 0` init block exists in the
compute path, so it is driver-side — pipeline/JIT/CUDA-interop first use).

Ranked next levers (measured cost each would remove):
1. **Upload fewer bytes** — 591 ms/block is 1.5 GB of FP32 per block. INT8 + GPU
   dequant (`SHADER_DEQUANT_I8`, 385 MB) would cut it to ~150 ms: −22 s/step. The
   convrot checkpoints force host dequant+unrotate today; a pre-unrotated int8
   checkpoint (or GPU-side unrotate) unlocks the fast path. NOTE: it will not be
   bit-identical to the f32 path — gate it against the real reference, not a hash.
2. **Overlap upload with compute** — `upload_end` does `vkQueueWaitIdle`, so copies
   and compute never overlap. Double-buffer the weight set (2 x 1.5 GB VRAM, rig has
   ~4.5 GB free) + async submit: block time → max(591, 290) ms, ~−14 s/step.
   `h3vk_doublebuf.c` already demonstrates the pattern with batch_upload_async.
3. **Find the 43.8 s first-block cost** — 40 % of a 1-step run and paid on every run.
   Cheapest win if it is JIT/pipeline creation (move it before the step timer).
4. Host-resident weight cache — reads are only 449 ms/block, so this is last.

### Tested negatives for the 43.8 s first-block cost (2026-11-26)
- **Pipeline-cache hypothesis: FALSIFIED.** `vkCreateComputePipelines` was called with
  `VK_NULL_HANDLE`, so a persistent `VkPipelineCache` (serialized to
  `build/vk_pipe_cache.bin`) was added. It loads (537 KB) and saves correctly, the
  latent stays bit-identical (`eebe29c5…`), and block 1 compute is **unchanged:
  43.55 s cold vs 43.77 s warm** (total 2m27.7 s both). The cache is kept (correct,
  harmless, helps other drivers/paths) but it is NOT the fix — do not claim it as one.
- **CUDA-interop hypothesis: FALSIFIED, and it went the other way.** With
  `H3_NO_CUDA_INTEROP=1`, block 1 got *worse* (48.4 s) and block 2 went from 289 ms
  to **7839 ms**, so interop is a large win. Never disable it to chase this bug.
- Remaining suspects, in order: GPU clock ramp / first-touch VRAM commit on the
  ~1.5 GB weight buffers (block 1 is slow in EVERY stage: attn 21.5 s, ffn 15.5 s,
  mod 4.3 s, outproj 1.4 s — a uniform multiplier, not one hot kernel), or the
  weight-buffer first-touch page faults. Test by pinning clocks and by pre-touching
  the buffers with a dummy 1-byte dispatch per buffer before the step timer starts.

### CORRECTION (same day): the ~43.8 s cost is PER STEP, not one-time per process
Block-level compute from the 2-step run (`build/two_step.log`):

| block | compute |
|---|---|
| step1 blk1 | **43.800 s** |
| step1 blk2-50 median | 290 ms |
| **step2 blk1 (block 51)** | **43.855 s** |
| step2 blk2-50 median | 295 ms |

So every step pays ~43.8 s on its first block, and the two values agree to 55 ms.
That kills the "one-time process init" framing in the earlier notes (and is why the
pipeline cache made no difference — it is not compilation). A fixed per-step cost
that repeats to 0.1 % is much more likely a *wait* than variable work: suspect a
fence/semaphore wait, a descriptor/command-pool reset that scales with the set count
from the previous step, or interop synchronization — NOT clock ramp (that would be
once per process, and the GPU stays busy between blocks).

Next test (not yet run): `H3_STAGE_TIMING=1` on a 2-step run and compare block 1 vs
block 51 stage splits (attn/ffn/mod/outproj). Same split => a uniform wait;
one dominant stage => a specific barrier. Instrument before changing anything else.

## 2026-11-26 — upload cost is the PCIe link, not software

Instrumented `wubumm_vk_upload_add`/`_end` (`H3_UPLOAD_SPLIT=1`), production path
(`H3_NO_DEBUG=1`), 1 step, f16 ckpt on C: NVMe, latent bit-identical (`eebe29c5…`):

| | total | per block |
|---|---|---|
| CPU staging memcpy | **5.44 s** | 109 ms (14.1 GB/s — fine) |
| GPU submit + fence wait | **24.11 s** | 482 ms |
| batch count | 150 (3/block) | ~512 MB/copy |

76.8 GB uploaded per step at **3.19 GB/s**.

**Root cause: the card is running PCIe Gen 3.0 x4** — `nvidia-smi` reports
`pcie.link.width.current = 4` against `max = 16`. Gen3 x4 raw is 3.94 GB/s, so the
transfer path is already at ~81 % of the physical link. No batching, staging or
queue change can beat this: **the only software wins left reduce the number of bytes
crossing the link.**

Ranked, with the new numbers:
1. **Fewer bytes** — the baked-INT8 path uploads 385 MB/block instead of 1536 MB
   (GPU dequant, `SHADER_DEQUANT_I8`): ~124 ms/block, **−18 s/step**. Blocked on a
   37.5 GB checkpoint conversion, and it will NOT be bit-identical — gate it against
   the reference with cos >= 0.999, not a hash.
2. **Overlap transfer with compute** — double-buffer the weight set (2 x ~1.3 GB
   VRAM, 4.5 GB free) and stop `vkQueueWaitIdle`ing per block: per block becomes
   max(482, 290) instead of 482+290, **−14.5 s/step**. Works at x4 because compute
   is small enough to hide under the transfer.
3. **Hardware (tell the user, not the compiler)** — the 2080 SUPER supports Gen3 x16
   (3.94 -> ~13 GB/s effective). If it is in a chipset/M.2-riser x4 slot or a x4
   physical slot, moving it to a x16 slot is ~18 s/step for free, on every future
   model, with no code change. Verify the slot before writing more transfer code.

### Where the 1536 MB/block actually comes from (checkpoint accounting)
`minimax_h3_pi2step_f16.safetensors`, block 0, straight from the header:

- on disk: **737.1 MB per block, 736.7 MB of it F16** (only 0.4 MB F32; no I8 data)
- expanded to F32 for the GEMM: **1473.7 MB per block**  <-- what crosses the link today
- uploaded as F16 instead: **~737 MB/block**

The checkpoint has 200 `comfy_quant` marker tensors even though every weight is F16,
and `h3vk2_safetensors_v2.c:652` sets `convrot = 1` globally if **any** of them exists
-> `WEIGHT_DEQUANT: CPU + CONVROT UNROTATE` on every run. So the tool dequantizes/
unrotates on the CPU, widens f16 to f32, and stages 2x more bytes than the file holds.

**Next implementation (highest value at any link width): upload F16 and widen on the
GPU.** A `f16_to_f32` compute shader (model it on the existing `bf16_read_shader`,
registered as shader 2) plus a persistent device-local F16 scratch (~800 MB, 4.5 GB
free): host->scratch copy of 737 MB instead of 1473 MB, then a convert dispatch into
the F32 weight buffer. Halves transfer: 482 ms -> ~241 ms/block, **-12 s/step at
Gen3 x4**, and it also removes the CPU f16->f32 widen from the read stage.
Bigger prize later: an F16 GEMM keeps weights at half size in VRAM too.

## 2026-11-26 — WHY the link is x4: the card is in the chipset slot (PRIME X570-P)

Board: **ASUS PRIME X570-P**, BIOS 3001 (2020-12-03), Ryzen 5 3600, RTX 2080 SUPER.

Per the ASUS manual the board has exactly one CPU slot and one chipset x16-length
slot: slot 2 = `PCIe 4.0/3.0 x16_1` (CPU, x16 mode), slot 3 = `PCIe 4.0 x16_2`
(chipset, **max at x4 mode**), plus 3 x1 slots.

Evidence the card is in **PCIEX16_2 (chipset)**:
- Windows location path: `PCIROOT(0)#PCI(0102)#PCI(0000)#PCI(0200)#PCI(0000)`;
  ACPI `_SB.PCI0.BXBR.BYUP.BYD2.BYS2`. It hangs off `0102` = the CPU->X570 chipset
  bridge (ACPI `BXBR`), not the CPU root port (`0101`, ACPI `GPP0`).
- `pci.bus_id = 00000000:04:00.0`. The CPU x16 slot enumerates at bus 01.
- Link width is 4x **under load** (sampled at 41-75% GPU utilisation, 30 samples,
  never above 4x) — so this is not PCIe idle downshift.
- 3.19 GB/s measured vs 3.94 GB/s raw Gen3 x4 ceiling. Consistent.

Consequences: (a) uploads are capped at the x4 slot; (b) worse, everything crosses
the CPU<->chipset uplink (Gen4 x4 = ~7.9 GB/s) which is shared with NVMe, USB, SATA
and LAN — the GPU transfer is competing with the rest of the machine.

**Fix (hardware, user action):** move the card to `PCIEX16_1` — the long slot
nearest the CPU (it sits directly under the top x1 slot). Verify after boot with
`nvidia-smi --query-gpu=pci.bus_id,pcie.link.width.current`: expect `01:00.0` and
`16x`, and ~12.6 GB/s effective (Gen3 x16; the 2080 SUPER is a Gen3 card). Expect
upload 482 ms -> ~120 ms per block, i.e. roughly -18 s/step, plus no more contention
with the chipset devices. In BIOS also check `PCIEX16_1 Bandwidth` is not set to
[X8 Mode]/[PCIe RAID Mode].

## 2026-11-26 — FIX LANDED: card is now in PCIEX16_1, and the F16 widen path was broken

### 1. Hardware fix VERIFIED (the previous entry predicted this)

The card was physically moved to the CPU slot. `nvidia-smi` now reports
`pci.bus_id = 00000000:08:00.0`, `pcie.link.gen.current = 3`,
`pcie.link.width.current = 16` against `max = 16`.

**Correction to the prediction above:** the slot is bus **08**, not 01. Location path
is `PCIROOT(0)#PCI(0301)#PCI(0000)`, ACPI `_SB.PCI0.GPP8.X161` — the CPU root port at
`03.1` (GPP8), not `01.1` (GPP0). The width is what matters and it is x16; do not use
"expect 01:00.0" as the acceptance test, use `link.width.current = 16`.

Evidence, same binary `pcie_bw.exe` (1 GiB pinned, built before the move) before/after:

| | before (slot 2, chipset) | after (slot 1, CPU) | ratio |
|---|---|---|---|
| link | Gen3 **x4** | Gen3 **x16** | 4x |
| H2D pinned 1 GiB | 3.19 GB/s | **13.155 GB/s** | 4.12x |
| D2H pinned 1 GiB | not separately measured pre-move | **13.198 GB/s** | — |
| 737 MB upload projection | 482 ms | **59 ms** | — |

(482 ms is the measured pre-move per-block GPU submit+wait; 59 ms is `pcie_bw`'s own
projection of the same 737 MB at the new rate.)

`Replays Since Reset = 0`. Sampled 34x under sustained load (util 44-76 %): every
sample `gen 3, width 16` — no idle downshift, no intermittent retrain.

Measured through the real H3 upload path (`H3_UPLOAD_SPLIT=1`), bytes/sec on the link
only (independent of batch count / binary):

- x4 slot: 77.07 GB / 24.11 s = **3.197 GB/s**
- x16 slot: 38.54 GB / 3.06 s = **12.60 GB/s** (3.94x, 96 % of the synthetic peak)

### 2. BUG FOUND AND FIXED: the F16-widen path was feeding random weights to the GEMM

Adding `H3_WIDEN_PARITY=1` (dump the widened device buffer, compare element-for-element
against `wubumm_st_get_f32` on the host) proved the widened weights were **garbage**:

```
qkv Q   n=38535168 exact=3356    bad=38531806 cos=0.000071004  MISMATCH
qkv K   n=38535168 exact=3343    bad=38531822 cos=0.000293430  MISMATCH
qkv V   n=38535168 exact=2936    bad=38532223 cos=-0.000258088 MISMATCH
out     n=38535168 exact=3208    bad=38531954 cos=-0.000015688 MISMATCH
fc1     n=77070336 exact=62265   bad=77007921 cos=0.000000000  MISMATCH
fc2     n=77070336 exact=79116   bad=76990948 cos=0.000000000  MISMATCH
```

Root cause: `wubumm_vk_upload_add` recorded `copy.dstOffset = buf->offset`, i.e. always
the **buffer base**. The F16 path uploads four tensors into *one* `scratch_f16` buffer
at four different regions, so each upload overwrote the previous one at offset 0 and
the widen read regions that were never written. The cos values confirm the layout
exactly: region 0 held the *last* upload (fc2, uncorrelated with Q), everything past
154 MB was untouched VRAM, i.e. **all zeros** — hence the exact `cos = 0.000000000`
for fc1/fc2 and near-zero for the qkv slices.

Note this was NOT a small numerical drift: the model was being run on noise, and it
still produced a plausible-looking latent (`Velocity rms = 1.09029`, closer to the
"expects ~1.0" line than the correct 2.24061). **Velocity rms is not a correctness
oracle.** Only the weight-level one-to-one check is.

Fix: `wubumm_vk_upload_add_off(ctx, buf, dst_off, data, size)` (+ `ub_add_off` wrapper);
`wubumm_vk_upload_add` is now a thin wrapper passing `buf->offset`, so every other
call site keeps its old semantics. The four F16 uploads pass `region_elem *
sizeof(uint16_t)`.

After the fix, same probe:

```
all six buffers: exact = n, bad>1e-6 = 0, max_abs = 0.000000e+00, cos = 1.000000000  OK
latent SHA-256 = eebe29c574f980750456e3a07ecf486de1a3e39dd0e40a45b593ce21cf66f4a5
```

Byte-identical to the CPU F32 reference path, and the end-to-end latent is back to the
reference hash. Never accept `cos >= 0.999` here — the widen is an exact dtype
conversion, so anything below 1.0 is a bug, not "F32 noise".

### 3. Where the time goes now (x16, correct path, 1 step)

| stage | before (x4, F32 path, pre-move exe) | after (x16, F16 widen, fixed, tiled exe) |
|---|---|---|
| wall | 1m40.2 s | **1m17.3 s** |
| CPU staging memcpy | 5.44 s | 12.69 s |
| GPU submit+wait | 24.11 s | **3.06 s** |
| bytes across link | 77.07 GB | 38.54 GB |
| link rate | 3.20 GB/s | **12.60 GB/s** |

**Caveat on the wall delta:** the pre-move 1m40.2 s is the *old* binary on the F32
path, and the 1m17.3 s is the tiled-attention binary on the fixed F16 path, so that
−22.9 s mixes two changes and is not a clean link A/B. The clean link A/B is the
`pcie_bw.exe` row above (same binary before and after: 3.19 -> 13.155 GB/s). The clean
*same-binary* comparison at x16 is F32 path 1m43.0 s vs fixed F16 path 1m17.3 s.

Same binary, same checkpoint, so the F32 path at x16 (1m43.0 s, 12.35 GB/s on the
link) and the fixed F16-widen path at x16 (1m17.3 s compare directly: the F16 path
wins by **25.7 s** because it skips the host-side dequant/unrotate/widen work, even
though it moves fewer bytes at a lower host-read rate.

Bottleneck is no longer the link — it is **compute (~61 s of the 77 s wall)**, of which
the ~43.8 s recurring first-block cost is ~57 % of the whole step.

### 4. Next levers, re-ranked at x16

1. **The ~43.8 s per-step first block** — now the single biggest item. Unchanged by the
   link work; still unexplained (pipeline cache and CUDA interop both falsified).
2. **CPU staging is now disk-bound, not RAM-bound:** 38.54 GB at 3.03 GB/s while raw
   sequential read of the same file is **5.97 GB/s** (measured twice, so not page
   cache). It fault-reads scattered per-tensor regions from the mmap. Fix: read the
   F16 block sequentially into a pinned host buffer (or keep a host-resident F16 cache
   — the checkpoint is 38.4 GB and there is 51.5 GB free RAM), then upload from RAM at
   ~13 GB/s. Ceiling: 12.69 s -> ~6.4 s sequential, ~2.9 s if host-resident.
3. Re-test the INT8 GPU-dequant path now that the link is fast: fewer bytes matter much
   less at 12.6 GB/s, so it should be ranked by *CPU work removed*, not bytes saved.

### 5. Cross-check: F16-widen vs F32 reference, TWO steps (not just one)

Same binary, same checkpoint, 2 steps, 100 blocks, 77.07 GB uploaded:

| run | wall | latent SHA-256 |
|---|---|---|
| F32 reference path (`H3_NO_GPU_WIDEN=1`) | 2m52.7 s | `4d106bd70db5c2bd…` |
| F16 widen path (fixed) | **2m6.0 s** | `4d106bd70db5c2bd…` |

**Byte-identical**, and the fixed path is **46.7 s faster**. Final `Velocity rms =
1.94455 mean=-0.05008` in both.

Link stability over all 100 batches (per-batch, not averaged): median **12.59 GB/s**,
min 9.79, max 12.82 — no batch below 8 GB/s. Per-block transfer 61.2 ms median vs
482 ms on the x4 slot (**7.9x per block**).

Staging per batch varied 49.5-376.3 ms and *fell* as the run progressed (page-cache
warm), confirming it is disk-read bound, not code bound. A host-resident F16 cache
(38.4 GB into 51.5 GB free RAM) should hold it at the ~49.5 ms warm floor.
