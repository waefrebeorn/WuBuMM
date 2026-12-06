# WuBuMM — FIX ALL queue (ordered, each item has an acceptance test)

Rule: no item is closed without a runtime artifact. "It compiles" is not a result.
Order is dependency-first: nothing downstream is worth fixing while the DiT emits noise.

---

## F1 — RETRACTED: DiT does NOT emit noise (visually verified)

**Correction:** neighbour-correlation on the *latent* is NOT a validity test for H3 — the VAE's latent
space is spatially whitened, so corr ~0.02 is the expected signature of a healthy latent, not noise.
Decoding the same take on the new GPU VAE and converting to frames shows a **coherent riverside scene**
(tree-lined banks both sides, horizon, water, reflections) that is stable across frames 0/7/14/21.
The engine was working the whole time; the metric was wrong.

**What remains open under F1 is motion, not correctness:** per-frame YAVG difference over 21 pairs is
mean 0.942, min 0.382, max 2.132 (0-255 scale) — coherent but nearly static, which would fail
SlopCannon **G4 (performance window)** for an MV. Cause is under-stepping (2-step distilled) and prompt,
not broken math.

**Accept:** a take whose frame-rule diffs show real motion (mean > ~4) and passes G4, at 3-4 steps.

---

## F1-HISTORICAL (kept as record; the diagnosis below was WRONG)

**Symptom (measured):** neighbour correlation of the predicted latent is noise at every
configuration: pi 2-step 448x256 `-0.15/-0.07`, pi 2-step 720p `0.02/-0.06`, base 20-step
192x320 `0.672/0.678`. A coherent take needs ~0.9+.

**Exonerated against `D:/engines/ComfyUI-041/comfy/ldm/minimax/model.py` (source, not memory):**
- rope: fused learned-weight RMSNorm then partial split-half, `rot = pairs*2` = 96 dims
- AdaLN: `h = norm(x)*(1+scale)+shift`, `x += gate*other` (CPU :281/:391, Vulkan :673 `+1.0f`)
- swiglu: `gate, up = x.chunk(2,-1)` -> `silu(gate)*up` (CPU :399)
- QKV: one fused `[hidden, 3*inner]`, contiguous q|k|v (packer: `blocks.N.attn.qkv_proj.weight`,
  `3*IH` rows, `3*IH` scales)
- layout order: text -> cond/refs -> audio (`audio_t*2`) -> video (matches ours)
- geometry: `LATENT_T` = 5k+2, frames 17k+5 (matches vendor spec)
- decode contract: engine writes `[T*H*W, 24]`, feed `wubumm_h3_vae` directly

**Therefore the fault is numerical, in weights or dtype.** Next tests, in order:
1. **Weight-identity probe:** dump block 0 `qkv_proj.weight` f16 rows 0..7 as loaded, compare to the
   safetensors reference values with `od`. Any mismatch = loader bug (convrot unrotation, scale
   application, or transposed `[H, 3*IH]` vs `[3*IH, H]`).
2. **Single-block parity:** run ONE block CPU vs Vulkan on an identical input row and compare rows.
   `tools/c_h3block_compare.c` already exists for this — it is the isolate-then-compare instrument.
3. **AdaLN export check:** `block_N_adaln_w/b` values vs the reference tensors, per modality slot.
4. **Tolerance-1 forward:** feed the reference's own x0 and confirm one Euler step reduces error.

**Accept: corr >= 0.90 on a 2-step pi take at 448x256, and a decoded frame that passes SlopCannon G1.**

---

## F2 — GPU VAE decode (blocks MV throughput)

CPU decode: ~40 min / 960 tokens. `h3_vae_gpu_v3.c` has `main()` and self-contained static shader
handles (line 36) -> it was never compiled, not unbuildable. Build:
`h3_vae_gpu_v3.c + src/wubumm_vk2.c + src/wubumm_safetensors.c + src/h3vk2_wload.c` (-lvulkan-1).
Usage: `h3_vae_gpu_v3.exe <video_vae.safetensors> <latents> <out> [nblocks]`.
Weight: `D:/models/h3_refs/MiniMax-H3-video_vae_fp16.safetensors`.

**Accept: 22 frames at 1248x704 decoded in < 30 s, and tile cos >= 0.999 vs the CPU path.**

---

## F3 — Kill the cold first pass (641 s -> ~9 s)

Measured: step 1 `12,764 ms/block` upload, step 2 `124.6 ms/block`, same engine.
Per-block device buffers are cached in `res_state[bl]`; the whole model's buffers are built inside
step 1. Fixes: `H3_RESIDENT=N` pre-allocates `[0,N)` (int8 358 MB/block, N=16 fits 5.7 GB);
or a 2-3 slot ring reused per block so allocation happens once, not 50 times.
Note the pathology did NOT recur at 720p (167 ms) — reproduce at 448x256 before and after.

**Accept: take 1 at 448x256 completes in < 20 s total (2 steps).**

---

## F4 — Throughput: 12.3 TFLOPS of 107 (11 %)

720p: 338 ms/block compute for ~4.16 TFLOP. Ideal = 8-9x faster, which is the difference between
11 takes (9.2 min) and the 60 s target for 10 s of video. Route the FFN to the coopmat `v6` kernel
(measured 65 ms/block on the f16 path) instead of shader 33. Then set FULL residency via the int4
pack (110 MB/block, warm `H3_I4_CACHE`) and drop the 124 ms upload.

**Accept: 720p take <= 8 s, 11 takes <= 90 s for a 10 s MV plate.**

---

## F5 — Missing stages (WuBuMM must own them, C11/Vulkan)

1. `MiniMaxH3ReferenceToVideo` — ref2va conditioning. Absent. Required by the shipped workflow
   (`C:/HOT/workflows/h3_ref2va/graph/*.json`). Reference: `PackedLayout` refs blocks + `_ref_t_span`.
2. GGUF loader (`UnetLoaderGGUF`) — currently safetensors only.
3. 2K latent upscale (LBH 2D conv + MMH3 tiling) — ComfyUI-only today.
4. FaceRefine, RIFE — ComfyUI-only/uninstalled.

**Accept per stage: byte-identical or cos >= 0.999 against the ComfyUI reference output.**

---

## F6 — SlopCannon acceptance (the only definition of done)

9 MVs for THE QUAHOG GOLDEN ALBUM, each passing the SlopCannon gates
(G1 identity, G2 no on-screen text, G3 no licensed material, G4 performance window,
G5 line-ratio 0.80-1.25, G6 banger, G7 wrong-lyric) plus the frame rule at native fps.

**Current: 0/9.**
