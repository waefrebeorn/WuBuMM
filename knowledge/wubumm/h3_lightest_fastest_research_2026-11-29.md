# Lightest + fastest ways to run H3 on this box — what others already measured (2026-11-29)

Researched live. Every number below is somebody's measured result, with the source. Our box:
RTX 2080 SUPER 8 GB (Turing, sm_75), Ryzen 5 3600, 64 GB RAM, 40.2 GB f16 checkpoint on NVMe,
C11/Vulkan engine streaming weights per block.

## The single most important finding

**Our bottleneck is not the GPU, it is the bytes.** A 2-step take at T=37 costs ~85 s/step of
which ~2.3 s/block is dominated by streaming a 40.2 GB f16 checkpoint. Everyone who runs H3 well
runs a *smaller checkpoint*, and the size options are already published:

| checkpoint | size | vs our 40.2 GB | source |
|---|---|---|---|
| f16 (ours, adapter merged) | 40.2 GB | 1.0x | local |
| pruned int8 convrot | **22.1 GB** | 1.82x smaller | `DeepBeepMeep/MiniMax-H3` (we have it) |
| pruned NVFP4 | 12.5 GB | 3.2x smaller, **Blackwell only** | wsjLL/MiniMax-H3-NVFP4 (1.90 s/it, 11.9 GB VRAM) |
| GGUF **Q4_K_M** | **11.4 GB** | 3.5x smaller | ComfyUI-GGUF ecosystem, freakyjolly guide |
| Q2_K text encoder | ~5.6 GB | — | same guide (paired with Q4_K_M DiT) |

musubi-tuner's ConvRot PR states the int8 convrot base weights shrink **~6x** on the quantised
layers, which is where the 22 GB figure comes from (only attn/mlp are quantised).

## Cross-step caching (First Block Cache / TeaCache) — big, but not for our sampler

This is the most-written-about H3 speedup and it is **the wrong tool at 2 steps**: the first and
last steps always run full, so with 2 steps there is nothing to skip.

Measured results, for the record:

| source | setup | result | quality |
|---|---|---|---|
| MiniMax-H3-Swift `docs/PERFORMANCE_GUIDE.md` (MLX, M3 Ultra, 864x480x124, 20 steps) | FBCache threshold 0.10 | **1.79x** repeated / 1.93x sweep | −16% high-frequency detail |
| same | threshold 0.15 / 0.25 | 2.60x / 2.93x | −28% / −44% detail |
| same | consecutive-reuse cap 3 → 5 | +8.4–9.5% (24.5% at 40 steps) | passed viewing |
| Icyoung/ComfyUI-MiniMaxH3-TeaCache | int8 convrot, 1024x576x124, 20 steps | **306.2 s → 102.1 s (3.0x)** | "matches reference under A/B" |
| alanliu14/ComfyUI-H3-StepCache | method from NVIDIA **Sol Engine** (`NVlabs/Sana`, `sol-engine`) | FBCache tiers 0.06/0.08/0.10/0.12; cache streams to RAM, ~0 VRAM | — |
| NVIDIA Sol Engine (RTX 5090) | full stack | 4.52x, of which cross-step caching alone **3.05x** | — |

Cache memory model (alanliu14, measured): three buffers of `(audio+video rows) x 5376 x 2 bytes`;
at 1664x960 / 362 frames that is **1.68 GB per buffer, 5.05 GB total** — and it is activations, so
an int8 checkpoint does **not** shrink it. On a 64 GB box, page-locking the cache next to a 37 GB
streamed checkpoint pushed the host into paging and killed the process. Lesson for us: if we ever
add it, stream the cache to pageable RAM and check free RAM first.

**What this changes for us:** nothing at 2 steps. If we ever run 8–20 steps (base model, no
distillation LoRA), caching is the first thing to implement — our sampler's step boundary is a
clean place for it.

## What these people measured as *not* worth it (so we don't spend a night on it)

From the Swift performance guide, all measured, all rejected:

- **Sparse attention** (Sol-Attn, axial/factorised): small gain once caching is on, and *visible
  temporal pulsing/flicker*. Rejected on quality.
- **int8/int4 matmul**: ~1.2% overall. The arithmetic was never the bottleneck.
- **Fused Q/K RMSNorm + RoPE**: 4.2x faster *kernel*, 1.2% per render.
- **Weight-layout/GEMM rearrangement**: exact 3.0–3.1% full-step gain — real, but below their gate.
- **Graph compilation / tensor fusion / AdaLN batching**: 0.5–1.8%.

Our engine already sits on the same truth: the GEMM kernel is not what we are waiting for.

## VAE decode: two published drop-ins

- **LightVAE Lite H3 (12-layer decoder)** — `lightx2v/LightVAE`, packaged by DeepBeepMeep as
  `minimax_h3/minimax_h3_lightvae_lite_{bf16,int8_convrot}.safetensors` (1.18 GB int8). Keeps the
  **original encoder** for image/reference conditioning, preserves H3's latent normalisation,
  temporal geometry and spatial tiling; decoder PSNR >56 dB vs the fp32 decoder on their checks.
  Paper (arXiv 2610.14726) claims up to **2.97x** decoding through on H3.
- **Sol VAE decoder (Comfy-Org)** — WanGP issue #2625 reports it as *faster and sharper than
  LightVAE* with a working patch (544p: LightVAE Lite INT8 4.5 s vs Sol INT8 — see the issue table).

Our decode is ~60–80 s per 124-frame take (measured from take wall times minus TE/probe/sample).
Either drop-in takes that to single-digit seconds, which is 10–17% of every take.

## Space savings that matter to us, ranked by what they buy

1. **int8 convrot (or Q4_K_M) checkpoint for the pi-2step model** — 40.2 → ~11–22 GB. This is the
   only lever that attacks both disk residency *and* per-step streaming time. Linear-ish win on the
   2.3 s/block figure.
2. **Faster VAE decode (LightVAE / Sol VAE)** — 60–80 s → ~5–20 s per take, no quality argument
   against it beyond "detail can differ".
3. **Two-phase generation (WanGP H3 "Two Phases")** — 480x864 becomes affordable: draft low-res,
   then refine at target. Cuts the 14,985-patch problem (3.6x the 256x448 cost) into one cheap pass
   plus a short refine.
4. **4-step turbo LoRA instead of 2-step** — more steps, but if it kills the degenerate-mode
   failures it pays for itself in re-fires. Weights already queued in `D:/models/h3_refs`.
5. **First-block cache** — only once we run ≥8 steps.
6. **NVFP4** — not this card (Turing has no NVFP4 path; the 12.5 GB int8 convrot is our equivalent).

## Sources

- MiniMax-H3-Swift performance guide: https://github.com/loading-awesome/MiniMax-H3-Swift/blob/main/docs/PERFORMANCE_GUIDE.md
- TeaCache for H3: https://github.com/Icyoung/ComfyUI-MiniMaxH3-TeaCache
- First Block Cache / Sol Engine port: https://github.com/alanliu14/ComfyUI-H3-StepCache
- NVIDIA Sol Engine: https://github.com/NVlabs/Sana (sol-engine branch)
- LightVAE packaging: https://huggingface.co/DeepBeepMeep/MiniMax-H3/blob/main/minimax_h3/LightVAE-README.md
- LightVAE paper: https://arxiv.org/html/2610.14726
- Sol VAE decoder issue: https://github.com/deepbeepmeep/Wan2GP/issues/2625
- NVFP4 numbers: https://huggingface.co/wsjLL/MiniMax-H3-NVFP4
- GGUF sizes / 16 GB guide: https://freakyjolly.com/best-minimax-h3-gguf-workflow-comfyui/
- 2080 Ti (22 GB) real-world runs: https://ai-muninn.com/en/blog/minimax-h3-on-modded-2080ti-22gb
- ConvRot int8 shrink: https://github.com/kohya-ss/musubi-tuner/pull/1025
