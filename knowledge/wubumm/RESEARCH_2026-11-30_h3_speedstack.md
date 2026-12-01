# H3 speed stack + MAGI-2 reality check — research notes (2026-11-30)

Sources reviewed, with what is actually usable by the WuBuMM C11 engine.

## 1. ComfyUI engineering: ComfyStreamerH3 (blog.comfy.org)

Goal was 15 s of video in ≤15 s on one RTX 5090 (32 GB), at 448×256, quality "watchable".
VRAM went **80 GB → <30 GB**. The stack, each item named with its artifact:

| Technique | Artifact / origin | Effect |
|---|---|---|
| 4 sampling steps | FastVideo FastH3 V2 / lightx2v turbo LoRA | 4× fewer model evaluations |
| **Sparse attention (VSA)** | `fasth3_vsa_gate.safetensors` (~3.9 GB) | full attention on **20 % of video blocks, ~80 % skipped**, prompt still attended |
| Smaller text encoder | `ClipProj-MiniMax-H3` (Qwen3-VL-4B) | **4.5 GB instead of 15.7 GB** |
| Smaller checkpoint | FastVideo pruned INT8 | fewer weights, 8-bit storage |
| Fused FP4 MLP | ByronLeeeee H3 optimisation suite | less weight memory, fewer temporaries |
| Tiled decode overlapped with NVENC | Kijai INT8 video decoder | encode of tile *n* runs while tile *n+1* decodes |

Reference point stated in the blog: FastVideo Preview V1 did 15 s at 1344×768 in 47.2 s **on a B200**.

**Directly relevant to us:** `minimax_h3_ref2va_pruned_int8_convrot.safetensors` — the ecosystem's
quantised checkpoints are **convrot**, confirming our `src/wubumm_convrot.c` dequant path is the
canonical one, not a local workaround.

## 2. Local Lab Digest: 4-step on 12 GB

- Sampler **er_sde + sgm_uniform**, 4 steps, **sigma shift video 6 / audio 3**.
  → conflicts with our hardcoded 12 (see §5).
- Measured peak ≈13 GB; 12 GB limit still ran; **8 GB not recommended — sampler needs ≈9 GB** and
  spills to system RAM. That is exactly why the tiled/paged path exists here.
- Prefers PyTorch cu130 builds: same workflow 4:30 on cu128 vs 1:37 on cu130, because the fast int8
  and attention kernels are only enabled on cu130.

## 3. SANA-Video 2.5 (arXiv 2611.37711, NVIDIA) — the structural one

16 B model, 5–15 s of 768p **with synchronised sound**, single GPU.

- **Hybrid linear attention**: fixed-size state at any sequence length (long-horizon friendly).
- **Parallel audio stream**: a 2 B audio stream exchanges with every layer of the 14 B video model
  through **time-aligned cross-attention**.
- **Cross-latent few-step distillation**: 4- and 8-step students learn from the **33 B MiniMax-H3
  teacher in the teacher's own latent space**; a **Gauss-Newton pullback through a learned adapter
  raises realised cosine of the teacher's update from 0.33 → 0.88**.
- Numbers: 4-step student, 5 s 768p with audio in **2.9 s on GB200** (~45× the 50-step teacher);
  8-step, 15 s in 14.7 s, or **9.0 s with Sol-Engine + MXFP8 + tiny VAE decoder**.
- Read-only reference banks → generation conditioned on multiple reference images/clips/sounds,
  each asset bound to a subject in the prompt.

**Why this matters here:** the cosine metric is exactly the parity language used in this repo. A
distillation student is judged by *how closely its update tracks the teacher's*, and the fix was
geometric (a pullback), not more steps. That is the same "one-to-one or nothing" standard applied
to a schedule instead of a tensor.

## 4. MAGI-2-preview NVFP4 (eternityspring) — not runnable here

- Only expert weights quantised: transformer **228 GB → 71.8 GB**.
- Requires **96 GB VRAM + 64 GB RAM**, full model resident, **offload explicitly unsupported**.
- 4-bit saves **VRAM and load time** (60.5 s → 9.5 s); per-step speed essentially unchanged.
- Their own timings on RTX PRO 6000: 10 s clip, 540p/100 steps = **32m47s**; 1080p (3+5 steps) = **18m31s**.

On an 8 GB RTX 2080 SUPER this is out of scope by an order of magnitude, and no offload path exists
to bridge it. H3 remains the engine that actually fits this machine.

## 5. Hardcode class removed: sigma shift

Our scheduler carried video shift **12** as a bare literal in four places (schedule warp, unwarp,
audio AdaLN, dual-shift mapping). The few-step ecosystem trains at **video 6 / audio 3**, and a
distilled student run on the wrong schedule degrades silently — no error, just worse output.

Fix: `H3_SHIFT_VIDEO` (default 12) and `H3_SHIFT_AUDIO` (default 3), with the dual-shift mapping
generalised to `sigma_a = sa*s / (sv - (sv-sa)*s)`, which reduces exactly to the previous
`3s/(12-9s)` at the defaults. Verified: at sigma 0.9 / 0.5 / 0.1 the old and new expressions are
bit-identical, so no existing render changes.

**Open question to test:** renders with a 4-step turbo/Sol engine should be compared at shift 12 vs
shift 6. If the distilled schedule is the mismatch, this is a free quality win at 4 steps.

## 6. Prompt-compiler lessons (superfang119, 768p → 2.5K pipeline)

From a 36-shot, 166.60 s 768p → 2688×1536 rebuild:

1. **Never put coarse grain in the source.** A diffusion upscaler cannot distinguish film grain from
   skin creases and turns every dark noise pixel into a high-contrast micro-crack ("tree-bark face").
   Add fine grain **last, at master resolution**, luma-only (`noise=c0s=3:c0f=t`), never per-channel.
2. **Isolate prompt prefixes by shot type.** A global "East Asian complexion" prefix applied to empty
   scenery shots summoned translucent ghost faces out of sea fog — the model had skin words and no
   subject. Character-shot and empty-shot optical prefixes must be physically separate.
3. **Strip camera/lens brand names from prop macro shots.** "shot on ARRI Alexa 35" caused the brand
   name to be printed onto a walkman prop.
4. Feeding four-view sheets straight into image generation produced twin/duplicate projections.

These are prompt-compiler rules, not model bugs, and they belong in whatever eventually replaces the
Python prompt assembly.
