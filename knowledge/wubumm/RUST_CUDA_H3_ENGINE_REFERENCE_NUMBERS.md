# Reference: a bespoke Rust+CUDA MiniMax-H3 engine with published numbers

Source: @yu_ichi_suzuki (Highdrama), 2026-12-02. This is the closest published analogue to what we are
building - a from-scratch H3 engine that bypasses ComfyUI - so its numbers are the calibration we have been
missing. Everything below is quoted from the post, not inferred.

## What they built

- Removed Python, PyTorch and ComfyUI entirely.
- **Rust single binary, zero external crates**, used only for orchestration: commands, tokenizer, safetensors
  loading, stage-to-stage handoff, PNG/WAV export, FFmpeg invocation.
- **All compute in CUDA C++20.**
- Targets RTX 5090 (Blackwell, 575 W) and DGX Spark-class GB10.
- **Same INT8 weights as ComfyUI. Same block-sparse attention approximation.** They state explicitly that the
  engine adds **no** precision-reducing step of its own.

## Their measured speeds (RTX 5090, 575 W)

| workload | ComfyUI | their engine | speedup |
|---|---|---|---|
| H3 I2V 1344x768, 5 s, Pika 6-stage - **cold** (start to first export) | 112.9 s | **54.8 s** | **2.06x** |
| same - **warm** (loaded, prompt changed) | 57.8 s | **46.6 s** | **1.24x** |
| 0 -> 768p -> 3D upscale -> 1952x1088 (DMAD 3-stage) -> export | 158.1 s | **92.6 s** | **1.71x** |
| heavy final cut: 5 reference images, 10 s, 1088p finish - cold | 574.9 s | **455.6 s** | **1.26x** |

## The two numbers that matter to us

**1. Warm compute speedup is only 1.24x.** They say it themselves: the biggest win is startup and model
loading; with both sides warm the video computation is about 1.24x. A competent bespoke CUDA engine over
ComfyUI is therefore a **tens-of-percent** win on compute, not an order of magnitude. This is the honest
ceiling to measure ourselves against, and it means any claim of a 10x compute win needs explaining, not
assuming.

**2. Same latent returns PSNR 42.6 dB against ComfyUI.** They call this "the image is almost the same" and
note the seeds differ so the videos differ, but the accuracy is equivalent. So the accepted bar for "no
precision loss" in a custom H3 engine is ~42.6 dB PSNR - **not** bit-exactness. Our own bar is stricter
(byte-identical, cosine >= 0.999). Worth keeping deliberately, but it means we can compare against published
work without demanding bit-exactness from them.

## What they say did the work

- Kernel-level optimisation, not quantisation: "even without quantising, just tightening the kernels makes it
  considerably faster".
- Cribbed from local-LLM optimisation work plus Blackwell/GB10-specific tuning.

## Caveats for our rig

Their figures are Blackwell (5090) and GB10. Ours is an RTX 2080 SUPER (Turing, 8 GB). Blackwell fp8/fp4
paths, larger shared memory and the newer async pipelines are not available to us, so **none of these ratios
should be transferred to our hardware as an expectation**. What transfers is the shape of the result: cold
start dominates, warm compute gains are modest, and parity is judged at tens of dB, not at zero difference.
