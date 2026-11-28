# Slerming ComfyUI — C11-native model runtime for WuBuMM

**Thesis:** WuBuMM becomes the best inference engine by owning the *math*, not by calling
Python. ComfyUI is the model zoo and the node graph; if we own both in C11, WuBuMM runs every
model ComfyUI runs — H3 video, Yue audio, TAE, the text encoders — as one native binary.

## Why this is now proven, not aspirational

Three findings from the H3 correctness arc make the case concretely:

1. **We outsourced the reference and lost 1:1.** `src/vae_decode.h` says, in the tree:
   *"VAE decode wrapper — calls PyTorch subprocess for bit-exact Wan2GP output. Avoids F32
   accumulation gap from C tiled matmul vs PyTorch BLAS."* The shortcut bought parity with a
   subprocess and cost us the ability to ever verify our own decoder. That is the whole argument
   for slerming ComfyUI in one sentence.

2. **Specs live in Python, so our C was wrong by omission.** The H3 VAE is a *chunked* decoder
   (`clip_length 17`, `token_drop 3`, `vae_ratio_t 4` → 5 tokens/chunk, 2-token overlap, 3-frame
   pre-pad, `17n+5` lattice → 22 frames for T=7). Our C expands T→4T = 28 frames and produces
   vertical striations. The correct algorithm is ~40 lines in `comfy/ldm/minimax/vae.py`; we did
   not have it. Owning the port means owning the spec.

3. **Verified engines make the port tractable.** All 49 H3 transformer blocks now match an
   independent reference to 1e-7 on both modalities (block 0 `0.999999881`, blocks 1–47 chained
   min `0.999999225`, block 48 `0.999999404`). We know what "correct" looks like numerically, so a
   ported module can be gated on the same standard instead of on faith.

## What "master all" means, honestly

ComfyUI is on the order of half a million lines of Python. A line-by-line port is not the goal and
would be a mistake. The goal is a **C11-native runtime that owns the primitives** every model
needs, plus a **compatibility layer** for model-specific recipes:

Own once, in C11 (opaque structs, minimal includes, self-contained modules):

- `safetensors` + quantization + `convrot` (exists: `src/wubumm_safetensors.c`, `wubumm_convrot.c`)
- matmul / attention / conv kernels with **f64 accumulation** so results are BLAS-comparable
  (this is the actual fix for the "F32 accumulation gap" that caused the torch shell-out)
- samplers / schedulers, VAE decode+encode with chunked temporal IO
- node-graph executor with typed tensors and a small node registry

Port per model, gated on 1:1 (cos ≥ 0.999999 against the ComfyUI reference):

- H3 video: DiT (verified), VAE (in progress), text conditioner
- Yue audio, TAE, audio VAEs
- whatever the model zoo needs next

## Milestones

| # | milestone | gate |
|---|---|---|
| M1 | C11 VAE decoder, 36 blocks, standalone binary (no torch subprocess) | cos ≥ 0.999999 vs numpy **and** torch on the same latent |
| M2 | C11 chunked temporal assembly (`17n+5` lattice, overlap blend) | 22 frames for T=7; per-frame cos vs ComfyUI output |
| M3 | Remove the torch shell-out: `vae_decode.exe` becomes pure C11 | byte-identical output to M1/M2 artifacts |
| M4 | C11 text encoder (H3 conditioner; later T5/Qwen for other models) | temb cos ≥ 0.999999 vs reference |
| M5 | Node-graph executor + node registry | run a 2-node graph end to end in C11 |
| M6 | Yue audio port | cos ≥ 0.999999 on a known clip |

## Rules for the port

- **1:1 or it is broken.** cos ≥ 0.999999, not "close". The H3 arc spent ~20 ledger entries on a
  reference that was itself wrong; never accept an approximate match as done.
- **Verify the instrument before blaming the module.** Reproduce one intermediate value
  independently (plain numpy) before concluding a ported module is at fault — the SiLU
  double-activation bug lived for the whole arc because nobody did this.
- **Never route around the math.** A subprocess, a "known f32 gap", or a "close enough" tolerance is
  a shortcut that hides a defect. If the accumulation is wrong, fix the accumulation.
- **Own the spec.** When a behaviour lives in Python upstream, read it, quote it in the code, and
  port it exactly — the chunking parameters above are the model of how it should be done.

## Current state (2026-11-28)

- H3 transformer: **49/49 blocks verified**, both modalities, 1e-7.
- H3 VAE: front end (`post_quant_conv`) **exact** vs torch; 36-block body unresolved
  (numpy vs torch `0.789721549`); temporal assembly known-wrong against a written spec.
- `build/h3_vae_st.exe`: **real standalone C11 VAE decoder** now builds (fixed an unguarded SIMD
  body in `wubumm_safetensors.c` and a batch-file paren that falsely reported BUILD FAILED).
- `vae_decode.exe`: still a torch wrapper — that is M3's target.
