# H3 gap hunt — pulled repos + slermage shortlist (2026-11-22)

Cloned into `C:\Users\eman5\WuBuMM\reference\` (depth 1):
- `rapid-h3` (jeet0733/Rapid-H3) — docs/kernels.md, csrc/attn_cake/DESIGN.md.
- `minimax-h3-rdna4` (0c33) — custom_nodes/disk_readahead, triton_rms_rope, fused_elementwise, long_video_memory.
- `h3-opt-suite` (ByronLeeeee) — plugins/ComfyUI-H3-Fused-Kernels/kernels.py.
- `h3-tensorfold-rtx` (jayleaton) — tfvideo/kernels.py, attention.py.
- `h3-notes` (matsuo-koya) — measured field notes, negative results.

## Verified gaps in WuBuMM (with evidence)
1. **Fused elementwise gaps.** Our Vulkan block uses 2 launches for modulation
   (`x*(1+scale)` then `x+=shift`) and 2 for each gated residual. Rapid-H3 and
   h3-opt-suite fuse these into one pass each (bit-identical at bf16 for the
   latter). Port: shader 47 `h3_fuse.slang` (mode 0 = res+gate*x, mode 1 =
   x*(1+scale)+shift). In progress.
2. **QK norm + RoPE is still a CPU round-trip** in our Vulkan tool (download
   Q/K, RMSNorm, q/k weights, half-split rotary, upload). Rapid-H3 fuses q/k
   RMSNorm + RoPE into the attention prepass; rdna4 has a fused Triton kernel.
   Port target: fold into `h3_attention_v6.slang` prepass, remove CPU path.
3. **No weight read-ahead.** rdna4 `disk_readahead` prefetches next block
   weights into page cache while GPU computes; bit-identical. Our tool loads
   block weights on demand from safetensors. Port target: C11 prefetch thread
   using `ReadFile`/`madvise` over the staged NVMe model file.
4. **No audio decode in native path.** Native Vulkan now computes audio latent
   [T,32] but has no BigVGAN/audio-VAE WAV output. ComfyUI path has audio.

## Do NOT port (measured negatives from h3-notes)
- Zironic H3MemoryOptimization: 1.27× but output changes and it fails on GGUF.
- Poll ComfyUI HTTP during sampling: stalls 18–43 s.
- Blackwell NVFP4 / sm121 INT8 CUTLASS kernels: no SM75/8GB evidence; do not
  claim speedup on RTX 2080 SUPER.
- SageAttention / FastVideo VSA on this rig: no measured SM75 result.

## Research claims that remain UNVERIFIED for this rig
- Rapid-H3 3–5× (DGX Spark sm_121, not Turing).
- rdna4 14.9 min clip (RDNA4 16 GB, not Turing).
- h3-tensorfold-rtx NVFP4 path (Blackwell).

## Delegated research results integrated (2026-11-22)
- Verified 15 repos; highest-value code targets now cloned into `reference/`:
  `sd-cpp` (MIT, HEAD `0d71f963af9c`) contains native C/C++ H3 audio VAE
  (`src/model/vae/minimax_h3_audio_vae.hpp`), video VAE, GGUF loader and
  Vulkan convrot quant shaders; `ai-toolkit` has a verified standalone
  `audio_vae.py` with `fold_audio_vae_weight_norm` and strict state-dict load
  (0 missing/unexpected keys, 151,282,160 params, decode verified).
- Audio decode path is VERIFIED by the audio research: diffusers >= 0.43
  `AutoencoderKLMiniMaxH3Audio`, local fp32 safetensors is a passthrough,
  config at `scratch/h3audio_verify/audio_vae_diffusers/config.json`,
  script `scratch/h3audio_verify/decode_h3_audio_latent.py`.
  Cross-check vs ai-toolkit decode max_abs_diff 4.67e-5. Our own latent is
  still video-row output, not real audio rows — pipeline verified, content not.
- slermes audit: no arena allocator, no real thread pool, no Vulkan wrappers
  in the local snapshot. Only low-risk patterns worth porting: dynamic-array
  lifecycle from `src/agent_context.c`, storage vtable/worker lifecycle from
  `src/hermes_memory.h`, bounded string/JSON telemetry from
  `src/tool_executor_full.c`. Do not double-port duplicated
  `agent_loop_full.c`.
- Do NOT chase SM86+/NVFP4 kernels on this CC7.5 8GB rig: Spark/Sol/Sage
  sparse attention have no SM75 measurement, INT8 ConvRot attention is
  known-broken on Turing. Only Spectrum has a local 1.76x result (GPL-3.0,
  clean-room port only).

## Fused-elementwise DA result (2026-11-22)
- Ported shader 47 (fused modulation + gated residual). Block-level cos stayed
  1.0 on blocks 0/25/49, but full-run latent rms changed 2.466 -> 2.815 and
  maxdiff at block0 was 0.12 (rms 32.6) from HLSL FMA contraction.
- REVERTED the fuse: full run 5m07s, frame byte-identical to verified coherent
  version. Lesson: block cos 1.0 is NOT enough; check maxdiff + latent rms.

## 4-step native path FAILS 1:1 gate (2026-11-22)
- Full 4-step run completed (19m41s), latent rms 2.338, VAE/MP4 succeeded.
- Visual inspection: noisy mosaic, NOT a coherent scene. The earlier
  "multi-step more coherent" judgement was a vision-model inconsistency;
  under 1:1 standard the multi-step trajectory is rejected.
- 1-step remains the only native path with an independently inspected coherent
  frame; even that is not a 1:1 reference match yet.
- Audio-row and spec-rope paths remain rejected for the same reason.

## Audio-row integration (experimental, H3_AUDIO_ROWS=1) — NOT visual-passing
- Added 84 channel-major audio rows (42 latents x 2) between text and video,
  audio_patch_proj embedding, tag 2 AdaLN, audio rotary positions, separate
  audio sigma (shift 3) Euler update, and exact audio_out head.
- Pipeline works end-to-end: DiT -> video VAE -> MP4, audio latent -> diffusers
  audio VAE -> 32 kHz WAV -> muxed A/V MP4.
- BUT video regressed: latent rms 2.553 vs 2.466 and frame is noisy.
  Audio rows perturb joint attention incorrectly; oracle parity for the
  audio-row layout has NOT been built. Do not claim usable A/V yet.
- Default path (H3_AUDIO_ROWS unset) remains the verified coherent video path.
