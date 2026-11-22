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
