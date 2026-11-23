# Online optimization + kernel research — 2026-11-23 (in progress)

Scope: all optimization angles for WuBuMM/WuBuWizard, then kernel-level.
Rig: Ryzen 5 3600 (12 threads, AVX2 only, no AVX-512), RTX 2080 SUPER
8 GB Turing sm_75 (FP16 tensor cores, no BF16, no FP4), 64 GB RAM.

Sources checked directly this session (plus four parallel research agents):
- https://github.com/Dao-AILab/flash-attention/discussions/1682 — Turing support question.
- https://docs.nvidia.com/cutlass/latest/media/docs/cpp/gemm_api.html — CUTLASS GEMM model.
- https://deepwiki.com/neutrino-gpu/cutlass/5.1-volta-and-turing-(sm70sm75) — SM70/SM75 tensor-core generation.
- https://sgl-project-sglang-93.mintlify.app/concepts/continuous-batching — continuous batching.
- https://arxiv.org/html/2505.20353 — FastCache for diffusion transformers.
- https://openaccess.thecvf.com/content/CVPR2025/papers/Liu_Timestep_Embedding_Tells_Its_Time_to_Cache_for_Video_Diffusion_CVPR_2025_paper.pdf — TeaCache.
- https://github.com/snailium/llama.cpp-vulkan/blob/main/docs/VULKAN-PERF-RESEARCH-20260910.md — Vulkan perf methodology.

## Ranked angles (locally actionable)
1. **Zero model swaps / residency.** Verified here: pinned memory cut sampling
   26% and full wall 4.5× on the pi3 path. Model staging is a first-class
   metric, not a background detail. Hardware ceiling: 8 GB cannot hold both
   DiT and text encoder; that is a measured negative, not a policy choice.
2. **Prefix KV cache.** Highdrama thread reports custom-node prompt KV reuse;
   SGLang/vLLM literature agrees. Local seam exists (`wubu_prefix_cache.c`),
   but DA flag: its `nodes[16384]` each with 256 children + 256 KV blocks is
   ~1 GB of host memory — unsuitable for the H3 text encoder as-is. Need a
   slim, hive-backed variant before wiring it into a video path.
3. **Tandem/island timing.** Fixed this session: async submit, explicit frame
   wait, per-frame timing, zero measured handoff. Gate: 16-frame overlap test
   1.586 s vs 2.56 s serial.
4. **Per-block precision override.** H3-Tiny author retained blocks 30–39 in
   INT8 while NVFP4 collapsed lines. Turing cannot do FP4, but the block-
   sensitivity methodology is portable. Our block-drop/remap mechanism is
   the same architecture class.
5. **DiT step caching (TeaCache/FastCache/MixCache).** Training-free caching
   of unstable timestep outputs; reported ~1.94× on video diffusion. Our
   ComfyUI path is only 2 steps, so cache overhead may dominate. Gate first
   on a 4-step config or a native 42-block run, not on the 2-step path.
6. **FlashAttention/FlashInfer/PagedAttention.** Strong on Ampere+; Turing
   support is limited and our GPU has no BF16/FP4. A Vulkan/FP16 attention
   kernel with online softmax is the portable form, but it must beat the
   current host-Layernorm + F32 GEMM path on this exact GPU.
7. **CUTLASS/cuBLASLt warp-tiled INT8/FP16 GEMM.** Turing has `mma.sync`
   (not WGMMA); warp-tiled kernels with cp.async and shared-memory swizzle
   are the relevant reference. Our engine is Vulkan C11, so port the tile
   algorithm, not the CUDA source verbatim.
8. **Quantization in-kernel (QuaRot/SpinQuant/BitNet).** Operate in quant
   space, no dequant round-trip. Long-term; needs manifold/cosine gates.

## Landed engine deltas this session
- `wubu_tandem`: async zero-latency submit + `wait_frame` + `stats_ex`,
  overlap gate PASS, commit `6fc733e`.
- Hive-backed agnostic module registry (opaque C11, stable pointers, O(1)
  unregister), gate PASS, commit `75aa471`.
- H3 AdaLN F16→F32 dtype fix and block-drop parser, commits `7f65be6`,
  `d11e98c`.

## Notes on evidence
- Every number above is either a local gate output or a cited external claim.
- External speedups are hypotheses until a local runtime artifact exists.
- No H3-Tiny/NVFP4 weights were acquired: MiniMax H3 license excludes the USA.

## Parallel agent results (folded)
All four research agents returned. Detailed kernel findings live in
`2026_11_23_kernel_research_deep.md`; inference-engine findings reinforce the
ranked list above:
- Persistent pinned staging pool (extends our measured 26% win) and CUDA
  graphs keyed by shape are the next host-side levers.
- sm75-specific quant layouts: W8A8 INT8 / W4A16 FP16, never BF16/FP8/FP4.
- FlashAttention-2, official Sol-Attn, WGMMA/TMA and Triton ≥3.3 are sm80+;
  rejected on this GPU. Community sm75 FA/Sage paths exist but need local gates.
- Prefix KV cache is high-ROI but our existing `wubu_prefix_cache.c` is ~1 GB
  of host nodes; a slim hive-backed variant is required first.

## Strata weight-streaming delta (landed)
- Studied Strata paper + Strata-LLM batched-DMA notes + HF expert-streaming
  blog. Core pattern: hot weights stay in VRAM, all experts in pinned RAM,
  huge lookup table on SSD read a step ahead; GPU/CPU/copy-engine work
  concurrently through a pinned "doorbell".
- Negative control from Strata: batched DMA cut submission latency 82.7% but
  total transfer only 1.3% and full-model tok/s did not improve. Measure
  end-to-end chunk delivery, not enqueue time.
- Added `wubu_weight_stream` C11 core in wubuwizard: tandem stage A = SSD read
  into host ring, stage B = upload callback into VRAM; chunk metadata in the
  hive. Byte-exact 8-chunk gate PASS (`ehead37f`).
- Added slim prefix cache (exact token match, LRU, hive-backed, ~4 KB/entry
  instead of ~1 GB) with gate PASS (`989529d`). This closes the prefix-KV
  action from the Highdrama thread.

## Final local gates for this cycle
- 42-block native H3: no-drop 230.92s, H3-Tiny block-drop 214.41s (7.2%
  wall saving, all in weight load; compute unchanged).
- Native attention variants: float4, 4-query, tiled 8-query all byte-identical
  to baseline; none materially faster. Dispatch overhead 0.1ms. SLA sparse
  path rejected (2.4x slower, cos 0.965). Attention remains the real target.
- WuBuWizard is now agnostic at the module level: hive-backed registry with
  one-call boot for 5 built-in modules, gate PASS.
- Strata-style SSD->pinned RAM->VRAM streamer: byte-exact Vulkan gate PASS;
  1GiB A/B 0.641s sequential vs 0.462s tandem (1.38x) with pinned memory.

## Open
- Aggregate the four parallel research agent outputs into this doc. ✅ done.
- Build a slim hive-backed prefix cache and gate it on an identical-prefix
  text-encode run. ✅ cache built and gated; H3 text-encode wiring still open.
- Choose one kernel tile experiment and A/B it against the current F32 GEMM.
