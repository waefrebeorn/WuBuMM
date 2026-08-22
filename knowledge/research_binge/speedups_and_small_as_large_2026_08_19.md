# Speedups + "use the small as the large" research — 2026-08-19

> Author: WuBuDesk. Live web_search + web_extract of primary papers/blogs.
> Mandate: "look for speedups research; look for new ways to use the 0.8B as the 8B via methods —
> that is HUGE for BOTH MODELS." Every claim carries a `[ref]`.

## A. The "0.8B as the 8B" lever — THREE concrete methods (applies to BOTH Music3 and H3)

The user has `/d/1aivoice/WuBuMM/models/Qwen3.5-0.8B-Q4_K_M.gguf` (architecture `qwen35`,
name `Qwen3.5-0.8B`). This is the SAME architectural family as the Music3 8B Global LLM
(Qwen3/3.5) and a natural draft/student for it. Three research-backed ways to make it stand in
for the 8B:

### A1. Speculative decoding (draft small, verify large) — 1.8–6.5x
- Vanilla SD: small aligned model proposes K tokens, large target verifies all K in ONE forward
  pass; accepted tokens are free. Mathematically identical output to greedy/sampled decode.
  [ref] https://localaimaster.com/blog/speculative-decoding-guide
- **EAGLE-3** (2025): feature-level drafting, multi-layer feature fusion ("training-time test"),
  direct token prediction (not feature prediction). Speedup up to **6.5x** (~1.4x over EAGLE-2).
  Uses a tiny draft head trained on the target's features. Ideal C11 port: the draft head is a
  couple of matmuls, the target is our existing flow/LLM forward.
  [ref] https://arxiv.org/html/2503.01840v1  (code: https://github.com/SafeAILab/EAGLE)
- **Medusa**: multi-head token prediction, NO separate draft model (heads on top of target).
  1.8–2.5x. [ref] https://localaimaster.com/blog/speculative-decoding-guide
- **Directly relevant**: arXiv 2601.11580v2 "Speculative Decoding: Performance or Illusion?"
  explicitly benchmarks a **0.6B draft + 8B target** pairing (the EXACT Music3 ratio) on vLLM,
  covering nn-gram/EAGLE/EAGLE-3/Draft-Model/MTP across batch sizes. Key findings:
  - Every SD variant beats no-SD baseline; speedup shrinks as batch size grows (compute-bound).
  - Verification by the target dominates; acceptance length varies by token position/request.
  - Outputs are NOT always bit-identical (kernel parallelism + FP variation) — matches our
    "GPU cos 0.99 is the F32 floor" reality; SD preserves the distribution, not exact bits.
  [ref] https://arxiv.org/html/2601.11580v2  (bench: https://github.com/orgs/SpecDecode-Bench)

### A2. Self-speculative decoding (early-exit, ONE model) — up to 1.86x, no second model
- **LayerSkip** (Meta, 2024): train with layer-dropout + early-exit loss → single model acts as
  both draft (exit at layer E) and verifier (remaining layers). Uses shared KV cache + shared
  compute. [ref] https://arxiv.org/html/2404.16710v1
- HF transformers: `assistant_early_exit` arg; `facebook/layerskip-llama2-7B` is the reference
  pretrained model. [ref] https://huggingface.co/blog/layerskip
- HUGE for us: our `wubumm_qwen3.c` already runs layer-by-layer. Adding an early-exit unembed
  at layer ~E (tunable) + verification by the full 8B needs NO second model and NO extra VRAM.
  For H3 (50 layers) exiting at ~24 and verifying with 25–49 is the same pattern.

### A3. Hidden-state distillation (small mimics large's features) — cross-arch, no shared tokenizer
- **DistillKit** (Arcee): two methods — (1) logit KD (KL, needs shared tokenizer, best gains),
  (2) **hidden-states KD** (align intermediate layer reps; supports cross-architecture, e.g.
  Llama-3.1-70B → StableLM-2-1.6B). [ref] https://www.arcee.ai/blog/distillkit-v0-1-by-arcee-ai
  (code: https://github.com/arcee-ai/DistillKit)
- **Flex-KD** (2025): parameter-free, gradient-based selection of the task-relevant teacher
  hidden subspace; distills only that into the student. +3.75% over linear-projector baseline;
  handles differing teacher/student hidden sizes. [ref] https://arxiv.org/html/2507.10155v2
- **CKA hidden-state matching** (OpenReview): Centered Kernel Alignment to match hidden states of
  DIFFERENT dimensionality → smaller students, higher compression. [ref] https://openreview.net/forum?id=IcVSKhVpKu
- This is the RIGHT method for Music3's Hybrid-LM: distill the 8B Global LLM's hidden states INTO
  the 0.8B so the 0.8B produces the conditioning the 2.4B flow-matching module needs — i.e. the
  0.8B *becomes* the global structure model. Our `wubumm_cond_enc` (softmax-mix of 8 layers +
  conv1d) is exactly the feature-fusion point to retarget.

### A4. Hypernetworks (small net GENERATES large weights) — the "methods" wildcard
- A hypernetwork (small) outputs the weights of a much larger target net. MotherNet, Hypernetworks
  survey. [ref] https://arxiv.org/html/2312.08598v2  [ref] https://alphaxiv.org/abs/2306.06955
- Speculative for us: a tiny C11 hypernet could generate per-layer LoRA-style deltas for the 0.8B
  to approximate the 8B on a given prompt — extreme compression, but research-stage.

## B. General LLM inference speedups (for the C11 engine)

- NVIDIA inference-optimization canon: KV cache, **FlashAttention (fused)**, continuous/in-flight
  batching, paged attention, MQA/GQA, quantization (FP8 KV, AWQ, GPTQ), speculative decoding.
  [ref] https://developer.nvidia.com/blog/mastering-llm-techniques-inference-optimization/
- FlashAttention lineage: FA3 (Hopper), FA4 (Blackwell). fuse layers to cut HBM round-trips.
  [ref] https://pub.towardsai.net/llm-inference-optimization-730b2d718a44
- **PackInfer** (2026): compute+IO-efficient attention, -13–20% latency, +20% throughput vs
  FlashAttention on batched inference. [ref] https://arxiv.org/html/2602.06072v1
- llama.cpp speculative mode: 1.8–2.3x for 70B+1B. Our Vulkan+F32 engine should mirror: draft
  head on GPU, verify with the full flow/LLM forward. [ref] https://localaimaster.com/blog/speculative-decoding-guide
- C11 discipline to steal: hand-tuned AVX2/AVX512 kernels, zero deps, CPU+GPU hybrid, persistent
  weight arenas (we already do this in `wubumm_flowmodel_gpu.c`). [ref] https://github.com/ggml-org/llama.cpp

## C. Angel-coder action list (both models)

1. **Add early-exit + self-speculative to `wubumm_qwen3.c`** (LayerSkip pattern): unembed at a
   tunable layer E, draft, verify with full 8B. No second model, no extra VRAM. HUGE for Music3
   (8B Global LLM) and H3 (Qwen3-VL-32B encoder + 50-layer Omni-Transformer).
2. **Port EAGLE-3 draft head as a small C11 module** (`wubumm_eagle.c`): tiny matmuls reusing
   target features; verify with our existing forward. 2–6x on the LLM pass.
3. **Hidden-state distillation path for Music3**: use the 0.8B (`Qwen3.5-0.8B`) as student, 8B
   Global LLM as teacher, Flex-KD/CKA to align → 0.8B emits the conditioning. Wires directly
   into `wubumm_cond_enc`.
4. **Fix the verifier crash** (`dbg_denoise.c` died in denoise step 2 — double-free or malloc
   pressure at 200 frames; reduce N_FRAMES/N_STEPS and re-run to get the spectral_flatness proof).
5. **Fuse QKV + attention** (FlashAttention-style) in `wubumm_flowmodel.c` / `wubumm_qwen3.c` to
   cut HBM traffic; steal PackInfer's batched-attention trick.

## D. The 0.8B asset (verified)
- Path: `D:/1aivoice/WuBuMM/models/Qwen3.5-0.8B-Q4_K_M.gguf`
- Architecture: `qwen35` (Qwen3.5 family). Name: `Qwen3.5-0.8B`. GGUF v3, 320 tensors, Q4_K_M.
- Has SSM fields (conv_kernel/state_size/group_count/time_step_rank/inner_size) → it is a
  Qwen3.5 hybrid/SSM variant, NOT a plain dense 0.8B. Confirms it is a capable small model in the
  same lineage as the Music3 8B Global LLM (Qwen3/3.5). Usable as: SD draft, self-spec exit
  student, or hidden-state-distillation student.
- NOTE: our engine currently loads the 8B Global LLM from `/d/WuBuMM_build/llm_weights` (bin
  dump). To use the 0.8B we need a GGUF reader that yields F32 slices (mirror `h3_ref_block.py`);
  the `gguf` python lib reads it but our C side needs the equivalent. Track as acquire item.

---
Saved 2026-08-19. Next sweep: EAGLE-3 code (SafeAILab/EAGLE) for the C11 draft-head port;
LayerSkip training recipe for self-spec; PackInfer attention kernel; a GGUF→F32 slice reader
for Qwen3.5-0.8B.
