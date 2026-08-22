# WuBuMM — End-to-End C11 Ownership Roadmap (Triple DA)

> Goal: own the ENTIRE MiniMax Music3 (text→song) + H3 (text→video+audio) stack in
> C11/Vulkan, every stage verified by cosine-similarity against reference anchors.
> No full generation in the verification loop — dump tensors, cosine-compare. Go heavy
> first (full scope), then refine. Angel-coder: fix broken code, don't throw away working work.

## ✅ VERIFIED (don't rebuild, guard with regression gates)
- **Music3 flow-matching transformer (GPU/Vulkan)**: PyTorch-1 vs GPU-1 cos=0.992,
  PyTorch-36 vs GPU-36 cos=0.996. Layernorm runs on CPU inside the block (VK layernorm
  shader multi-row reduction is BROKEN → CPU `host_layernorm` workaround, <1% compute).
- **Comparison methodology**: 3-ref cosine (PyTorch F32 / C-F32 / GPU-C11), shared input,
  skill `wubumm-cosine-compare`. Reference anchors in `D:/WuBuMM_build/reference_outputs/`.

## 🔴 CRITICAL ENGINE DEFECT (size-agnostic — blocks ALL Qwen LLM sizes)
`wubumm_qwen3_forward` (src/wubumm_qwen3.c) was a generic Llama block: NO RoPE, NO
QK-norm. Qwen3 (8B AND 0.8B) REQUIRE both. FIX APPLIED: added struct fields
(`q_norm`, `k_norm`, `rope_base`, `has_qk_norm`), `wubumm_qwen3_init_ex()` (takes q/k-norm
weights + rope_base), and rewrote forward to apply per-head QK-norm (RMSNorm over
head_dim, eps 1e-6) + HF RoPE (base 10000) on Q/K when `has_qk_norm`. Legacy `init()`
path still skips norm/rope (backward compatible). COMPILES clean.
VERIFICATION IN PROGRESS: tools/compare/c_llm_prefill.c loads all 36 layers of the
REAL 8B from D:/1aivoice/WuBuMM/models/MiniMax-Music3/language_model via wubumm_st,
embeds 01_tokens.bin, runs prefill, cosines vs reference_outputs/02_llm_prefill_hidden.bin.
BUG FOUND+FIXED: Qwen3 q_norm/k_norm weights are [head_dim] (broadcast across heads),
NOT [qh*hd]. Indexing q_norm+h*hd read OOB → crash. Fix: apply q_norm/k_norm with NO
per-head offset (shared weight per head). COMPILES clean at -O2; full-prefill cosine run
pending.
DEBUGGING NOTES (don't repeat): 01_tokens.bin is F32 token ids (read as float32, not
int64/int32!); MinGW `long` is 32-bit (use int64_t); rmsnorm AVX2 kernel is fine in
isolation. TEMP debug flags removed; has_qk_norm reverted to `(q_norm_w&&k_norm_w)?1:0`.
FIXED harness mismatches (these caused -0.066, NOT engine bugs): (a) reference
02_llm_prefill_hidden = llm.model().last_hidden_state = PRE final model.norm → do NOT
apply model_norm in harness; (b) config eps=1e-6, harness used 1e-5 → changed to 1e-6;
(c) Qwen3 rope_base=1,000,000 (not 10,000) → applied.
ENGINE VERIFIED via FAST test: 1 synthetic Qwen3 block, C vs pure-numpy → cosine 1.0
(<1s, no model load). RoPE+QK-norm+GQA+SwiGLU+residual all correct. New fast harnesses:
tools/compare/c_llm_block1.c + ref_block1.py.

## 🟠 LLM REPLACEMENT (boss directive: 8B too big/unnecessary → small LLM)
- 8B export on disk incomplete (only layers 0-8, 34-35 of 36) → 8B full verification
  uses the ORIGINAL safetensors (full) instead.
- Base asset present: D:/1aivoice/WuBuMM/models/Qwen3.5-0.8B-Q4_K_M.gguf.
- Plan: (1) VERIFY engine RoPE+QK-norm vs 8B ref → (2) run small LLM (0.6-0.8B) in C11,
  verify vs its own PyTorch prefill → (3) DISTILL 0.8B to mimic 8B's Music3 token
  output (targets = 8B-generated semantic tokens from reference_pipeline/reference_outputs).
  Speedup = remove documented bottleneck (LLM ~10s/frame Python → C11 small LLM).
- DA flag: GGUF 0.8B is Q4_K_M but engine Q2_K kernel → may need F32 export or Q4 loader.

## 🟡 STAGE-BY-STAGE VERIFICATION (reference_pipeline.py anchors exist for ALL)
Pipeline order (Music3): tokens → LLM prefill → autoregressive frames → condition enc →
flow → vocoder/DAV → audio. Each stage has a `reference_outputs/*.bin` anchor.
| Stage | C11 module | Reference anchor | Status |
|-------|-----------|-----------------|--------|
| 1 tokens | tokenizer (wubumm_st/tokenize) | 01_tokens.bin | TODO compare |
| 2 LLM prefill | wubumm_qwen3 (FIX RoPE/QK-norm) | 02_llm_prefill_hidden [1,4096] | ✅ engine via FAST test; e2e rerun pending |
| 3 LLM autoregressive | wubumm_qwen3 + sampler | 03_frame_hiddens [1,3,32768] | TODO |
| 4 condition enc | wubumm_cond_enc | 04_condition [1,10,2048] | TODO |
| 5 flow matching | wubumm_flowmodel ✅ | (weights only, CPU-slow ref) | VERIFIED (cosine) |
| 6 vocoder/DAV | wubumm_dav / wubumm_vocoder | (weights only) | TODO |
| RVQ depth dec | wubumm_depth_dec / wubumm_rvq* | rvq_depth_decoder/ subdir | TODO |
| H3 block/norm/conv/snake/mmrope/audio | wubumm_h3* | H3 refs (DiffSynth/MLX) | TODO |

## 🟢 OPTIMIZATION (after correctness, per HARDWARE_TRUTH_OPTIMIZATION.md)
- BF16 weights (mem traffic), OpenMP over M (6 cores), AVX2 (NO AVX-512 on Zen2).
- Turing sm_75 = FP16 tensor cores, NO BF16 on GPU → GPU path must use FP16.
- Q2_K GEMV 1.82x vs F32, 12.2x less mem. Differential harness = ground truth.

## TRIPLE DEVIL'S ADVOCATE (risks)
1. ⚠️ "Re-create entire codebase" could mean THROW AWAY working modules — NO. Audit
   shows src/ is ~60 modules, mostly built/tested. Re-verify + fix, don't rewrite.
2. ⚠️ 8B weights incomplete → verification of 8B impossible; pivot to small LLM is right.
3. ⚠️ GGUF Q4_K vs engine Q2_K mismatch could block small-LLM load → check before build.
4. ⚠️ Layernorm shader broken → CPU workaround OK for now but GPU-only path needs fix later.
5. ⚠️ Reference_pipeline uses Qwen3-8B (4096 hidden); small LLM has different hidden →
   harness must be parameterized per model, not hardcoded 4096.

## NEXT ACTIONS (in order, go heavy)
1. FINISH qwen RoPE+QK-norm engine fix (struct done; add init_ex body + rewrite forward + header).
2. Build LLM prefill cosine harness for a COMPLETE weight set (small LLM F32 export, or
   complete 8B subset) → measure + verify.
3. Condition encoder cosine vs 04_condition.
4. RVQ depth decoder + vocoder vs anchors.
5. Distill small LLM from 8B token targets.
6. Wire end-to-end C11 with cosine gates; optimize.

## REFERENCES
- Comparison harnesses: knowledge/COMPARISON_HARNESSES.md (10+ Music3/H3 runners).
- Engine truth: knowledge/ENGINE.md, knowledge/ARCHITECTURE_REFERENCE.md.
- Hardware truth: knowledge/HARDWARE_TRUTH_OPTIMIZATION.md.
- Skill: wubumm-cosine-compare (methodology), wubumm-engine (state).
