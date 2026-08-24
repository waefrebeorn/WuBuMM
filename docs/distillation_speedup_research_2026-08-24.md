# D1 Distillation Speedup Research — 2026-08-24 (online, verified sources)

## Rig context
RTX 2080 Super 8GB (Turing sm_75, **FP16 tensor cores, NO BF16**), Ryzen 5 3600,
64GB? system RAM. Teacher Qwen3-8B, Student Qwen3-0.6B (vocab 151k!).

## Measured baseline (v1 naive online KD)
- Step 0 logged at 21:54, no step 10 by 22:03 → >60s/step, VRAM spill to shared RAM
- Root cause: full-vocab KL at seq 2048 = logits tensor [B,2048,151936] fp32 ≈ 2.5GB
  per copy ×(student+teacher+grad) + 8B teacher resident = OOM spill

## Finding 1: Offline Top-K KD is THE validated method ✅ (we already built this)
**arXiv 2608.03796** (Ryskulov et al., Aug 2026, Multiverse Computing):
- Cache teacher top-K logits ONCE, train student against cache → matches online loss
- **~29% faster/iter, up to 41% higher throughput, ~½ peak memory**
- K=100 is their config; τ=1 forward KL
- Our `distill_qwen3_v2.py` already implements exactly this pattern (independently).
  Their addition we lack: **fused chunked KL loss** — never materialize vocab-sized
  tensor; peak memory linear in seq len. Code: github.com/CompactifAI/Full-Chunked-KL-Loss

## Finding 2: Attention backend on Turing
- **FlashAttention-1 supports Turing** (flash-attn ≤1.0.8): 2–4× speedup at seq 128–4K
- **FA2 does NOT support sm_75** (matches our SageAttention finding: broken/slow on sm_75)
- Action: try flash-attn 1.x wheel; else PyTorch SDPA math/mem-efficient backend

## Finding 3: LoRA instead of full fine-tune — biggest single win for us
- Full FT of 0.6B: params+grads+AdamW(FP32 m,v) ≈ 0.6×2 + 0.6×2(fp32 grads)+0.6×8 ≈ 7GB+activations → spills
- **LoRA r=16**: trainable ≈ 0.6% params → optimizer state ~50MB; base weights frozen FP16 ~1.2GB
- Reddit LocalLLaMA Qwen3 findings: rank 8 best, 8B trains ~30min/4k examples
- Unsloth supports Qwen3 LoRA, auto-selects **fp16 on pre-Ampere**, claims 2× faster / 70% less VRAM
  (Windows support: check; fallback = peft + gradient checkpointing)

## Finding 4: On-Policy Distillation (Qwen3's own industrial recipe)
- Two-phase: off-policy SFT cold-start → on-policy phase (student generates,
  teacher gives token-level top-K KL targets)
- NeMo-RL reference impl: `topk_logits_k: 64`, mixed forward/reverse KL
- Quality gain is large (NeMo table: SFT+OPD 47.71 vs SFT 24.58 on Qwen3-4B)
- Cost: needs generation in the loop → later phase after offline pipeline is fast

## Finding 5: Sequence/token tricks that multiply throughput
| Trick | Effect | Source |
|---|---|---|
| Early-Stopping Rollout (N≈100 tokens) | up to **24× wall-clock**, 4× memory ↓ | arXiv 2605.27028 |
| TIP (train only high-entropy tokens) | ~47% memory ↓ | arXiv 2604.14084 |
| seq 512 vs 2048 | logits mem ÷4, attention ÷16 | trivial math |
| ShortOPD JSD over top-100 + tail mass | robust target vs plain top-K | awesome-opd |

## Verdict for OUR rig (state-of-the-art adapted, not copied)
Phase A (now): offline top-K cache (v2 ✓) + **LoRA r=16** + seq 512 + chunked-KL
  port + fp16 SDPA. Expected: from >60s/step → **<2s/step** (30×+).
Phase B: add CompactifAI chunked-KL kernel (their code is pure Python, portable).
Phase C: on-policy phase w/ ESR N=100 + top-K 64 teacher scoring.

## Sources
- arxiv.org/abs/2306.13649 (GKD), arxiv.org/abs/2608.03796 (offline top-K + chunked KL),
  github.com/CompactifAI/Full-Chunked-KL-Loss, github.com/chrisliu298/awesome-on-policy-distillation,
  github.com/thinkwee/awesomeopd, unsloth.ai/docs (Qwen3 fp16-on-Turing), pypi flash-attn 1.0.8 (Turing OK),
  NeMo-RL discussion #1445 (topk_logits_k=64 reference), reddit r/LocalLLaMA Qwen3 LoRA findings

## MERGED: second research pass (deleg_9e77dc22) — deltas to apply
1. **Sparse KL needs logsumexp tail correction**: gathering student probs at teacher
   top-K indices alone ignores the mass the teacher puts outside K. Correct form:
   `KL += Σ_K p_T·(log p_T − log p_S_gathered)` PLUS per-token correction
   `log Z_S = logsumexp(student_logits)` so p_S is the TRUE softmax, not renorm-on-K.
   Our v3 currently renormalizes on K only → apply tail term in v4.
2. `attn_implementation="sdpa"` at model load — PyTorch ships mem-efficient attention
   for sm_75 out of the box; FA2 mainline dropped Turing (use flash-attention-turing
   fork only if needed).
3. `torch.compile(mode="max-autotune")` on the LoRA student: ~10–30% on small models.
4. RKL vs FKL: no speed difference; FKL default, RKL/JSD better for reasoning tasks.
5. Realistic combined expectation (subagent): 7–12× net vs naive (4min→~25s/step);
   our cache+LoRA+512 target remains <2s/step for tiny fixed corpus.
6. GKD Phase C via TRL `GKDConfig(lmbda≈0.25, s_alpha=0.7)` AFTER offline KD converges.
