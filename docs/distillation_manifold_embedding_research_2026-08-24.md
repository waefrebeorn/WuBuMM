# D1 Deep Research — Distillation as Pushed-Manifold Fit & Embedding-Space Replacement
## 25-Paper Kevin-Bacon Expansion — 2026-08-24

Framing question (user's hypothesis): **distillation is a pushed-manifold operation,
geometrically analogous to quantization-as-fitting, with a "fit function" purpose —
and the distilled student can serve as a complete embedding-space replacement.**
Verdict up front: **the literature strongly supports this framing.** Details below.

---

## PART 1 — THE MANIFOLD/GEOMETRY VIEW (theory wings)

### 1. KD as distribution fitting on a statistical manifold
- **Hinton et al. 2015** (arXiv:1503.02531) — origin: soft targets = dark knowledge;
  temperature T smooths the teacher's output manifold so the student can fit its curvature.
- **Information geometry**: FKL/RKL are Bregman divergences on the simplex; minimizing
  them = different Bregman projections of the student onto the teacher's distribution.
  - **Amari** — information geometry of regularized optimal transport;
    dual affine geometry of the softmax manifold (exp/exp⁻¹ coordinates).
  - **Bregman-Wasserstein divergence** (arXiv:2302.05833) — OT cost under Bregman
    cost lifts the same dualistic geometry to probability measures.
- **Wasserstein Distance Rivals KL for KD** (NeurIPS 2024, arXiv:2412.08139) —
  WD-based KD gives *geometric alignment* under sparse distributions and beats strong
  KL variants. **MCW-KD** (AAAI 2026) extends multi-cost Wasserstein KD for LLMs.
  → For our top-K sparse setting, WKD is a directly testable alternative loss.
- **KD²M: unifying framework for feature KD via distribution matching**
  (arXiv:2504.01757) — formalizes feature-KD as matching distributions in hidden space
  (incl. Bures/Wasserstein). This IS the pushed-manifold statement, formalized.

### 2. Quantization–distillation duality (the user's analogy is real)
- **Polino et al. 2018** (arXiv:1802.05668) — joint quantization + distillation:
  quantize weights to a *learned lattice*, use full-precision teacher as the target
  distribution. Quantization = fitting to a discrete lattice; distillation = fitting
  to the teacher's soft distribution. Same fit-function structure, different support.
- **PQK** (arXiv:2106.14681), **Prune-Quantize-Distill** (arXiv:2604.04988) — ordered
  pipeline: prune → quantize → distill-for-recovery. KD is the accuracy-recovery stage
  that re-fits the compressed model onto the teacher's manifold.
- **Beyond Output Matching: Preserving Internal Geometry in NVFP4 LLM Distillation**
  (arXiv:2606.05682) — **key paper for our hypothesis**: logit-level supervision alone
  lets the student find "shortcut" internal manifolds that project correctly onto logits
  but are geometrically degenerate. CKA-regularized QAD restores internal geometry AND
  improves reasoning accuracy. Uses **top-k=8192 renormalized teacher targets + CKA loss**
  — directly compatible with our offline top-K cache!
- **UniComp** (arXiv:2602.09130) — unified evaluation: pruning vs quantization vs
  distillation trade-off surfaces.

### 3. Representation geometry survival (embedding-replacement evidence)
- **CKA hidden-state matching** (Dasgupta & Cohn, ICLR 2025, github Sayan21/ICLR25-CKA)
  — dimension-free hidden alignment via √CKA loss; smaller-width students beat wider ones.
- **Flex-KD / Task-Tangent Geometry** (arXiv:2507.10155) — pick the task-relevant
  subspace of teacher hiddens via gradient contribution scores, align by correlation.
  Parameter-free, negligible overhead, +1–3% over logit-KD alone across tasks.
  → Best candidate addition to our trainer: last-layer correlation alignment on a
  d_S-sized subspace (0.6B d=1024 vs 8B d=4096).
- **Geometry-aware alignment** (arXiv:2509.25253) — dimension-mismatch feature KD.
- **Intrinsic dimension studies**: token embeddings live on low-ID manifolds
  (arXiv:2503.02142; NeurIPS 2025 local-ID of contextual LMs). The 0.6B's effective
  dimension may already cover most of the task-relevant ID — supports replacement.

### 4. Embedding-space replacement — precedent is industrial-strength
- **LEAF (MongoDB)** — distilled embedding students retain **up to 97% of teacher
  retrieval quality at 5–15× smaller / 7–24× faster**.
- **Sana (NVIDIA, arXiv:2410.10629)** — replaced T5-XXL text encoder with Gemma-2-2B
  decoder-only LLM: **comparable CLIP/FID at ~6× lower latency** in image generation.
  Also HF daily-papers note a **DT5-0.2B distilled text encoder** swap. This is exactly
  our planned cond-encoder swap, proven in production-grade image gen.
- **Matryoshka embeddings** (arXiv:2205.13147 + sbert docs) — nested truncation-friendly
  embedding training; suggests we could train our student's hidden states to be useful
  at multiple truncation widths for cheap conditioning variants.
- **MiniMax Music3 itself** (official blog/GitHub): conditions a 2.4B flow-matching
  module on fused final-layer hidden states of an 8B Global LLM + **0.6B Local LLM** —
  i.e., the architecture ALREADY trusts a 0.6B's hidden states as conditioning signal.
  Our swap thesis: replace 8B-global-hiddens with distilled-0.6B-hiddens behind the
  existing condition encoder, gated by cosine parity.

---

## PART 2 — QUALITY-MAXIMIZING TECHNIQUES (practice wings)

### 5. Divergence choice (measured, not folklore)
- **Rethinking Temperature in LLM Distillation** (arXiv:2606.00306): temperature helps
  FKL most (+5.8 pts); DRKL and AB strong without temp; AKL weakest. RKL≈FKL quality.
- **Survey arXiv:2604.00626** + Thinking Machines blog: reverse KL is mode-seeking,
  "unhackable", best for behavior cloning; JSD stable middle ground.
- **AdaKD** (AAAI 2026, arXiv:2510.11615): per-token adaptive temperature — low T for
  hard tokens (error correction), high T for easy tokens. Plug-and-play.
- **WKD** (see #1) — geometric alternative worth an ablation arm.

### 6. Scaling laws & data strategy
- **Distillation Scaling Laws** (Apple, ICML 2025, arXiv:2502.08606): performance is
  predictable from compute split student/teacher; with an existing teacher, distillation
  beats supervised learning for small students. Our case (teacher exists, tiny student)
  is the sweet spot.
- **Task-specific scaling** (arXiv:2606.24747): student capacity is the binding
  constraint, not teacher size; compression ratio scales predictably.
- **Strong Teacher Not Needed?** (arXiv:2605.23857): overly strong teachers saturate or
  REVERSE gains; mixing LM loss + KL matters. → Our 8B→0.6B gap (~13×) is large; consider
  intermediate 1.7B teacher stage or stronger CE weight.
- **Data Repetition Beats Data Scaling** (arXiv:2602.11149): multi-epoch on small data
  beats unique-sample scaling at fixed budget — validates our fixed-corpus approach;
  also flags catastrophic-forgetting risk → keep CE anchor term.

### 7. Token weighting & curriculum
- **TIP** (arXiv:2604.14084): train only high-entropy tokens — ~47% memory saved, quality kept.
- **FiRe-OPD** (arXiv:2606.02684): soft reweighting w=(1+α·c_T)(1+β·c_S) — teacher
  confidence × student confusion.
- **Curriculum distillation** (CL-CoT, ACM 2025): easy→hard ordering adds +3.9% over
  baseline distillation.
- **Early-Stopping Rollout** (arXiv:2605.27028): OPD-only, but prefix-supervision insight
  applies to where the learnable signal lives (first ~100 tokens).

### 8. Initialization & optimization
- **Layer-map init from teacher** (arXiv:2104.11928 lineage; LayerConcat NeurIPS 2025):
  initialize student layers from teacher subsets → better convergence AND final quality.
  Qwen3-0.6B (28L, d=1024) from Qwen3-8B (36L, d=4096): copy norm/embedding-compatible
  pieces or use learned projection init.
- **EMA / mean teacher** (classic + arXiv:2510.03606): EMA of student weights as eval
  checkpoint — nearly free quality gain.
- **K=100 is standard** (NeMo-Aligner uses K=100, λ=0.1; arXiv:2608.03796 K=100) — our
  choice validated; tail correction (logsumexp) still recommended (v4 item).

### 9. On-policy phase (Qwen3's own recipe — the ceiling raiser)
- **Qwen3 Technical Report** (arXiv:2505.09388): all Qwen3 small models ARE strong-to-weak
  distillations of 32B/235B; two-phase off-policy → on-policy; OPD ≈ RL quality at ~1/10 cost.
- **GKD** (arXiv:2306.13649) via TRL `GKDTrainer` (`lmbda`, `s_alpha` skewed KL).
- **DistillSpec** (arXiv:2310.08461)/AdaSPEC: distill draft models specifically for
  speculative decoding acceptance — a SECOND use of our student (free speedup for any
  future 8B inference).

---

## PART 3 — QUALITY LADDER FOR OUR PIPELINE (ranked by expected gain)

| Rank | Technique | Cost | Expected gain | Source |
|---|---|---|---|---|
| 1 | **CKA/Flex-KD last-layer feature term** on top of logit KD | low (one extra loss on cached hiddens) | prevents shortcut manifolds; +1–3pt downstream | 2606.05682, 2507.10155 |
| 2 | **Logsumexp tail correction** in sparse KL | trivial | unbiased target; fixes current v3 bias | 2608.03796 |
| 3 | **Real corpus** (wikitext/C4 slice) instead of toy repeats | one cache rebuild | biggest single quality lever (data >> tricks) | 2502.08606, 2602.11149 |
| 4 | **Multi-epoch w/ CE anchor + EMA checkpoint** | free-ish | repetition advantage + stability | 2602.11149, 2510.03606 |
| 5 | **AdaKD token-adaptive temperature** | low | plug-and-play gains | AAAI 2026 |
| 6 | **Intermediate 1.7B teacher stage** | medium (extra cache run) | closes 13× gap; avoids too-strong-teacher reversal | 2605.23857 |
| 7 | **On-policy GKD phase** after offline convergence | high (generation loop) | largest ceiling per Qwen3 report | 2505.09388, 2306.13649 |
| 8 | **WKD arm** (Wasserstein on top-K support) | low-medium | geometric alignment ablation | 2412.08139 |

## PART 4 — EMBEDDING REPLACEMENT PLAN (cond-encoder swap)
1. Finish v3 LoRA distill (running, loss 28.9→2.5@40).
2. Extract LAST-hidden states of distilled student vs 8B teacher on held-out
   captions/lyrics; compute **linear-probe + CKA + cosine-parity gates**.
3. If CKA ≥ ~0.85 on task-relevant subspace (Flex-KD criterion), train thin projection
   (1024→4096 or straight into cond-enc dims) on paired hiddens.
4. Swap into WuBuMM pipeline behind existing `wubumm_cond_enc`; A/B audio quality +
   parity gate like A1. Sana proves the pattern; MiniMax's own 0.6B Local LLM proves
   0.6B-scale hiddens carry conditioning signal.

## PART 5 — WING A/B/C DELTAS (subagent fan-out, 2026-08-24, full reports in docs/wingA|B|C_*.md)

### Wing B — quality deltas (ranked)
1. **Switch FKL → skewed KL (SKD), α≈0.1**: `L = KL(pT ∥ 0.1·pT + 0.9·pS)` — best-in-class
   vs JSD/RKL/AKL (DistiLLM; surveys 2604.00626, 2604.00223). Highest ROI, trivial change.
2. Keep K=100 + tail-mass correction (logsumexp or TAD separate-tail-coefficient).
3. **TIP taxonomy reweighting**: weight by soft-OR(student entropy, T-S KL) — catches
   "overconfident & wrong" quadrant; 20–50% token retention matches all-token training.
4. Token-adaptive temperature (AdaKD); cheap fallback anneal T 4→2.
5. Data curriculum: quality/diversity > quantity; repetition beats scaling (2602.11149).
6. OPRD hidden alignment: do LAST, after 1–4.

### Wing C — embedding-replacement verdict: CONDITIONALLY VIABLE
- **Geometry survives, coordinates don't** → raw cosine-parity gates WILL FAIL even for
  a good student (basis rotation). Replace gates with:
  - linear CKA ≥ ~0.95 per layer
  - probing-transfer parity (train probe on teacher, test on student)
  - NN-overlap / recall@k on retrieval
  - end-to-end FAD / clap-score delta on audio output
- Precedents: PixArt-Σ & Sana swapped T5-XXL→~20× smaller encoder with learned
  projection adapter; AudioLDM2 uses Flan-T5 hiddens for audio cross-attn conditioning.
- Logit-only KD leaves representation gaps (2511.14981) → we NEED a representation-side
  loss term since our student feeds a different consumer than the teacher.
- Manifold capacity fine: intrinsic dim scales with data/task, not width; degradation
  concentrates on long-tail/compositional prompts → keep hybrid fallback for flagged inputs.

### Wing A — theory refinements
- Forward KL = **Bregman m-projection** onto teacher simplex; offline top-K = *truncated*
  projection discarding tail geometry — exactly what feature-side losses restore.
- arXiv:2509.25253 proves MSE AND CKA feature losses can both fail to capture structure;
  **Procrustes/Gram-matrix Frobenius losses work (+2pp)** → preferred feature-loss form.
- OT/Wasserstein methods matter mainly cross-tokenizer/multi-teacher → LOW priority
  for our same-vocab case (skip WKD arm unless ablation budget allows).
- "Polynomial/Polidoro" was a mis-citation; nearest verified: EMNLP 2022 quantized-KD.

### v4 build order (merged from all wings + my pass)
1. SKD skewed-FKL α=0.1 in chunked loss
2. logsumexp tail term
3. Gram/Procrustes last-layer feature loss vs cached teacher hiddens (requires extending
   cache to store final hidden states, not just top-K logits)
4. TIP token weighting
5. EMA checkpoint + multi-epoch w/ CE anchor
6. Then: CKA/probing gate harness for the cond-encoder swap; GKD phase last
