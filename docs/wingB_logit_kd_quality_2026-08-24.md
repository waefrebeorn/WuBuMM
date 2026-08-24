# Wing B: Quality-Maximizing Techniques for Logit KD (Qwen3-8B → Qwen3-0.6B, offline top-K(100) FKL, LoRA r16)

Ranked by expected quality delta per implementation cost. Current baseline: loss 28.9→3.5 @30 steps.

## 1. Switch FKL → skewed KL (SKD/SKL, α≈0.1) or AKL  [HIGH impact, trivial cost]
- Standard FKL is dominated by teacher modes; on student-near-zero probs it has zero-division instability. Skewed forward KL replaces the target with mixture p̃ = α·pT + (1−α)·pS (α≈0.1), guaranteeing bounded density ratios and better convergence.
- Ko et al. 2024 "DistiLLM" (ICML 2024): SKL + complementary SRKL beats FKL/RKL/JSD consistently. Confirmed as best-in-class in the OPD survey (arXiv:2604.00626 §2.5/§4.1) and DRKL comparison table (arXiv:2604.00223), which benchmarks SFKL/SRKL vs AKL (Wu et al. 2025) vs α-β divergence vs GJS — skewed variants remain at/near top.
- Config: L = D_KL(pT ∥ 0.1·pT + 0.9·pS). Optionally add λ·SRKL term. Expected: faster convergence + measurably higher downstream scores than plain FKL (DistiLLM reports consistent wins across sizes).
- If you want zero new math: AKL (adaptive per-token choice of FKL vs RKL based on gap size) is a drop-in alternative with similar gains.

## 2. Top-K=100 → keep K small but add tail-mass correction / TAD decoupling  [MED-HIGH]
- TAD (Dasgupta, Baldwin, Cohn; OpenReview EYflZV1caL): KL is dominated by teacher's top modes; decouple top-K from tail with a tail-aware divergence that upweights the tail at same computational profile. Competitive in pretraining + SFT distillation of Qwen/Llama decoder models.
- Practical recipe for your setup:
  - K=100 is fine for mass capture (~99%+ at T>1); raising to 256–512 mostly adds compute, marginal gain for 0.6B student.
  - Add a log-sum-exp tail term: loss += −Σ_{i>K} pT_i · log(pS_tail_mass) where pS_tail_mass = softmax over remaining vocab (or use full-vocab logsumexp of student logits minus top-K contribution). This prevents the student from dumping probability into unseen tokens.
  - Or implement TAD directly: separate coefficient for tail-KL so tail isn't drowned by head modes.
- Also relevant: Tail-Aware Top-k On-Policy Distillation (arXiv:2608.14728) — redistributes mass within top-k while leaving tail logits untouched.

## 3. Token reweighting (works even offline)  [MED-HIGH]
- TIP taxonomy (arXiv:2604.14084): informative tokens = (a) high student entropy, (b) low entropy + high teacher-student divergence ("overconfident & wrong" = densest corrective signal). Entropy-only selection at 50% retention matches all-token training; adding the divergence axis beats entropy-only on MATH-500/AIME. Validated specifically on Qwen3 pairs.
- Offline adaptation: weight each token's KD loss by w_t = softOR(H(student_t), KL(T∥S)_t); skip Q4 tokens (both low). ~Free — you already compute both quantities.
- FiRe-OPD (arXiv:2606.02684): filter low-quality trajectories first, then soft reweight w=(1+a·c_T)(1+b·c_S) within retained data (c_T = teacher confidence proxy, c_S = student confidence). Replaces hard token cutoffs; smoother gradients. For offline: filter samples by mean teacher NLL / quality score, then apply the product reweighting (a,b ≈ 0.5–1.0 starting point).

## 4. Temperature: token-adaptive > global annealing  [MEDIUM]
- Global temp annealing (Annealing-KD lineage) helps but modestly. Better: LLM-Oriented Token-Adaptive KD (AAAI/arXiv:2510.11615): LOW temperature for hard tokens (sharper, error-correction signal), HIGH temperature for easy tokens (softer dark knowledge). Token-level T via teacher-student gap or entropy.
- Cheap approximation: fixed T=2 is standard; try T∈{1.5, 2, 4} sweep — at 0.6B, T too high blurs the small number of modes the student can represent. A simple schedule T: 4→2 over training is a safe middle ground if per-token adaptivity is too much plumbing.

## 5. Data: quality/diversity >> quantity; multi-epoch OK at this scale  [MEDIUM-HIGH]
- Distillation scaling law literature (Apple 2025 "Distillation Scaling Laws", arXiv:2503.xxxx + "Pre-training under infinite compute" arXiv:2509.14786 / ICLR 2026): distillation is strongly data-efficient; students extract more per-token than pretraining. For a 0.6B student, tens-to-low-hundreds of millions of teacher-scored tokens typically suffice before returns flatten; capacity ceiling (~bits/param) dominates beyond that.
- Alpaca-style generic corpora underperform curated/high-quality corpora (OpenHermes/Magpie/Tulu-style, plus your target domain). For Qwen3-0.6B from 8B: prioritize domain-matched (reasoning/math/code if that's the goal) high-quality text.
- Multi-epoch: at 0.6B scale 2–4 epochs on a high-quality corpus generally beats single epoch on 2–4x more mixed data; watch for overfit past ~4 epochs. Mixing ~10–20% real pretraining data with teacher data guards against distribution collapse (1:1 to 4:1 teacher:real mixes both work in the infinite-compute paper).

## 6. Hidden-state / layer-wise distillation (OPRD-style)  [LOW-MEDIUM at 0.6B — do last]
- OPRD (arXiv:2606.06021): aligning intermediate hidden states gives denser, lower-variance signal, raises top-k agreement with teacher. BUT: designed for same/similar architecture (self-distillation case is strongest); cross-size 8B→0.6B needs projection heads (36 layers → 28 layers mapping) and adds memory + tuning surface.
- Cost/benefit: only worth trying after items 1–4 are dialed in. Start with last-layer cosine alignment loss λ≈0.1–0.5 on a learned linear projection; expected incremental gains are real but smaller than divergence/token-weighting fixes.

## Recommended config (ranked rollout order)
1. SKD skew α=0.1 replacing plain FKL (optionally +0.3·SRKL)
2. Add tail-mass/logsumexp correction or TAD tail-aware term on top of top-K(100)
3. Soft-OR token weights from (student entropy, T-S KL) — downweight Q4 tokens
4. Temp: per-token adaptive, else anneal T 4→2
5. Corpus: curate to high-quality/domain-matched; 2–3 epochs; mix 15% raw pretraining text
6. Optional: OPRD last-layer alignment with projection head

## Key sources
- DistiLLM / skewed KL: Ko et al., ICML 2024; survey arXiv:2604.00626
- DRKL benchmark incl. AKL, α-β, GJS: arXiv:2604.00223
- TAD: OpenReview EYflZV1caL (ICLR 2026 sub); Tail-Aware Top-k OPD: arXiv:2608.14728
- TIP: arXiv:2604.14084 (Qwen3-validated); FiRe-OPD: arXiv:2606.02684
- Token-adaptive temperature: arXiv:2510.11615 (AAAI)
- Distillation data scaling: arXiv:2509.14786 (Pre-training under infinite compute, ICLR 2026); Apple Distillation Scaling Laws (2025)
- OPRD: arXiv:2606.06021 (code: github.com/ShenzhiYang2000/OPRD)
