# Wing C — Distilled 0.6B Student as Complete Embedding-Space Replacement
*WuBuMM D1 deep research fan-out · Aug 2026*

## Hypothesis under test
A distilled ~0.6B student's hidden states can replace the 8B teacher's hidden states as conditioning inputs to the Music3/H3 cond-encoder, gated by cosine-parity checks.

## 1) How much teacher representation geometry survives distillation

- **CKA-based hidden-state matching (Dasgupta & Cohn, ICLR 2025, "Improving LM Distillation through Hidden State Matching")** — the most directly relevant paper. Replaces cosine/MSE hidden-state losses with a CKA (HSIC) loss, which is dimension-agnostic, so students *narrower than the teacher* can be distilled. CKA loss gives +0.5–1.9 BLEU over KD-without-hidden-loss and beats linear-projection matching at every student size tested; students as small as 22–41M params match DistilBERT-class students. Key claim: good CKA-hidden-state distillation "can eliminate the need to retain the teacher's encoder" — i.e., the geometry (not raw vectors) is what transfers, and it transfers well enough for replacement. https://openreview.net/pdf?id=IcVSKhVpKu
- **Geometry-aware representational distillation (arXiv 2509.25253)** — explicitly frames KD as aligning representation geometry rather than outputs. Supports the view that relational/kernel structure survives compression better than pointwise values.
- **Rethinking CKA in KD (IJCAI 2024)** — CKA-guided layer/feature selection improves small-student fidelity; confirms intermediate-layer alignment is the lever that matters at high compression.
- **Similarity-preserving KD (Tung & Mori, ICCV 2019)** and **Relational KD (Park et al., CVPR 2019)** — classical evidence: matching pairwise similarity/relational structure of representations preserves downstream behavior even when absolute embeddings diverge.

**Takeaway:** what survives distillation is *representational geometry* (kernel/similarity structure), not the literal embedding coordinates. A distilled student is a re-parameterization of the teacher manifold — same topology, different basis.

## 2) Embedding-model distillation results (retrieval retention)

- **BGE/GTE/E5 small models**: bge-small-en-v1.5 (33M) reaches ~51.65 BEIR nDCG@10 vs bge-large ~53–54 — i.e., a ~40× smaller student retains ~95%+ of retrieval quality (LEAF distillation writeup, MongoDB engineering blog). gte-small (33M) hits 63.22 MTEB vs gte-large ~63.5+. These students are trained *from scratch* with contrastive distillation, showing the manifold's retrieval-relevant structure fits in tiny spaces.
- **Score-only distillation for compact dense retrieval (arXiv 2607.11465)** — recovers up to 50% of base→teacher gap with a 0.6B student; notably score/behavior-level objectives alone leave representation-level gaps.
- **Geometric KD for IR (Kim et al., OpenReview)** — aligning the embedding *space itself* (not just scores) outperforms score-matching for retrieval transfer.
- **bge-m3 layer-pruning/distillation experiments** (Medium/AltAI): dropping to 4–8 layers retains most embedding utility but degrades hardest multilingual tasks — degradation is task-tail-dependent, not uniform.

**Takeaway:** retrieval metrics are remarkably compressible; but score-parity does not imply vector parity. For our use case (cond-encoder input, not retrieval), we need vector-space parity, which requires explicit feature/CKA distillation, not just KL-on-logits.

## 3) Small LM hidden states as generative-model conditioning — direct precedent

This is where the swap has the strongest precedent:

- **PixArt-Σ / Sana lineage — "Scaling Down Text Encoders of Text-to-Image Diffusion Models" (Cheng et al., CVPR 2025, arXiv 2503.19897)**: distills T5-XXL (4.7B) into T5-base (~250M, ~20× smaller) *and retrains/fine-tunes the diffusion model on the new encoder*. Result: image quality comparable to T5-XXL conditioning; modest CLIP-score/FID drop; complex-prompt compositionality suffers most. Critical caveat from the paper: the swap works because the generator is adapted to the new conditioning space — a cold-swap without adaptation does not hold.
- **Imagen / AudioLDM2**: Flan-T5 (~250M–780M) hidden states already serve as cross-attention conditioning for SOTA audio generation; AudioLDM2 projects CLAP+Flan-T5 through a GPT2 that unifies embedding spaces. Precedent that mid-size LM hiddens carry enough semantics for high-fidelity audio conditioning.
- **Neodragon (mobile video DiT)**: uses text-encoder distillation (XXL → Base) plus an asymmetric adapter to preserve semantic alignment — again, adapters ease the swap.

**Takeaway:** the field routinely swaps large encoders for ~20× smaller distilled ones in exactly our architecture class (frozen LM → cond encoder → cross-attention generator), but always with either (a) generator fine-tuning or (b) a learned projection adapter between student hiddens and the original cond-encoder input space.

## 4) Fit-function framing: logit-fit vs representation-fit vs behavior-fit

- Beyer et al. 2022 ("patient and consistent teacher") formalized KD as *function approximation*: the student should fit the teacher's mapping f(x)→y, not merely its argmax. Under this framing, hidden-state matching = fitting the teacher's internal function; logit KD = fitting only its final readout.
- **"Logit-Based Losses Limit the Effectiveness of Feature Knowledge Distillation" (arXiv 2511.14981)** — shows logit-only losses actively constrain feature-space convergence; feature/representation fit needs its own objective.
- Hinton-style KL distillation ≈ behavior-fit; FitNets/RKD/SP/CRD ≈ representation-fit; GKD/on-policy distillation (Agarwal et al.) ≈ behavior-fit under student distribution.
- Downstream consequence hierarchy observed across these studies: **representation-fit transfers better to off-task/off-distribution uses** (retrieval, probing, conditioning) while logit-fit suffices only when the student is consumed identically to the teacher (same classifier/generator head).

**Implication for WuBuMM:** since our student's hiddens feed a *different consumer* than the teacher's (our cond-encoder), we need representation-fit training (hidden-state + CKA loss), not logit KD.

## 5) Manifold capacity: intrinsic dimension of 0.6B vs 8B hiddens

- **Measuring Intrinsic Dimension of Token Embeddings (arXiv 2503.02142)** and **Local Intrinsic Dimensions of Contextual LMs (Ruppik et al., NeurIPS 2025)**: contextual LM representations live on low-dimensional manifolds; LID varies by region/input complexity, typically tens-to-hundreds regardless of parameter count.
- **Janapati et al., RepL4NLP 2025**: intrinsic dimension is largely set by data/task complexity, not model width — bigger models add precision/redundancy, not new dimensions.
- Practical reading: an 8B model's hidden dim (e.g., 4096–8192) is massively over-parameterized relative to the effective ID (commonly O(100–1000) for natural text regions). A 0.6B student (d≈1024) plausibly spans the *same* effective manifold; the risk is not dimension but *tail coverage*: rare/long-tail concepts where the teacher's larger capacity expresses finer distinctions (consistent with bge-m3 pruning results and PixArt-Σ complex-prompt degradation).

## Verdict

**Conditionally viable — yes, but not as a cold drop-in.** Evidence supports swapping 8B teacher hiddens for distilled-0.6B hiddens in the Music3/H3 cond-encoder path, subject to three conditions:

1. **Distill with representation-fit objectives**, not logit KD alone: hidden-state MSE/cosine + CKA loss (Dasgupta & Cohn ICLR 2025 recipe) so the student inherits teacher kernel geometry.
2. **Adapt the interface, don't assume vector identity**: insert a learned projection (or thin MLP adapter) from student hiddens → cond-encoder input space, OR fine-tune the cond-encoder (+ optionally early generator layers) on student features. Every successful precedent (PixArt-Σ, Sana, Neodragon, AudioLDM2-style pipelines) does one of these.
3. **Gate on the right metrics.** Raw cosine parity per-vector will fail even for a good student (basis rotation); gate instead on:
   - Linear CKA ≥ ~0.95 per layer on held-out probe sets;
   - Probing-parity: linear probes trained on teacher hiddens must transfer to student hiddens within a small accuracy delta;
   - Retrieval-style parity: nearest-neighbor overlap / recall@k of student vs teacher embedding spaces;
   - End-to-end: generated-audio quality delta (FAD/clap-score) with student vs teacher conditioning.

Expected outcome per literature: near-parity on common/head prompts and retrieval-style semantics; measurable degradation concentrated in long-tail compositional prompts — budget for a hybrid fallback (student default, teacher for flagged low-confidence inputs).

### Key citations
- Dasgupta & Cohn, *Improving Language Model Distillation through Hidden State Matching*, ICLR 2025 — openreview.net/pdf?id=IcVSKhVpKu
- Cheng et al., *Scaling Down Text Encoders of Text-to-Image Diffusion Models*, CVPR 2025 — arxiv.org/abs/2503.19897
- *Knowledge Distillation through Geometry-Aware Representational Alignment* — arxiv.org/html/2509.25253v1
- *Score-Only Distillation for Compact Dense Retrieval* — arxiv.org/html/2607.11465v1
- Kim et al., *A Geometric Knowledge Distillation for Information Retrieval* — openreview.net/forum?id=-aEuKX6zQKmr
- *Logit-Based Losses Limit Feature KD* — arxiv.org/html/2511.14981v1
- Ruppik et al., *Local Intrinsic Dimensions of Contextual Language Models*, NeurIPS 2025
- *Measuring Intrinsic Dimension of Token Embeddings* — arxiv.org/html/2503.02142v1
- Beyer et al., *Knowledge Distillation: A Good Teacher Is Patient and Consistent*, CVPR 2022
- LEAF embedding distillation benchmarks — mongodb.com engineering blog
