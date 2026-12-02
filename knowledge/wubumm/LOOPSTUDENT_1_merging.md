# LOOPSTUDENT 1 — merging or fusing adjacent transformer blocks to cut the unique-block count

Scope: can a pretrained 50-block checkpoint be collapsed to 4–8 unique blocks by *merging* adjacent
blocks, looped 12×/6×, with no retraining? Engine facts used: H=5376, IH=7168, FD=14336, 50 blocks,
385 MB INT8 per block (19.5 GB checkpoint), 23,423 ms per 448×256 step, 7 weight GEMMs 8.63 s at
4.06 of 11.15 TFLOP/s, transfers 1.55 s, INT8 dequant 0.88 s, LRU block cache 0.0 % (reuse distance
50), RTX 2080 SUPER 8 GB. Block layout per `2026-12-01-h3-engine-fidelity-gaps.md`: AdaLN params
`(shift, scale, gate) × (attn, mlp)` per block, slot `t_idx*3 + tag`, `adaln_proj expand_ratio=6`,
and 2.98 GB of non-block tensors (embeddings, refiner, final layer, AdaLN curve table) stay resident.
We own the released checkpoint only — no retraining, no distillation run on this box.

Evidence tags, used on every claim:

| Tag | Meaning |
|---|---|
| `POST-HOC` | Frozen weights, inference-time only, no training anywhere. Directly applicable to us. |
| `HEALED` | Result exists only after a fine-tune/distillation pass we cannot run on 8 GB. |
| `TRAINED` | The compression was part of training or a KD campaign by design. |
| `DERIVED` | Arithmetic on our own measured numbers. |
| `UNVERIFIED` | Claim I could not confirm from a primary source in this pass. |

**Bottom line before the evidence.**

1. Whole-block weight averaging is documented, at LLM scale, and it is documented to be *no better
   than deleting the block* — the authors say so in one sentence (Hop 1, Hop 5).
2. Every merging method with a good headline number is either sub-layer (FF-only) or gated by a
   calibration search plus LoRA healing. None is a blind average of whole blocks (Hop 1, Hop 2).
3. Diffusion block removal has never been published at acceptable quality without distillation. The
   measured zero-retrain penalty is +10.5 FID, the retrained penalty +2.7 FID (Hop 3).
4. Video DiT depth reduction tops out at 8 of 28 blocks with KD, or 50 % of parameters with a full
   distillation pipeline. No video-DiT paper loops a 4–8 block set (Hop 4).
5. The plan's ratio (50 → 4–8, i.e. 84–92 % depth cut) is 2–3× beyond the best documented depth
   compression at any granularity and is `UNVERIFIED` for this checkpoint. It is testable cheaply —
   but as a cosine-similarity and FID measurement, not as an argument.

**Residency arithmetic the plan must not skip (`DERIVED`).** f16 block = 770 MB (385 MB INT8 × 2).
Resident non-block set at f16 ≈ 1.49 GB (half of the measured 2.98 GB fp32). Then 4 blocks = 3.08 +
1.49 = 4.57 GB; 5 blocks = 5.34 GB; 6 blocks = 6.11 GB; 8 blocks = 6.16 + 1.49 = 7.65 GB. On an
8 GB card also hosting the desktop and a Vulkan driver, 8 blocks leaves no room for 448×256
activations, staging buffers or the KV/attention workspace. The real f16 ceiling is **4–6 unique
blocks**, not 8 — the plan's upper bound is already infeasible before any quality question is asked.

---

## Hop 1: Does post-hoc weight averaging of adjacent blocks preserve the function, and where is it documented to work or to fail?

LOCATE: Calvo González, Paliotta, Pagliardini, Jaggi, Fleuret, "Leveraging the true depth of LLMs", arXiv:2502.02790 (Feb 2025), Fig. 3 panel (c), https://arxiv.org/html/2502.02790v1 — merging contiguous layers of a frozen LLM is reported to be **worth nothing over pruning**: "In (c) we merge contiguous layers. The results with merging are near identical to those for pruning. This reveals there is no advantage in merging layers, most likely a result of averaging matrices not originating from the same initial values." The same figure reports the useful post-hoc transform: shuffling layers 15–25 raises perplexity only to 9.1, running blocks 17–27 in parallel raises it to 9.3, and pairing layers 4–29 in parallel (depth 32 → 19) holds perplexity at 9.1 with 95–99 % accuracy retention and 1.20× tokens/s, no retraining. `POST-HOC`.

LOCATE: LaCo, Yang, Cao, Zhao, EMNLP 2024 Findings, https://arxiv.org/html/2402.11187v1 — the strongest "merge a block into its neighbour" result, and note it is **not an average**: θ*_l = θ_l + Σ_{k=1..m}(θ_{l+k} − θ_l), i.e. a difference-preserving collapse onto an anchor layer, accepted only if output cosine similarity on a few-shot calibration set exceeds threshold T, with a minimum spacing I between merges. Reported: "maintains an average task performance of over 80 % at pruning ratios of 25–30 %" on OpenCompass benchmarks across 4 LLMs.

AGAINST: the mechanism is precondition-mismatched, not tunable. Averaging works when the two parameter vectors are two points on one loss surface's connected basin — model soups' own framing is "fine-tuned models often appear to lie in a single low error basin" (Wortsman et al., ICML 2022, arXiv:2203.05482) and mode connectivity requires a shared training trajectory (Frankle et al., ICML 2020, arXiv:1912.05671). Block 7 and block 8 of a 50-block DiT are not two runs from one init; they are consecutive *stages* of one run, deliberately differentiated. Calvo's own diagnosis of the failure is exactly this: "averaging matrices not originating from the same initial values." LaCo's positive result does not rescue the plan either: it collapses 25–30 %, and its own numbers (Hop 5) put it *behind* plain deletion of the same 24.7 % of parameters.

FOR: adjacent merging does work when the merge unit is a *sublayer*, not a block, and when pairing is chosen by measured activation similarity. "Merging Feed-Forward Sublayers for Compressed Transformers", arXiv:2501.06126: "we demonstrate performance comparable to the original models while combining more than a third of model feed-forward sublayers, and demonstrate improved performance over a strong layer-pruning baseline… we can remove over 21 % of total parameters from a Vision Transformer, while maintaining 99 % of its original performance", and "some groups of feed-forward sublayers exhibit high activation similarity, which may explain their surprising mergeability." LaCo's own similarity-gated form is the same idea: merge only where measured similarity is high, walk away elsewhere. `POST-HOC`, up to ~33 % of FF sublayers.

DECIDE: **VERIFIED-NEGATIVE at block granularity, VERIFIED-POSITIVE at sub-layer granularity** — whole-block averaging is documented at ≤30 % and documented to be no better than deletion; the only documented wins merge FF sublayers where activation similarity is measured, which caps at ~1/3 of sublayers, not 92 %.

RULE: In the C11 loader, a merge is only legal as an explicit per-tensor policy table in the checkpoint header — `POLICY_MEAN`, `POLICY_DELTA_SUM` (LaCo form), `POLICY_KEEP` — never a global "average N blocks" flag; and no merge may be committed until a Vulkan compute pass has measured per-layer cosine similarity of block input vs output over ≥64 calibration latents and written the scores into the manifest. Dequantize INT8 → f32 with per-channel scales, merge in f32, requantize with freshly computed per-channel scales, and keep the f32 merge map on disk so the reverse transform exists. Averaging INT8 bytes and per-tensor scales together is a separate, silent corruption on top of the modelling question.

---

## Hop 2: Do the single-model merging methods (task arithmetic, TIES, model soups, SLERP) transfer to fusing two blocks *inside* one model?

LOCATE: Ilharco et al., "Editing Models with Task Arithmetic", arXiv:2212.04089 — a task vector is defined as τ = θ_finetuned − θ_pretrained, and arithmetic is performed on τ: negation, addition, analogies. Reported: "Compared to the pre-trained model, task vectors improve accuracy by 3.4 percentage points on average" when added, on an 8-task image classification suite with CLIP. TIES-Merging (Yadav et al., NeurIPS 2023, arXiv:2306.01708) adds trim (zero the small deltas), elect sign (majority sign per parameter), and merge only sign-agreeing entries; it "outperforms several existing methods in diverse settings" across T5 and Llama-2 chat, but the abstract gives no margin and I did not verify the per-task deltas in this pass — `UNVERIFIED` on the exact gain. Model soups (Wortsman et al., ICML 2022): averaging hyperparameter-sweep fine-tunes of one init, ViT-G reaching "90.94 % top-1 accuracy on ImageNet", a then-SOTA. SLERP is quaternion spherical interpolation (Shoemake 1985) applied pairwise in tools like mergekit; I found **no peer-reviewed evaluation of SLERP for transformer block fusion** — `UNVERIFIED`, treat as folklore with a 2-model limit.

LOCATE (the within-model case that actually exists): MKA, "Pruning via Merging: Compressing LLMs via Manifold Alignment Based Layer Merging", EMNLP 2024 main, arXiv:2406.16330 — merges *similar layers of one model* using manifold-learned activations + Normalized Pairwise Information Bottleneck similarity, no retraining; "on the MMLU dataset using the Llama3-8B model, MKA achieves a compression ratio of 43.75 % with a minimal performance decrease of only 2.82 %." `POST-HOC`.

AGAINST: these operators are defined against a *base + delta* pair, and adjacent blocks have no such pair. Task arithmetic needs a fine-tuned model and its pretrain parent; soups need several runs from one init; TIES' first step — trim deltas that are small — is actively wrong here, because the difference between block 7 and block 8 *is* small and *is* the signal; trimming it deletes the block's specialisation and leaves you with a plain copy, i.e. deletion with extra steps. ZipIt! (arXiv:2305.03053) is the strongest "merge without retraining" system and it needs permutation matching plus feature-space "zipping" to get "20–60 % improvement over prior work" on disjoint-task models — a merge of *different* models, which is the opposite geometry from merging *consecutive stages* of one model. And a decisive structural point: none of these methods reduces depth. Soups, TIES and task arithmetic all return a model with the same layer count; they buy multi-task capability, not residency. They are not a tool for the problem we have.

FOR: MKA is proof that within-model layer merging without retraining can hit 43.75 % compression at −2.82 % MMLU, which is the best `POST-HOC` depth number in this document. Its cost is a search: manifold embedding of activations, an NPIB similarity matrix, greedy pair selection — a calibration pipeline, not a weight average, and 43.75 % is still half of what the plan needs. FCM ("Beyond Adjacent Layers", arXiv:2610.15159) sharpens the same lesson with a measurement that matters for us: across 13 LLMs from 6 families, "non-adjacent layers turn out to have 3.6–15.9× more high-similarity pairs than adjacent ones", and at 2× compression it beats the three adjacent-pair methods (FlattenGPT, SWM — which "consolidates consecutive layers via parameter averaging" — and DeltaLLM) on 10 of 13 models, with LoRA recovery. Adjacency is the *worst* prior for choosing what to merge.

DECIDE: **CLOSED for task arithmetic / TIES / soups / SLERP as block-fusion tools** (they need a base–delta pair, they do not reduce depth, and TIES' trim step destroys exactly the signal a block merge needs); **IN-FLIGHT for MKA-style similarity search** (43.75 % `POST-HOC` at −2.82 % MMLU, needs a calibration harness we can build, still short of 84–92 %).

RULE: Keep TIES/task-arithmetic/SLERP out of the loader entirely — do not implement `slurp`-style merge presets behind a flag, because a "merge two blocks" preset that silently trims small deltas is indistinguishable at runtime from a block delete and will be reported as success. If any fusion ships, it ships as a search artifact: an offline tool emits a merge map (source block ids → target, per-tensor weights), the C11 engine only *consumes* that map, and the map is a versioned binary blob so a golden-fingerprint test can prove two runs merged identically.

---

## Hop 3: What do block pruning / block removal papers for diffusion models measure, and how large is the quality delta?

LOCATE: BK-SDM, Kim et al., ECCV 2024, arXiv:2305.15798 — removes residual and attention blocks from the SD U-Net and reports the full protocol: zero-shot MS-COCO 256×256 **30K prompts**, FID / IS / CLIP-ViT-g/14. SDM-v1.4 baseline FID 13.05, IS 36.76, CLIP 0.2958. BK-SDM-Base (U-Net 860M → 580M, −32.6 %) reaches FID 15.76 **with** distillation retraining and FID **23.57 without it** (Table 3). Cost side: 512×512 × 25 steps, RTX 3090, U-Net latency 1.28 s → 0.83 s (−35.2 %). Table 4 isolates the initialisation: teacher-initialised, no KD, v2-Small FID 16.71; random init, full KD, FID 24.47; random init, no KD, FID 41.75. Training budget for the good numbers: "13 A100 days" on 0.22M samples.

LOCATE: PPCL, "Pluggable Pruning with Contiguous Layer Distillation for Diffusion Transformers", arXiv:2511.16156 — detects redundant *contiguous layer intervals* in a DiT via linear probing plus similarity-trend analysis, then distils: "achieves a 50 % reduction in parameter count compared to the full model, with less than 3 % degradation in key objective metrics" (Qwen-Image DiT, image). `TRAINED`.

AGAINST: there is no zero-retrain block-removal result for diffusion at a quality anyone shipped. BK-SDM's own ablation is the cleanest statement of the cost: dropping 32.6 % of the U-Net blocks with no distillation moves FID 13.05 → 23.57, a +10.5 absolute regression — the model still samples, it just samples worse, which is exactly the failure mode that fools a visual spot-check. Even with 13 A100-days of feature KD the residual cost is +2.7 FID, and Table 4 shows why the naive fix fails: re-initialising the pruned model from scratch and distilling (41.75 → 24.47) never catches teacher-initialised weights. Block removal is not a load-time transform; it is an architecture change that requires the student to be taught.

FOR: the ordering result is robust and useful — dropping blocks is survivable when the drop is *chosen* by a measured criterion rather than by position, and the criterion is cheap. BK-SDM's down-stage rule (keep the first R-A pair of each stage, drop from the interior) plus KD gets 32.6 % of parameters for 2.7 FID. TinyFusion (CVPR 2025) learns which layers to drop rather than scoring them — specific FID deltas `UNVERIFIED` in this pass. Both confirm the same shape: ~30 % removal is the working point, and it is bought with training.

DECIDE: **VERIFIED** that diffusion block removal costs +10.5 FID at zero retraining (BK-SDM Base, 13.05 → 23.57, MS-COCO 30K) and +2.7 FID with a 13-A100-day KD campaign for a 32.6 % cut; **the plan's 84–92 % cut has no diffusion precedent at any training budget**.

RULE: Treat any block-count reduction as a checkpoint-authoring operation with its own gate, not a runtime option: the C11 engine should refuse to load a block-pruned checkpoint unless its manifest carries the FID/VBench numbers measured against the unpruned reference on a fixed prompt set, and the gate lives in CI next to the cosine-parity harness — a pruned checkpoint without a recorded delta is a bug, because +10 FID is invisible in a single 448×256 decode and obvious in a 30K-prompt FID.

---

## Hop 4: What is reported specifically for VIDEO diffusion transformers, as opposed to image or language models?

LOCATE: Wu et al. (Snap), "Taming Diffusion Transformer for Efficient Mobile Video Generation in Seconds", arXiv:2507.13343 — the only paper I found that reports a *block-count* reduction on a video DiT with a public metric: "Starting from a 2 B parameter base model with 28 DiT blocks, 32 attention-heads, and FFN dimension of 8192, our final efficient model archives 915 M parameters by pruning 8 blocks, 12 attention heads, and reducing the FFN dimension by 25 %." VBench: Wan2.1 1.3 B = 83.33, Ours-Server 2.0 B = 83.09, Ours-Mobile 0.9 B = **81.45**. So 8/28 blocks (28.6 %) plus width pruning costs 1.64–1.88 VBench points — and it required "KD-guided" pruning plus adversarial step distillation. `TRAINED`.

LOCATE: PARE, "Pruning and Adaptive Routing for Efficient Video Generation", arXiv:2605.27336 — Wan2.1-14B, image-to-video and text-to-video: "PARE halves per-step computation while preserving quality across VBench dimensions", by training "a lightweight router conditioned on denoising timestep and visual content to dynamically select which blocks to execute". It explicitly contrasts itself with static depth pruning: "Static block pruning fixes the block set and does not account for either variation" (timestep difficulty, content). `TRAINED`.

LOCATE: QuantCache, ICCV 2025, arXiv:2503.06545 — training-free, video DiT, "6.72× end-to-end latency speedup on Open-Sora with minimal loss in generation quality", using hierarchical latent caching, mixed-precision quantisation, and "structural redundancy-aware pruning (SRAP) that selectively prunes layers with highly correlated feature representations within the same timestep". Whether SRAP removes weights or only skips their execution at a timestep is not stated unambiguously in the text I read — `UNVERIFIED` on weight removal; the "training-free" claim plus caching framing implies skipping.

LOCATE: Survey, "Efficient Video Diffusion Models: Advancements and Challenges", arXiv:2604.15911 — its notation table makes block-level pruning a first-class axis of the field: "r_b — block keep ratio in model pruning", alongside r_ℓ (layer keep ratio) and L^f (number of blocks). That is the field's own vocabulary, and it is a ratio, not a loop.

AGAINST: the video-specific literature is thin, recent, and uniformly training-coupled. Three independent constraints all point the same way: (a) *ratio* — the only measured block-count cut on a video DiT is 28.6 % of blocks, and the only 50 % number is a parameter count on an image DiT (PPCL), not blocks on video; (b) *supervision* — every one of those numbers is post-KD or post-router-training, and the training-free video method (QuantCache) accelerates by *skipping* layers per timestep while the checkpoint keeps all of them, which saves compute and not one byte of VRAM; (c) *metric* — VBench plus FVD are coarse, prompt-set-dependent and known to under-penalise motion defects, so a merge that "holds VBench" can still be visibly worse in motion, which is the failure mode a 2026 video pipeline actually ships. Nothing in this set tests a *looped* small block set; the closest analogue (PARE) routes among the full set.

FOR: the one genuinely encouraging video-specific fact is that block importance in a video DiT is **timestep-dependent** — PARE's whole premise, and QuantCache's "the relative importance of different layers and timesteps fluctuates dynamically, depending on the evolution of latent representations… certain layers play a pivotal role in refining spatial structure, while others primarily contribute to temporal smoothness." If importance is timestep-local, a 4–8 block loop that is re-entered with the same timestep conditioning is not obviously doomed: the same blocks serve the same phase of denoising 6–12 times. That is a hypothesis with a measurement attached (per-timestep block-output drift), not a result.

DECIDE: **VERIFIED** that video-DiT depth reduction is published only up to 8/28 blocks with KD (VBench 83.09 → 81.45) or ~50 % of parameters with distillation; **UNVERIFIED and unprecedented** for 50 → 4–8 unique blocks looped 6–12×, with no paper testing a reduced *unique* block set at all.

RULE: Evaluate any fused H3 checkpoint with the video protocol, not the LM one: VBench-style dimension scores plus an explicit motion/temporal-consistency metric, at the shipping 448×256 and the real frame count, on a frozen prompt list stored in the repo — and log per-timestep block-output drift (‖h_out − h_in‖ per block per t) into the same JSON, because a merge that dies at high noise and holds at low noise is invisible in an aggregate score and obvious in that trace.

---

## Hop 5: Is merging reported to be safer than dropping a block outright?

LOCATE: ShortGPT vs LaCo, matched at 24.7 % parameter pruning on LLaMA-2-7B, in ShortGPT's Table 1 (Men et al., Findings of ACL 2025, arXiv:2403.03853): average performance retained relative to the dense reproduction is **ShortGPT 87.33 % vs LaCo 85.75 %** across the paper's multi-benchmark suite (ARC-c/ARC-e, BoolQ, HellaSwag, MMLU, PIQA, …). ShortGPT is *only* deletion, ordered by Block Influence. Elsewhere in the same paper: "when deleting the last 10 layers (25 % of the total 40 layers) from the LLaMA 2-13B model, the results on the MMLU benchmark only drop from 55.0 to 52.22 (a 95 % retention)", and even "removing the last 22 layers (55 % of the total 40 layers)… we can still obtain a score of 47.19 on MMLU without any fine-tuning."

LOCATE: Calvo et al. (arXiv:2502.02790), Fig. 3(c), quoted in Hop 1: "The results with merging are near identical to those for pruning. This reveals there is no advantage in merging layers."

AGAINST: the "merging is safer" intuition comes from *sub-layer* work and does not transfer up a level. It is true where the merge unit preserves the layer's role: FF-sublayer merging beats "a strong layer-pruning baseline" (arXiv:2501.06126) and MKA beats pruning at 43.75 % (arXiv:2406.16330). At *block* granularity the two head-to-head comparisons I found both say the opposite or say nothing: LaCo's calibrated merge loses to plain BI-ordered deletion (−1.58 points of retained average), and Calvo's merge is a wash. The reason is structural: a block is attention + FFN + AdaLN modulation with a residual; averaging two such objects averages two different *roles* (structure-building vs detail-refining, per PARE/QuantCache), while deleting one leaves at least one intact role. Averaging a role is not obviously gentler than removing it — it can be worse, because it corrupts the survivor instead of removing a redundant stage.

FOR: merging is safer in one specific, measurable regime — when the two units are functionally near-identical, and that is identified by measurement rather than by adjacency. MKA and FCM both make the same move (search for high-similarity groups, keep a representative, heal with LoRA) and both beat pruning-style baselines. Gromov et al. (arXiv:2403.17887) bound the deletion side from above: for Llama-2-70B "we can eliminate up to roughly half of the layers before the performance collapses", with a sharp transition "between 40 %–50 % pruning fraction", and the survivor was healed with QLoRA on 164M–328M C4 tokens — i.e. even pure deletion past ~40 % needs training, so "dropping is free" is itself only true up to a ceiling.

DECIDE: **VERIFIED-NEGATIVE** — at block granularity merging is *not* reported safer than dropping; the only matched head-to-head has deletion ahead (87.33 vs 85.75), the second has them tied, and the "merging wins" evidence lives one level down at sub-layer granularity.

RULE: Spend the fusion budget on the FFN, not the block. In H3 that means: keep all 50 blocks' AdaLN sets resident and un-merged (6 × 5376 params = 32,256 floats = 126 KiB f32 per block, ~6.2 MiB for all 50 — 0.03 % of the checkpoint, so there is no reason to touch them), keep each block's `out`/`qkv`/`proj` distinct, and if anything is fused, fuse only `fc1`/`fc2` — which is also where `pi3_apply_lora` already writes. Then prove the fused stack before shipping: run the reference and fused stacks on one latent/timestep batch in a Vulkan compute pass and require mean cosine ≥0.99 on the block-stack output plus a bounded loop-drift ‖h_{k+1} − h_k‖ over 12 applications; a block that is not approximately idempotent on its own output distribution will diverge under a 12× loop regardless of how good the merge looked.
