# Looped and recurrent-depth transformers: five hops on the fundamentals

Question driving this pass: can weight-tied / looped transformers turn H3's 50-block weight stream into
repeated work on resident weights, instead of streaming 19.25 GB of distinct blocks every step?

Local anchor (measured on this rig, RTX 2080 SUPER 8 GB, 448x256, one step, byte-identical latent):
23,423 ms per step; seven weight GEMMs per block cost 8.63 s at 4.06 of 11.15 TFLOP/s (issue-bound);
transfer 1.55 s over 550 buffer copies at 13.12 GB/s; INT8 dequant 0.88 s; block-LRU hit rate 0.0%
because every block is touched exactly once per step, reuse distance exactly 50. H3 is 50 distinct
blocks x 385 MB = 19.25 GB of INT8 weights. Cross-check: 19.25 GB / 13.12 GB/s = 1.47 s, consistent
with the measured 1.55 s.

Evidence rungs: rung 1 = abstract/claim, rung 2 = paper body or official config/code with specific
numbers, rung 3 = reproduced on this rig. Nothing here is rung 3; no looped checkpoint has been run locally.

## Hop 1: If one block is tied across depth, does it hold quality at equal parameter count?

LOCATE: Weight tying across depth is exact and was productised in 2018-19. The Universal Transformer applies one self-attention block T times, and "When running for a fixed number of steps, the Universal Transformer is equivalent to a multi-layer Transformer with tied parameters across all its layers" (Dehghani et al., ICLR 2019, https://arxiv.org/html/1807.03819v3 ; abstract https://arxiv.org/abs/1807.03819).

AGAINST: The headline translation win is +0.9 BLEU and belongs to the base configuration only: Table 7 gives UT base 28.9, Transformer base 28.0, Weighted Transformer base 28.4, while UT *small* scores 26.8 — 1.2 BLEU below the untied Transformer base it is supposed to beat (https://arxiv.org/html/1807.03819v3, Table 7). That comparison is equal-*parameter* ("All base results have the same number of parameters"), not equal-FLOP: a UT pays T block passes per token, so the 0.9 BLEU is bought with roughly T times the arithmetic of the untied baseline. The exact T used for UT-base is not stated in the HTML I read (UNVERIFIED). The largest experiment reported is WMT14 En-De at base size on 8xP100 GPUs (Table 7 caption), not an LLM-scale pretraining run; the 2026 study that does compare looped and unlooped models at equal training compute reports the opposite sign: looped architectures "have been found to under-perform baselines when compared on equal training compute" (arXiv:2605.09165, §1).

FOR: Where iteration *is* the task the effect is large and clean. On bAbI 10K train-single, UT 0.23% error with 0/20 failed tasks versus Transformer 15.2% with 10/20; with dynamic halting the average ponder time rises with required reasoning depth, 3.8±2.2 steps for three supporting facts versus 3.1±1.1 for two (Table 1 and §3.4, same HTML). Under stated assumptions UT is Turing-complete where a fixed-depth transformer is not, because only the loop supplies unbounded sequential steps.

DECIDE: Tying is quality-neutral to slightly positive at equal parameters on algorithmic tasks, but it is paid for in per-token FLOPs and has never been shown at LLM scale on equal compute.

RULE: Treat tying as a checkpoint property to be measured, not an inference-time option: hash each block's seven GEMM tensors and let only a byte-identical match authorise reuse distance 1. A runtime "apply block k again" switch computes f^T, which is not the function any H3 block was trained for — gate it behind cos >= 0.999 against the reference latent or leave it out.

## Hop 2: Does a small resident core buy depth without streaming the rest?

LOCATE: A recurrent-depth LM can put nearly all of its compute into a 4-layer core executed dozens of times: Geiping et al. scale "a proof-of-concept model to 3.5 billion parameters and 800 billion tokens" and report it can improve "up to a computation load equivalent to 50 billion parameters" (https://arxiv.org/abs/2502.05171). The released config makes the split explicit: n_layers 8 = prelude 2 + recurrent block 4 + coda 2, mean_recurrence 32, effective_expected_depth 132, mean_backprop_depth 8, injection_type "linear", tie_embeddings true (https://huggingface.co/tomg-group-umd/huginn-0125/raw/main/config.json ; 3,911,400,096 parameters per https://huggingface.co/api/models/tomg-group-umd/huginn-0125). Code: https://github.com/seal-rg/recurrent-pretraining.

AGAINST: 132 effective layers on 8 unique layers is 16.5 block-evals per unique block, and every one of those evals is real GEMM work. Looping removes transfer; it never removes arithmetic. On this engine arithmetic is the cost: GEMM is 8.63 s of the 23.42 s step and transfer is 1.55 s, so a perfect 100% residency hit can remove at most 6.6% of the step (1.55/23.423, arithmetic on the given numbers); even also eliminating the 0.88 s dequant caps the win at 10.4%. Huginn's own caveat is that the main checkpoint is "trained for only 47000 steps ... and the learning rate is never cooled down from its peak" (https://arxiv.org/html/2502.05171v2, §6), so the 50B-equivalent figure is a FLOP-budget claim from an under-trained 3.5B model, not a quality-parity result.

FOR: The engineering shape is what a VRAM-bound engine wants. 3.9B parameters is 3.9 GB once quantised to INT8 (the released checkpoint ships f32, 15.6 GB on disk), so at 132 effective layers it is 29.6 MB per effective layer, 13x less than H3's 385 MB per effective layer, and small enough that weights plus KV stay resident for a whole generation. The paper also reports inference features that fall out of the architecture for free: per-token adaptive compute, zero-shot KV-cache sharing across layers, and self-speculative decoding with no draft model (§6).

DECIDE: A looped model makes weights resident by construction, but residency is worth at most 6.6% here while looping multiplies the 36.8% of the step that is already GEMM-bound — it is a memory-capacity trade, not a speed trade.

RULE: Size every plan with two numbers, not one — unique_bytes for VRAM and block_evals x unique_bytes for time. For H3 the first is 19.25 GB and 8 GB holds 20.8 blocks of 385 MB, so "resident" is reachable only by cutting the model to <= 20 blocks or by changing the architecture; write that number into the design doc before any cache work starts.

## Hop 3: How many effective layers per unique parameter does a 2025-26 looped LM actually ship?

LOCATE: Ouro is a pretrained, released looped LM family: 1.4B and 2.6B parameters, 7.7T training tokens, 4 recurrent steps, claiming that "1.4B and 2.6B parameter LoopLMs match the performance of 4B and 8B standard transformers respectively ... achieving 2-3x parameter efficiency" (Zhu et al., ByteDance Seed, https://arxiv.org/html/2510.25741v1 ; abstract https://arxiv.org/abs/2510.25741). The configs give the exact shape: num_hidden_layers 24 with total_ut_steps 4 for 1.4B (1,434,652,673 params), num_hidden_layers 48 with total_ut_steps 4 for 2.6B (2,667,974,657 params) — https://huggingface.co/ByteDance/Ouro-1.4B/raw/main/config.json , https://huggingface.co/ByteDance/Ouro-2.6B/raw/main/config.json , https://huggingface.co/api/models/ByteDance/Ouro-2.6B.

AGAINST: Their own Appendix D scaling study contradicts the headline at equal width: "the benchmark performance of the Standard model is consistently higher than that of LoopLM", the gap is "positive in all our experiments", and "as the recurrent step increases, the benchmark performance gap also increases ... the effect of models not sharing parameters gradually surpasses that of models sharing parameters" (https://arxiv.org/html/2510.25741v1, Appendix D). On knowledge specifically, MMLU puts Ouro-1.4B R4 at 67.35 against Qwen3-4B at 73.19 — a 5.84-point loss at roughly 4.9B-parameter-equivalent per-token compute (our arithmetic: 4 passes over the ~1.23B non-embedding share of a 1.43B model), with the confound that Qwen3-4B saw 36T tokens against Ouro's 7.7T (Table 7). And the 2.6B is not more looping: it was made "through layer stacking (48 layers) with 4 recurrent steps", i.e. the larger model is deeper, not more recurrent (§4.3.2).

FOR: The shipped ratio is real: 96 effective layers from 24 unique layers at 4 loops, and 192 from 48. Ouro-1.4B R4 beats Qwen2.5-3B (67.35 vs 65.62) and Llama3.2-3B (59.69) on MMLU while training on 7.7T tokens against their 18T and 9T, and Ouro-2.6B R4 edges 12B Gemma3 (74.60 vs 72.14). The mechanism claim matters more than the leaderboard for this project: recurrence "does not increase raw knowledge storage (approximately 2 bits per parameter for both looped and non-looped models) but dramatically enhances knowledge manipulation capabilities" (§1).

DECIDE: The shipped ratio is 4 effective layers per unique layer and 2-3x parameter efficiency — not the 50x that collapsing H3's 50 blocks into one looped block would require.

RULE: Budget KV cache by effective depth, not unique depth: Ouro allocates its cache as num_hidden_layers x total_ut_steps and indexes it by loop pass as well as layer (https://huggingface.co/ByteDance/Ouro-1.4B/raw/main/modeling_ouro.py , UniversalTransformerCache), so a 4-loop model carries 4x the KV of its unique depth — on 8 GB with video-length sequences, KV-per-loop binds before weights do.

## Hop 4: At equal compute, does looping beat a deeper non-looped model?

LOCATE: Three independent 2026 measurements answer this at three scales. (a) An isoFLOP scaling study at 10^18 training FLOPs: "Looped models scale strictly worse", and "looped models do not scale as favorably as standard transformers with unique layers" (Lee et al., https://arxiv.org/html/2605.09165v3). (b) A data-constrained 50M-parameter study: "What looping buys here is parameter efficiency, not compute efficiency" (Miles, https://aclanthology.org/2026.babylm-main.41.pdf). (c) A two-test protocol on Qwen3/Qwen3.5 from 0.8B to 9B: "only the looped 0.8B model beats both baselines. At 4B and 9B, the looped model does not beat the first baseline, i.e. the same model trained without the loop" (Sukthanker & Cameron, https://arxiv.org/abs/2610.42030).

AGAINST: Looping does pay on one axis, and it is the one that matters under a hard memory ceiling. In the isoFLOP study the compute-optimal looped model stores 168M parameters and the dense baseline 246M, and both land on the same 36.9 average downstream score — 1.46x fewer stored parameters at parity (https://arxiv.org/html/2605.09165v3, Table 4, §5.2). The same paper finds looped models give better early-exit trade-offs, because each loop ends at the layers that produce the output: at 10% FLOPs skipped, Looped reaches perplexity 50.2 versus 55.4 for Base. Ouro's 2-3x parameter efficiency is the same effect at 7.7T tokens.

FOR: Every equal-compute comparison points the other way. BabyLM: held-out bits-per-byte 1.3222 -> 1.3175 with two passes (three-seed mean), downstream 50.00 versus 49.90 with a standard error of 0.17 — not resolvable — while "training takes 1.71x as long, and a 100M-parameter model trained for a comparable wall-clock time still scores better on both metrics". No Free Loop: at 4B and 9B the loop's accuracy change is "less than one point" against its own unlooped twin, on benchmarks where the unlooped 9B still scores "up to 13 points higher" than the 4B, so the failure is not a ceiling effect; loop cost there is c = (N+m)/N = 1.25-1.29 per token, and "each extra pass also stores its own KV cache". A 2026 survey of the whole design space reaches the same conclusion from the other direction: "reductions in recurrent computation do not necessarily translate into practical efficiency gains" (https://arxiv.org/abs/2611.35712).

DECIDE: At equal compute, looping is parity at roughly 1.5x parameter saving around 200M parameters and a measured deficit at 4B-9B; it is defensible only under a hard parameter or memory ceiling.

RULE: The comparison for H3 is not "loop versus 50 blocks", it is "loop versus the largest dense model that fits in 8 GB" — about 20 blocks, 7.7 GB. Any loop proposal must beat that dense-20 baseline at equal wall-clock, and every measured band above says it will not.

## Hop 5: Which residual and conditioning tricks make looping stable?

LOCATE: Stability in looped models comes from four specific, documented design choices, not from the loop itself: (i) sandwich normalisation — Huginn places four RMSNorms per layer and states "this normalization is required to train the recurrence at scale"; (ii) re-injecting the input embedding at every pass through an adapter A: R^2h -> R^h on concat(s_i, e) — "If e was provided only at the start ... then the iterative process would not be stable"; (iii) random state initialisation matched to embedding scale (state_init "like-init"); (iv) randomised loop count with truncated backprop (log-normal Poisson sampling, mean_backprop_depth 8) — all in https://arxiv.org/html/2502.05171v2 §3 and the config at https://huggingface.co/tomg-group-umd/huginn-0125/raw/main/config.json. The scaling rule is quantified separately: because "a shared layer adds positively correlated increments at every loop, so their sum grows linearly in N", multiplying the residual branch by 1/N is "the only parameterization with both a stable forward pass and maximal residual-stream updates" (Loop-uP, https://arxiv.org/abs/2606.18524).

AGAINST: Every one of these is a property of the weights, not a wrapper. Sandwich norm changes the function if retrofitted; 1/N residual scaling changes the function; re-injection needs an adapter matrix that does not exist in H3's state dict. The evidence is also thin in places: Loop-uP and the interpolation-feedback variant (RLT, https://arxiv.org/abs/2611.16265) are single-team results with no independent replication, and RLT's own framing concedes the baseline problem — "most existing works directly reuse each loop's output as the next's input, which can lead to hidden-state scale growth and perturbation amplification as recurrence deepens". Ouro hit the same wall in production and solved it by retreating: after "training instabilities" it cut recurrence "from 8 to 4" (https://arxiv.org/html/2510.25741v1, §4.3.2).

FOR: The tricks are specific and testable, and one of them is a negative result worth more than the positives: Huginn explicitly tried conditioning the core on the loop index, s_i = R_i(e, s_{i-1}), and rejected it because it "interacts badly with path independence, leading to models that cannot extrapolate" (https://arxiv.org/html/2502.05171v2 §3.1). A stable loop is one whose fixed point does not depend on where it started or how many times it ran. A diffusion block fails that precondition by design: AdaLN makes its output a function of the timestep, so the same weights at two different steps are two different functions, and looping it is not the path-independent recurrence these recipes were built for.

DECIDE: Loop stability is a training-recipe property baked into the weights; no inference-side wrapper can add it to a frozen checkpoint.

RULE: Never apply loop-count-dependent scaling or step re-conditioning at inference that was not in the checkpoint, and before loading any candidate looped checkpoint assert its state dict contains four norms per layer plus a 2h->h injection adapter. H3 blocks already carry per-block AdaLN (blocks.N.adaln_proj.linear.weight in h3_ckpt_keymap.json), so re-running one block at a different timestep is a different function even with identical weights — the per-pass conditioning that H3 needs is precisely the step-index conditioning Huginn rejected for breaking extrapolation.

## What the five hops settle for WuBuMM

| model | unique layers | effective layers | ratio | weight bytes per effective layer |
|---|---|---|---|---|
| H3 (this rig) | 50 | 50 | 1.0x | 385 MB |
| Huginn | 8 | 132 | 16.5x | 29.6 MB |
| Ouro-1.4B | 24 | 96 | 4.0x | 14.9 MB |
| Ouro-2.6B | 48 | 192 | 4.0x | 13.9 MB |

(Byte figures are total stored parameters divided by effective depth; H3's are INT8, the others are
bf16/f32 checkpoints, so the cross-family column is indicative only. The ratio column is exact.)

1. The hypothesis is directionally correct about mechanism and wrong about magnitude for this engine.
   Weight tying really does collapse reuse distance from 50 to 1, and every looped model above ships
   that property. But the only cost it removes here is transfer, which is 6.6% of the step. The
   measured ceiling for perfect residency — every byte of H3's 19.25 GB somehow resident — is
   23,423 ms -> 21,873 ms. Adding dequant elimination takes it to 20,993 ms. Both are small next to
   the 8.63 s GEMM at 4.06 of 11.15 TFLOP/s.

2. Looping is bought with compute, and compute is what this engine is short of. 132 effective layers
   from 8 unique layers means 16.5 passes; Ouro's 4 passes quadruple both GEMM work and KV cache.
   A 50-block H3 rewritten as one block looped 50 times would do the same 50 block-evals it does now,
   with 1/50 of the parameters. The measured parameter-efficiency band is 1.5x (isoFLOP parity) to 3x (Ouro's own claim), not 50x.

3. Looping adds manipulation, not knowledge. Ouro's 2-bits-per-parameter result says the parameter
   count is the knowledge capacity and the loop only improves composition. H3's 19.25 GB is mostly
   visual prior; buying composition it does not need by deleting 98% of the prior is the wrong trade.

The one measurement that would reopen this: hash all 50 blocks' GEMM tensors. If any two are
byte-identical (true weight tying inside H3, not across a hypothetical retrain), reuse distance drops
below 50 for those indices and the residency argument changes shape. Until that hash shows a match,
the 0.0% LRU result is a property of the model, not of the cache policy, and no eviction policy —
LRU, Belady, or otherwise — can beat it.
