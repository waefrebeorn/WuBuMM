# LOOPED TRANSFORMERS 4 — post-hoc looping and depth extrapolation of an already-trained model

Scope: can WuBuMM run existing H3 blocks more than once per step to buy compute without buying
weights? Engine facts used throughout: 50 blocks, 385 MB INT8 per block (20 GB checkpoint),
23,423 ms/step, 8.63 s of weight GEMM at 4.06 of 11.15 TFLOP/s, 2.4 s streaming+dequant,
VRAM block cache hit 0.0 % (LRU reuse distance = 50), 2-step pi2step sampler, RTX 2080 SUPER 8 GB.
We own the released checkpoint only. No retraining, no continued pretraining, no distillation run
on this box.

**The distinction this document exists to keep straight.** Almost every headline "looping works"
number in the literature was produced by a model that was *trained with the loop* — tied weights,
recurrent depth, or multi-loop supervision were part of the loss. Those are statements about
architecture search during pretraining. They are not statements about taking a finished 50-block
checkpoint and passing a token through block 23 twice. This document marks every claim:

| Tag | Meaning |
|---|---|
| `TRAINED-LOOP` | Weights were optimised with the loop present (tied params, recurrent depth, or deep supervision at several loop counts). **Cannot be reproduced post-hoc.** |
| `TRAINED-ADAPT` | Checkpoint was post-processed with a training run (distillation, retrofit curriculum, per-loop LoRA). Available to us only as an offline campaign on other hardware. |
| `POST-HOC` | Frozen weights, inference-time only. Directly relevant. |
| `DERIVED` | Arithmetic or inference from our own measured numbers. |

**Bottom line, stated before the evidence:**
1. Bare re-application of a trained block (`x ← block(x)`) reliably *degrades* output; two
   independent 2026 papers report collapse, not a plateau (Hop 2, Hop 4).
2. Damped re-application — run the block K times but add only `1/K` of each residual — recovers a
   small, real gain in language models without touching a weight (Hop 2). It is the only post-hoc
   mechanism with replicated positive evidence, and its gains shrink with model size.
3. Real, large loop wins exist, but the loop is *created by distillation*, not discovered at
   inference (Hop 3). That is the user's instinct and the literature agrees. It also costs a
   training campaign this 8 GB card cannot host.
4. For video diffusion specifically, training-free block looping has exactly one empirical
   validation (ELP, Nov 2026) and it is a *compute reallocation* against step count, not a free
   per-step speedup (Hop 5).
5. The one loop shape that is cheap *for this engine* is a contiguous 4–10 block window kept
   resident: the repeat visit has reuse distance 0, so it pays GEMM only (1.38 s for 8 blocks,
   +5.9 %/step) and not the 48 ms/block streaming that a full second pass would re-pay.

---

## Hop 1: Does cross-layer parameter sharing / layer recycling give a pretrained model more depth for free, or is it a training-time economy?

LOCATE: ALBERT (Lan et al., 2019) shares all 12 transformer blocks and reports that "the all-shared strategy hurts performance", by −1.5 average points at embedding size 128 and more at 768; ALBERT-base not-shared averages 82.3 (E=768) versus 79.8 all-shared — https://arxiv.org/abs/1909.11942 (Table 3); and the same paper's headline is that ALBERT-xxlarge trained for 32 h beats BERT-large trained for 34 h by +1.5 avg, +5.2 RACE — https://arxiv.org/abs/1909.11942 (Table 6).

AGAINST: ALBERT is not evidence for post-hoc reuse at all — the sharing is a *pretraining
constraint*, applied from step 0, on an encoder trained for masked LM. The parameter saving is
bought with a measurable quality loss even under that favourable condition (−1.5 to −2.5 avg
points). If sharing costs quality when the model is optimised for it, retrofitting sharing onto a
model optimised against it can only cost more. The 2024–2026 layer-reduction literature sharpens
the point from the other side: deleting layers is cheap (ShortGPT removes redundant blocks by
Block Influence score with only layer removal — https://arxiv.org/abs/2403.03853; "The Unreasonable
Ineffectiveness of the Deeper Layers" removes up to half the layers of open-weight LLMs with
minimal QA degradation after a small QLoRA heal, run on a single 40 GB A100 —
https://arxiv.org/abs/2403.17887). A network whose middle is redundant under deletion is a network
whose middle is not a fresh computation under repetition. Redundancy is asymmetric: you can skip
it, you cannot usefully re-run it.

FOR: ALBERT's own ablation does show the sharing constraint is survivable, and at equal wall-clock
sharing buys depth per FLOP (+1.5 avg over BERT-large). That is the strongest form of the claim —
and note it is a *training* result about FLOP-per-quality, not an inference trick.

DECIDE: **CLOSED** — cross-layer sharing is a pretraining parameter economy, not an inference-time compute multiplier; there is no post-hoc version of it and the deletion literature says why.

RULE: Never implement "tie the 50 blocks at load time" as a speed feature in the H3 engine; if a
sharing mode ever ships it must be a distinct checkpoint format with its own accuracy gate, because
the only measured effect of imposing sharing on an unshared model is a quality loss with no
compute saved at inference unless the streamed bytes actually drop.

---

## Hop 2: Can we loop a *subset* of already-trained blocks — with or without a small adapter or per-loop embedding — and get more compute out of the same weights?

LOCATE: "Training-Free Looped Transformers" (Chen et al., May 2026) loops a contiguous mid-stack
block of a **frozen** checkpoint with no fine-tuning and reports that "naive block reapplication
usually degrades performance", while a damped sub-step update `x_{k+1} = (1 − 1/K)x_k + (1/K)g(x_k)`
gives +2.64 pp MMLU-Pro on Qwen3-4B, +1.14 pp CommonsenseQA on Qwen3-30B-A3B, +1.20 pp OpenBookQA on
Moonlight-16B-A3B across seven model families — https://arxiv.org/abs/2605.23872.

LOCATE: "Inner Loop Inference for Pretrained Transformers" (Lys et al., Feb 2026) re-applies a
selected 40–60 % block range of off-the-shelf frozen LMs and reports "modest but consistent"
gains: Gemma-2B GSM8K 25.02 → 26.38, ARC-C 52.82 → 53.41; Gemma-9B GSM8K 68.46 → 68.52 (noise);
uncontrolled looping "collaps[es] to near-chance performance" in some configurations —
https://arxiv.org/abs/2602.14759.

AGAINST: (a) The gains are small and shrink with scale — the 9B model moves 0.06 pp, inside its own
±1.28 error bar. (b) "There Is No Free Loop" (Sukthanker & Cameron, Oct 2026) compares looped against
identically-trained unlooped models and against equal-FLOP unlooped inference: only the 0.8B looped
model beats both; at 4B and 9B the looped model does **not** beat the same model trained without the
loop, on the same benchmarks where the unlooped 9B still outscores the 4B by up to 13 points —
https://arxiv.org/abs/2610.42030. (c) The adapter route is all `TRAINED-ADAPT`: Relaxed Recursive
Transformers convert an existing LLM into a single shared block repeated, with depth-wise LoRA, and
need distillation to do it (https://arxiv.org/abs/2410.20672); MiniALBERT adds per-layer bottleneck
adapters to a recursive BERT student, also trained (https://arxiv.org/abs/2210.06425). I found **no**
published result where a per-loop embedding or per-loop adapter was added to a frozen checkpoint and
helped without any training — UNVERIFIED / negative.

FOR: the damped update needs zero new weights, zero new kernels, and no change to the checkpoint: it
is a scalar multiply on the block's residual plus a convex blend with the pre-loop state. Chen et al.
also report the win is not knife-edge — on Qwen3-Base sizes, "many windows beat baseline on each
size; the loss surface is broad" over all n=4 windows. That matters for us: window choice does not
have to be perfect to get a positive signal.

DECIDE: **IN-FLIGHT** — test one 8-block damped window (K=2) on a single 2-step take, gated on an A/B clip comparison at fixed seed against the unlooped build; do not adopt bare `x ← block(x)`.

RULE: If the engine loops at all, it loops by residual scaling — `residual_out *= 1.0f/K` and blend
with the pre-loop hidden state — never by re-running the block and keeping its full output; expose
K and the window bounds as run-manifest fields so a looped take can never be mistaken for a baseline
take in the logs.

---

## Hop 3: Is distillation of a pretrained teacher into a small looped / weight-tied student the way loops actually get created — and what does it cost?

This is the hop the user flagged, and the literature is unambiguous: every model that *likes* being
looped was either trained with loops or distilled into them. There is no third category.

LOCATE: "Distill to Loop" (Dooop, Nov 2026) distils a pretrained non-looped DiT (SD3-medium) into a
looped student initialised from the teacher's blocks: 0.756B parameters = 37 % of the teacher,
matches the teacher on average over GenEval / ImageReward / PickScore / HPSv2.1 at **2–4 loops**,
uses ~58 % of teacher compute at 2 loops, and loop guidance lifts a 4-step model's four-metric
average 88.2 → 99.2; trained on **2× NVIDIA H200** — https://arxiv.org/abs/2611.31977.

LOCATE: distillation is the standard way small students are built at all — DistilBERT: −40 %
parameters, 97 % of GLUE, 60 % faster, trained 8×16 GB V100 for ~90 h on BERT's own corpus
(https://arxiv.org/abs/1910.01108); TinyBERT-4: 96.8 % of BERT-base GLUE, 7.5× smaller, 9.4×
faster, two-stage transformer distillation (https://arxiv.org/abs/1909.10351); MiniLM: deep
self-attention distillation, 6-layer student (https://arxiv.org/abs/2002.10957).

LOCATE: block-removal distillation for diffusion — BK-SDM removes residual/attention blocks from
SD's U-Net and retrains by feature distillation on **0.22 M LAION pairs for 13 A100-days**: SDM-v1.4
FID 13.05 → BK-SDM-Base 0.76B 15.76, Small 0.66B 16.98, Tiny 0.50B 17.12 (zero-shot MS-COCO),
30–50 % size/MAC/latency reduction — https://arxiv.org/abs/2305.15798.

LOCATE: few-step distillation is already inside our checkpoint's lineage — ADD samples SDXL in 1–4
steps with score distillation + adversarial loss (https://arxiv.org/abs/2311.17042); DMD2 removes
DMD's expensive teacher-trajectory regression set and adds a GAN loss with a two-time-scale rule
(https://arxiv.org/abs/2405.14867). A pi2step variant is the *output* of this family, which means the
2-step budget is already spent and cannot be re-spent as depth.

LOCATE: looped student + loop-count supervision in one training run — ELT (Elastic Looped
Transformers) trains weight-shared blocks for image **and video** with Intra-Loop Self Distillation,
distilling intermediate-loop student configurations from the maximum-loop teacher configuration
inside a single training step, giving any-time depth at fixed parameter count —
https://arxiv.org/abs/2604.09168.

AGAINST: the costs are the whole story. (a) BK-SDM needed 13 A100-days to distil a *U-Net* on 0.22 M
pairs; H3 is a 20 GB, 50-block DiT whose teacher forward we run at 23.4 s/step. (b) Dooop's student
is 37 % of the teacher — the win is a smaller model with more loops, not more compute from the same
weights, so it does not satisfy "reuse everything"; it satisfies "replace what we have with something
we trained". (c) Distillation needs a backward pass through the student: on 8 GB with a 20 GB
streaming teacher, teacher-forced data generation alone is ~130 GPU-hours for 10 k clips × 2 steps
(`DERIVED`: 20 000 × 23.423 s), before any student optimisation, and the optimiser state for even a
3 GB INT8 student does not fit alongside the teacher's streaming buffers. This is a rented-GPU
campaign, not a local one. (d) Dooop documents the failure mode we would hit: looped models that were
trained only at their training loop count "quality drops once they run more loops than they were
trained with" (their related-work characterisation), which is why LoopREG and ELT both require
multi-horizon supervision. (e) For **video**, nobody has published a distilled looped student: ELT
trains video looped models from scratch, Dooop is images (SD3-medium and SiT-XL/2). UNVERIFIED for
video, and "what broke" for video is simply not in the record.

FOR: it is the only mechanism that produces a checkpoint whose loops are *native*, and for this
engine it attacks the actual bottleneck: a 6–10 block shared student at INT8 is 2.3–3.9 GB, i.e.
fully resident in 8 GB, which deletes the 2.4 s/step streaming term and makes the 0 % block cache
irrelevant. It is also the only route that could plausibly beat 23.4 s/step at equal quality rather
than adding 6–9 % per loop.

DECIDE: **IN-FLIGHT(owner, gate)** — pursue only as an offline campaign on rented hardware, with the gate being "beats the 23.4 s/step baseline at matched quality on 20 held-out clips"; do not put a distillation path in the C11/Vulkan inference engine.

RULE: Keep distillation out of the engine binary — the engine consumes exactly two checkpoint
formats (the released 50-block INT8 stream, and optionally a student format of N shared blocks +
loop count + per-loop LoRA rank) and must refuse to run a student whose `loops` field exceeds the
maximum horizon recorded in its distillation manifest.

---

## Hop 4: Does test-time depth recurrence / latent-reasoning looping work on a model that was *not* trained for it, and how much quality is actually lost?

LOCATE: the positive depth-recurrence results are all `TRAINED-LOOP`. Huginn trains a 3.5B model on
800B tokens with a recurrent block and reports test-time gains "sometimes dramatically, up to a
computation load equivalent to 50 billion parameters" — https://arxiv.org/abs/2502.05171. Ouro
pretrains looped LMs on 7.7 T tokens and matches up to 12B dense models —
https://arxiv.org/abs/2510.25741. The expressivity claim (a k-layer transformer looped L times
nearly matches a kL-layer model on addition, p-hop induction and math) is likewise proved and
measured on looped-*trained* models — https://arxiv.org/abs/2502.17416.

LOCATE: the conversion route is `TRAINED-ADAPT`, not post-hoc: "Retrofitted Recurrence" converts a
pretrained non-recurrent LM into a depth-recurrent one using a *curriculum of recurrences* that
raises effective depth over training, and beats plain post-training of the same model at equal
compute — https://arxiv.org/abs/2511.07384.

LOCATE: the measured post-hoc degradation is explicit in the diffusion control: in LoopREG, "naively
repeating a block in plain SiT yields at most a marginal matched-depth improvement and **degrades
sharply with an extra inference visit**", whereas the same construction under representation
supervision improves FID 14.71 → 5.34 with unchanged weights at inference —
https://arxiv.org/abs/2610.17877. In the LM case, uncontrolled inner looping produced configurations
that "collaps[ed] to near-chance performance" (https://arxiv.org/abs/2602.14759).

AGAINST: every large, clean test-time-depth-scaling curve in the record has loop-trained weights
behind it. Where the weights were not loop-trained, the best documented outcome is a ~1 pp language
gain at 2B scale (Hop 2) and, in the one controlled diffusion experiment, sharp degradation. The
"no free loop" result goes further: even when loops *are* trained, they fail to beat an equal-parameter
unlooped model at 4B and 9B (https://arxiv.org/abs/2610.42030) — so the ceiling for post-hoc looping
is lower than the ceiling for trained looping, which is itself already questionable at our scale.

FOR: post-hoc looping is not worthless — it is worth ~1 pp on small LMs when damped, and the damped
form is exactly the form that is cheap to implement. Two papers independently found the same thing:
the *update rule* matters more than the loop count.

DECIDE: **CLOSED** for the claim "our checkpoint will get better by looping it" — without a damped wrapper and a per-window search the expected result is degradation, not improvement; the residual upside is a ~1 pp-class effect that must be measured, not assumed.

RULE: Never report a looped take's quality, speed, or "effective depth" without the K=1 control from
the *same engine build, same sampler, same seed, same t-grid*; and never let a `TRAINED-LOOP` number
(Huginn/Ouro/Looped-DiT) enter a WuBuMM speed or quality claim, because those models cannot be
obtained from the released checkpoint.

---

## Hop 5: What is actually known for video / diffusion transformers, and what should this engine do?

LOCATE: ELP (Nov 2026) is, by its own claim, "the first empirical validation of training-free
transformer-block looping in pretrained video world models": it searches loop programs offline for
frozen backbones and reports improved long-video consistency on **LongLive and Self-Forcing** with
no weight updates, plus a 5.19× FLOPs speedup on an RAE image model at 10 sampling steps, and
improvements on Looped-DiT and Qwen3-4B — https://arxiv.org/abs/2611.41108.

LOCATE: LoopVGGT (Nov 2026) applies the same idea across five frozen geometry backbones (VGGT, Pi3,
Depth Anything 3, MapAnything, VGGT-Ω) with damped updates and one fixed configuration, raising
VGGT's HiRoom reconstruction F1 from 53.79 to 60.43 across nine benchmarks — and reports that
feature-direction deviation "separates beneficial from harmful VGGT windows", i.e. some windows hurt
— https://arxiv.org/abs/2611.38227.

LOCATE: DiT-specific controlled evidence is LoopREG's: naive repetition in plain SiT degrades sharply
past the training depth; useful extrapolation required representation supervision *at the recurrent
site* (supervision at block 4 helps, at blocks 2/6/8 it degrades) —
https://arxiv.org/abs/2610.17877. Looped-DiT trains at 4 loops and infers 1–8 loops only because it
trains with deep supervision at multiple loop counts, and its own gains saturate at 1→4 loops —
https://arxiv.org/abs/2609.40305. LiFT, Loop4D, LoopCA and ELT are all trained from scratch.

AGAINST: (a) The video evidence is one preprint, on world models with long-horizon KV state, with a
consistency metric rather than FVD; I could not extract a per-step latency or an FVD delta, so the
video quality claim is UNVERIFIED at the number level. (b) ELP's 5.19× is measured "over standard
unlooped inference" at full step count while its programs run 10 steps — that is a step-count win
with loops spent back into depth, **not** evidence that a loop makes a step cheaper. Reading it as a
per-step speedup would be exactly the in-training-vs-inference error this document is meant to
prevent. (c) Our sampler has 2 steps. The entire ELP/LoopREG trade — fewer denoising steps, more
depth per step — has no room to operate: at 2 steps we cannot sell steps to buy loops. (d) Window
choice is not free: LoopREG's site ablation and LoopVGGT's harmful windows both say a badly placed
loop is a quality regression, and finding a good window cost ELP an offline LLM-driven search.

FOR: the mechanism does transfer to frozen video DiTs at least once, and the local arithmetic makes
the experiment unusually cheap. `DERIVED` from our own numbers: per block = 172.6 ms GEMM + 48.0 ms
streaming (8.0 GB/s effective); an 8-block window costs 1.38 s of GEMM per extra visit and, if kept
resident (3.08 GB INT8), **zero** extra streaming because the repeat visit has reuse distance 0
instead of 50 — +5.9 %/step rather than the +47 % a full second pass would cost (8.63 s GEMM + 2.4 s
stream). 52.9 % of the step (12.39 s) is neither GEMM nor streaming, so looping does not double the
step even at K=2 over the whole stack; it adds 37 %.

| Loop shape | Extra GEMM | Extra stream | Δ step | VRAM for window |
|---|---|---|---|---|
| full 50-block extra pass, cold | 8.63 s | 2.40 s | +47.1 % | 20 GB (impossible) |
| 4-block window, resident | 0.69 s | 0 | +2.9 % | 1.54 GB |
| 8-block window, resident | 1.38 s | 0 | +5.9 % | 3.08 GB |
| 10-block window, resident | 1.73 s | 0 | +7.4 % | 3.85 GB |
| 8-block window, cold each visit | 1.38 s | 0.38 s | +7.5 % | — |

DECIDE: **IN-FLIGHT** — the correct next action is not a rewrite but one bounded experiment: an 8-block damped (1/K) window, K=2, weights pinned resident, on one 2-step take, judged by blind A/B against the unlooped take at the same seed; if it does not win, the loop feature stays default-off and the effort goes back to the GEMM issue rate (4.06 of 11.15 TFLOP/s), which is worth 2.7× and is not speculative.

RULE: Implement the loop as a first-class, default-off graph feature with four hard constraints —
contiguous window of 4–10 blocks, residual scaled by `1/K`, window weights pinned resident for the
duration of the step (so the repeat visit never re-streams), and K plus window bounds written to the
run manifest — and gate it on blind A/B clip comparison, never on loss or on "it still produces
video".

---

## Ledger: what each cited result can and cannot support

| Result | Tag | What it measured | Usable here? |
|---|---|---|---|
| ALBERT all-shared vs not (−1.5 to −2.5 avg) | TRAINED-LOOP | pretraining with tied blocks | No — only tells us sharing is not free |
| Chen 2026 damped loop (+2.64 pp MMLU-Pro, 4B) | POST-HOC | frozen LM, 7 families | Yes — the only replicated positive |
| Lys 2026 inner loop (+1.36 pp GSM8K at 2B, ~0 at 9B) | POST-HOC | frozen LM, 40–60 % window | Yes — with the scale caveat |
| Sukthanker 2026 "no free loop" (only 0.8B wins) | TRAINED-LOOP arms | looped vs unlooped at equal params/FLOPs | Bounds the upside, is not a post-hoc test |
| LoopREG (FID 14.71 → 5.34, +1 visit) | TRAINED-LOOP + extrapolation | DiT with representation supervision | No — supervision is the ingredient |
| LoopREG plain-SiT control ("degrades sharply") | POST-HOC control | naive repeat in plain DiT | Yes — the closest thing to our control |
| Looped-DiT (train 4, infer 1–8) | TRAINED-LOOP | deep supervision at many loop counts | No |
| Dooop (0.756B, 37 %, 2–4 loops, 2×H200) | TRAINED-ADAPT | distillation into looped student | Only as an offline campaign |
| Relaxed Recursive / MiniALBERT | TRAINED-ADAPT | tied student + per-depth LoRA/adapters | No (needs the training run) |
| BK-SDM (13 A100-days, FID 13.05 → 15.76/16.98/17.12) | TRAINED-ADAPT | block-removal distillation, U-Net | Cost anchor for any distillation |
| DistilBERT / TinyBERT | TRAINED-ADAPT | layer reduction + distillation | Cost/quality anchor |
| ADD / DMD2 | TRAINED-ADAPT | few-step distillation | Already spent in pi2step |
| ELT (ILSD, image+video) | TRAINED-LOOP | any-time depth via intra-loop self-distillation | No — recipe, not weights |
| ELP (LongLive, Self-Forcing) | POST-HOC | frozen video world models, consistency | Yes — thinnest but most on-point |
| LoopVGGT (F1 53.79 → 60.43) | POST-HOC | 5 frozen vision backbones, damped | Yes — cross-architecture transfer |
| Huginn / Ouro | TRAINED-LOOP | recurrent-depth pretraining | No |

## Falsification tests, in the order they are cheap

1. **Degradation test (30 min).** K=2 bare loop on 8 blocks, one take, same seed. Prediction from
   the literature: visible drift or collapse. If it *improves*, the damped variant is unnecessary and
   the record is wrong for this model — investigate before believing it.
2. **Damped test (1 h).** Same window, `1/2` residual scaling, blend with pre-loop state. Compare
   blind against K=1. This is the only configuration with a prior of success.
3. **Window sweep (half day).** Three windows (early 5–12, middle 20–27, late 38–45) × K∈{2,3}.
   LoopREG and LoopVGGT both predict the window matters more than K.
4. **Residency check (15 min).** Confirm the repeat visit produces zero uploads in the PHASE log;
   if it does not, the loop is paying 48 ms/block twice and the arithmetic in the table above is void.

## UNVERIFIED / thin evidence

- No published post-hoc looping result on a **video** DiT with an FVD or a human preference delta;
  ELP reports consistency improvements on world models, not FVD on a T2V model like H3.
- No published per-loop *embedding* on a frozen checkpoint (only trained UT-style models and
  trained per-depth LoRA/adapters). Treat as untested, not as failed.
- Dooop's wall-clock training time is not stated in the paper text I could read (hardware is 2×H200);
  the 13 A100-day BK-SDM figure is the only diffusion distillation cost I can state exactly.
- Whether H3's blocks are pre-norm in the sense that makes the forward-Euler reading valid is a
  property of our graph, not of the papers; if the block's residual is post-norm or adaLN-gated
  differently, the `1/K` scaling argument is heuristic, not derived.
- The 0 % cache figure is an LRU statement about a 50-block cycle; it says nothing about whether an
  8-block window fits alongside H3's activations at our latent size — that must be measured, and
  3.08 GB of weights in 8 GB leaves ~4.9 GB for everything else.
