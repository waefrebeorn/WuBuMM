# Loop-student adapter mechanics: five research hops

Scope: can N small LoRA adapters, one per loop position, be trained separately, folded into a
shared physical block at load time, and cost nothing per token? Engine anchors:
`pi3_apply_lora` (src/h3vk2_pi3.c:69) folds `w += scale * B @ A` in double accumulation;
`pi3_adapter` / `h3vk2_wload_pick` select adapter-aware weights at load; `tools/merge_lora.py`
already folds in float64 and stores f16 once. Base weights are F16 with a per-row
`weight_scale` (and blocks 46-49 ship INT8), so "fold into the base" means "round into f16".

Measured in this workspace (real H3 PI3 adapter `pi_h3_4step_adapter`, 50 blocks, rank 64,
against `minimax_h3_pi4step_f16.safetensors`, block 10). These are proxy measurements, not
per-position adapters; they are labelled `[measured]` wherever cited.

| quantity | out_proj | fc1 | fc2 |
|---|---|---|---|
| ‖Δ‖F / ‖W‖F | 0.0055 | 0.0053 | 0.0038 |
| entries with \|Δ\| < 0.5 ulp(W) | 4.67% | 5.78% | 5.84% |
| Δ energy carried by those entries | 1.34% | 1.47% | 2.05% |
| ‖f16(W+Δ) − (W+Δ)‖ / ‖Δ‖ | 3.80% | 3.92% | 5.45% |
| activation error of f16 fold vs online | 2.07e-4 | 2.08e-4 | 2.07e-4 |
| adapter's own activation signal | 5.30e-3 | 5.88e-3 | 3.64e-3 |
| Δ energy retained at rank 16 (from r=64) | 87.1% | 94.6% | 58.0% |

One H3 block at f16 is 770.7 MB (qkv 21504×5376, out 5376×7168, fc1 28672×5376, fc2 5376×14336).
A rank-16 adapter over those four matrices is 1.49 M params = 2.98 MB f16; 48 positions =
71.6 M params = 143 MB f16 (286 MB f32), which is the order of the 320 MB plan.

---

## Hop 1: Can LoRA adapters trained separately for consecutive functions be stacked or composed, and what does published evidence say about interference?

LOCATE: LoRA states the deployed form is a fold, `W = W0 + BA`, with "no inference latency …
by construction" — but that claim is for one adapter per weight matrix
(https://arxiv.org/abs/2106.09685). TIES-Merging measures the cost of combining separately
trained updates: simple averaging of two task models loses about 10% average normalized
accuracy, and Task Arithmetic degrades faster than TIES as the number of merged tasks grows,
because parameter signs disagree (https://arxiv.org/abs/2306.01708). "Crowded in B-Space"
locates the interference structurally: cross-task subspace overlap is much larger in the
output-side B than in A (query projection mean overlap in B rises 0.0166 → 0.0839 from rank 8
to rank 64, while A rises 0.0035 → 0.0172), and under plain averaging the shared-to-specific
ratio grows by a factor of the task count T (https://arxiv.org/abs/2604.16826). "Audit Before
You Merge" puts a number on naive multi-adapter composition: −10.5 pp GSM8K and −18.3 pp
HumanEval on a 4-adapter set, while Task Arithmetic at λ=0.5 lands within standard error of the
unmerged baseline (https://arxiv.org/abs/2611.10684).

AGAINST: There are two different operations and only one is foldable. Stacking is the sum
Δ1+Δ2 (rank ≤ r1+r2); composing functions in sequence is the product (I+Δ2)(I+Δ1) =
I + Δ1 + Δ2 + Δ2Δ1, and folding the sum silently drops the cross term Δ2Δ1. At H3's measured
delta scale (‖Δ‖/‖W‖ ≈ 0.005) the cross term is O(2.5e-5·‖W‖), i.e. about 0.5% of one delta —
below f16 resolution of W, but not zero. More importantly, all published interference evidence
is for adapters trained on different *tasks*; there is no measurement of adapters trained for
consecutive *depths* or loop positions. That case is UNVERIFIED. The nearest proxy [measured]:
two independently trained H3 LoRAs at block 10 `attn.to_out.0` are almost exactly orthogonal
(cos(Δ1,Δ2) = −0.0021, top-16 left-subspace overlap 0.0090, raw sign agreement 0.4996), but
their norms differ by 12.8× (‖D1‖/‖D2‖ = 0.078), so a plain sum is dominated by the larger
adapter and the smaller one contributes only ~0.6% of the sum's energy.

FOR: Orthogonality is the good case: when deltas do not overlap, summing loses little and the
sum is exactly representable as one folded W. O-LoRA is built on this — it forces each
sequential task into a low-rank subspace orthogonal to earlier ones specifically to minimize
interference (https://arxiv.org/abs/2310.14152). At 0.5% delta scale, the product cross term is
far below the fold's own f16 rounding error (3.8-5.5% of Δ), so for *this* engine sum-vs-product
is not the accuracy bottleneck; quantization is.

DECIDE: Sum, never product — and only for adapters on the same tensor whose deltas are
near-orthogonal and norm-matched; consecutive-position adapters stay separate folded states,
never one composed W.

RULE: In `pi3_apply_lora`, keep a per-tensor "already folded" flag and the folded delta's
Frobenius norm; a second adapter on the same tensor is rejected unless |cos(Δ_existing,Δ_new)| <
0.1 and the norm ratio is within 4×, otherwise the loader must emit a separate folded weight
copy rather than adding into the same buffer.

---

## Hop 2: What exactly does W + BA folding cost numerically in f16, and when does folding lose the adapter?

LOCATE: The fold is exact in real arithmetic: `W' = W + (α/r)·B·A`, and LoRA's selling point is
that this removes adapter latency at deployment (https://arxiv.org/abs/2106.09685). The loss
appears at the storage rounding step. "Fix How It Acts, Not How It Thinks" measures it: in a
BF16 release the median weight change of their adapter is 1.5% of a single rounding step and
merging loses roughly two thirds of the update's norm; merged into the same model's mixed
FP8/NVFP4 release, 93% of the update disappears, with per-component retention losses of 63%,
66%, 88%, 92% and 100% (https://arxiv.org/abs/2611.32064). "QAST" states the mechanism
directly: the naive re-quantized merge "deletes the adapter", and only a merge that reproduces
the training grid is bit-exact (merge loss 0.0 by construction), while a merge-aware baseline
holds merge loss to ≤0.2 pp against CIs of ±0.5-1 pp (https://arxiv.org/abs/2609.04526).

AGAINST: H3's base is not a clean f32 tensor — it is F16 with a per-row `weight_scale`, and
blocks 46-49 are INT8. Rounding `W + Δ` into that grid is the failure mode above at a smaller
scale. [measured] On the real PI3 adapter the fold error is 3.8-5.5% of ‖Δ‖F; 4.7-5.8% of
entries have |Δ| below half an f16 ULP of W and carry 1.3-2.1% of the delta's energy; the
resulting activation error is 2.07e-4 relative, against an adapter signal of 3.6e-3 to 5.9e-3
— i.e. the f16 fold distorts 3.5-5.7% of the adapter's own effect. That is small but it is not
"zero", and it is a *systematic* re-rounding, not noise that averages out: 48 successive folds
of independent 0.5%-scale deltas kept the error flat at 4.14-4.15% of the current delta rather
than growing as √48, because each fold re-rounds onto the same ULP grid.

FOR: Fold once, in f32, store once. That is exactly what the repo already does
(`tools/merge_lora.py`: float64 `B @ A`, float32 add, single f16 store) and what
`pi3_apply_lora` does with its double accumulator. At 3.8-5.5% delta error the fold is well
inside the adapter's intended tolerance and buys the entire per-token LoRA GEMM back; keeping
the adapter online instead costs a rank-16 GEMM pair per matrix per token per position.

DECIDE: Fold in f32 and round once to f16 when ‖Δ‖F/‖W‖F ≥ 1e-3; below that threshold the
update is at or under one f16 ULP and folding mostly destroys it.

RULE: At load, compute `‖Δ‖F/‖W‖F` per tensor; if it is < 1e-3 (or the base tensor is INT8 /
ConvRot), do not fold into the f16 buffer — either keep that adapter online for that tensor or
materialise an f32 side buffer — and never fold twice into the same f16 buffer without
restoring the pristine base first.

---

## Hop 3: How small a rank still carries a per-layer behavioural difference?

LOCATE: LoRA's own rank sweep says rank is nearly irrelevant on GPT-3: with Wq,Wv adapted,
WikiSQL is 73.4 / 73.3 / 73.7 / 73.8 / 73.5 at r=1/2/4/8/64 (±0.5) and MNLI-m is 91.3 / 91.4 /
91.3 / 91.6 / 91.4 (±0.1); the paper's explanation is rank deficiency — the r=4 delta's
directions are amplified 20× versus 2× at r=64, so a handful of directions carry the task
(https://arxiv.org/abs/2106.09685). Biderman et al. show the limit: on Magicoder IFT at epoch 4,
HumanEval is 0.358 (r=16), 0.417 (r=64), 0.498 (r=256) against full fine-tuning's 0.497, and
the full-fine-tuning perturbation has rank 10-100× larger than typical LoRA
(https://arxiv.org/abs/2405.09673). AdaLoRA's budget study is the per-layer version: at
0.08%/0.16%/0.32%/0.65% of parameters it allocates an *average* rank of 2/4/8 across layers
rather than a uniform rank, and gains most where the budget is tight
(https://arxiv.org/abs/2303.10512). The "Illusion of Equivalence" work adds the spectral
caveat: LoRA matrices contain "intruder dimensions" — new high-ranking singular vectors that
full fine-tuning does not create — and ranks ≤ 8 fit the task but generalise differently from
full fine-tuning (https://arxiv.org/abs/2410.21228).

AGAINST: A single global rank is wrong at H3's shapes. [measured] Truncating the shipped rank-64
PI3 delta to rank 16 retains 87.1% of its Frobenius energy on `attn.out_proj`, 94.6% on
`mlp.fc1`, but only 58.0% on `mlp.fc2` (77% at rank 32). So "rank 16 carries the behaviour" is
true for some matrices and false for others in the same block — and that is measured on a
step-distillation adapter, not on a per-position adapter, so the per-position number is
UNVERIFIED. Biderman's gap (0.358 vs 0.497) is the other end: small rank carries *a* behavioural
difference but not the full fine-tune's.

FOR: For the loop-student purpose the target is not "match a full fine-tune", it is "make one
physical block behave like depth k". That is a directional change, and rank 8-16 demonstrably
moves behaviour (LoRA Table 6 is flat from r=1 to r=64). The measured 87-95% retention on
out_proj/fc1 says rank 16 is enough there.

DECIDE: Rank is a per-matrix budget, not a global constant: 16 is defensible for out_proj and
fc1, 32 is the floor for fc2, and any matrix whose rank-16 truncation retains <90% energy must
be raised or its adapter retrained at the higher rank.

RULE: Keep `rank <= 0` auto-derivation from `A.count / in_dim` (already in `pi3_apply_lora`),
and add a load-time assertion that the folded Δ's energy retention versus the trained adapter is
≥90% per matrix, with an explicit per-matrix rank table (out 16, fc1 16, fc2 32) in
`h3vk2_wload_pick` rather than one rank for the block.

---

## Hop 4: What do sequential / depth-wise adapter designs do — per-layer adapters, and adapters applied per layer in layer-distillation students?

LOCATE: Houlsby adapters put two small modules per Transformer block at 3.6% of the model's
parameters; AdapterFusion shows that *composing* separately trained per-layer adapters is not
free — fusion with single-task adapters scores 82.49 on MNLI versus 84.32 for the single-task
adapter alone and 84.10 for full fine-tuning, and 89.47 vs 90.59 vs 90.87 on QQP
(https://arxiv.org/abs/2005.00247). MAD-X stacks a language adapter under a task adapter in
every layer and swaps the language adapter at inference, explicitly to keep the shared model
frozen (https://arxiv.org/abs/2005.00052). In distillation students the per-layer design is
standard: TinyBERT maps student layer m to teacher layer g(m)=3m, one student layer per three
teacher layers, and reaches 96.8% of BERT-base GLUE while being 7.5× smaller and 9.4× faster
(https://arxiv.org/abs/1909.10351); BERT-of-Theseus replaces modules progressively and keeps
98.3-98.4% of GLUE at 1.94× speed (https://arxiv.org/abs/2002.02925). The closest published
match to this plan is the Relaxed Recursive Transformer: one block repeated in a loop, plus
*depth-wise LoRA modules* at each loop position, with rank 512 and SVD initialisation, reaching
58.4% versus the original model's 58.6% after 60B uptraining tokens
(https://arxiv.org/abs/2410.20672).

AGAINST: None of these designs folds the per-layer adapter into the shared weights. Houlsby,
MAD-X and MoLE all keep adapters as separate modules and pay extra compute or extra passes;
AdapterFusion's numbers show that merging separately trained per-layer adapters can land below
the single-task adapter. In the recursive-transformer case the depth adapters are not a
post-hoc fold either — they are trained jointly with uptraining, and the published rank is 512,
not 16. Folding a per-layer adapter into one shared W also erases the layer's identity: in H3
the depth signal partly lives in `adaln_proj` (the adapters in this workspace carry
`blocks.N.adaln_proj.linear` LoRA over a 96,768-vector), which is a modulation path, not a
linear weight.

FOR: The mechanism is well established: one small per-depth module is enough to restore most of
the quality of a much deeper model, and the recursive-transformer result is exactly "one
physical block stands in for many depths". The 96.8%/98.3% distillation numbers say a per-layer
student can absorb a depth-specific function without copying weights.

DECIDE: Per-position adapters are a legitimate, published depth-specialisation mechanism, but
published systems keep them as separate modules and train them jointly; folding them into the
shared block is an inference optimisation nobody has validated at this scale.

RULE: Fold only the linear projections (qkv, out_proj, fc1, fc2) into the shared block; keep
every `adaln_proj` / modulation adapter as a per-position parameter that is never summed or
folded into W, because that is where the depth identity lives.

---

## Hop 5: Does anyone report training many small per-position adapters instead of one large fine-tune, and what does it cost?

LOCATE: The recursive-transformer line is the direct precedent: one block looped, depth-wise
LoRA at each position, rank 512, 60B uptraining tokens, 58.4% vs 58.6%, and SVD initialisation
of the adapters worth up to +6.5 points over zero init (https://arxiv.org/abs/2410.20672).
MoLE treats each layer of each trained LoRA as an expert with a learned per-layer gate and
trains only the gates, "resulting in minimal computational costs"
(https://arxiv.org/abs/2404.13628). LILAC trains one rank-64 adapter per concept for 1,000
steps each and composes them with exactly one adapter active at a time so identities never
interfere at the parameter level; inference cost is linear in the number of adapters — one
32.9 s pass on an H200 at 30 steps, 1536×512, so 2/3/4 subjects take 99/132/165 s, against a
one-time merge cost of up to ~15 minutes for gradient fusion (https://arxiv.org/abs/2607.04801).
At the other extreme, LoRA Land reports 310 task adapters over 10 base models (best average
0.756 vs GPT-4's 0.661) and serves 25 of them on one A100 (https://arxiv.org/abs/2405.00732).
Production multi-adapter serving measures the cost of not folding: the first adapter adds 66.1%
execution latency (23.6 s → 39.2 s), the second +3.0%, the third +10.7%
(https://arxiv.org/abs/2609.23321).

AGAINST: No paper reports 48 per-position adapters for a 50-block video DiT — that exact
configuration is UNVERIFIED. The costs that are reported are the ones this plan would pay:
(a) training is per-adapter, so 48 positions means 48 separate runs (LILAC's 1,000 steps per
concept is the cheap end; the recursive transformer needed 60B tokens of joint uptraining, not
48 independent runs); (b) one active adapter at a time costs one full pass per position
(LILAC: linear in N), and (c) folding removes the per-token cost only if each position has its
own folded copy — 48 × 770.7 MB = 37.0 GB at f16, impossible on 8 GB. The alternative,
fold-on-switch into one scratch block, costs 48 × 770.7 MB × 2 (read+write) = 74.0 GB of
traffic per step: 120 ms at 616 GB/s, 165 ms at 448 GB/s, 79 ms at 936 GB/s — 0.3-0.7% of the
23,423 ms step, not zero.

FOR: The bank itself is cheap — 71.6 M params, 143 MB f16 — and the switch cost is under 1% of
the step, so the design is affordable if it is implemented as fold-on-switch rather than as 48
resident copies. Per-position isolation also avoids the merge interference in Hops 1-2
entirely: only one delta is ever in W.

DECIDE: Build it as a per-position bank plus one scratch block, not as 48 folded copies, and
budget rank growth (fc2 at 32+, and expect the recursive-transformer result to push toward
higher rank if positions must reproduce real depth behaviour).

RULE: In `h3vk2_wload_pick`, load one pristine f16 block plus the 48 adapter pairs; at each
position boundary restore the base block from the pristine copy, add Δ_k in double, round once,
and assert the switch traffic budget (≈74 GB/step, ≈120-165 ms) — never allocate a folded block
per position.

---

## What is solid, what is thin

- Solid: the fold algebra and its f16 cost (LoRA 2021; 2611.32064; 2609.04526; measured here at
  3.8-5.5% of Δ). Sum-composition interference and its growth with adapter count (TIES, Pico,
  Audit). Rank is task- and matrix-dependent (LoRA Table 6; Biderman; AdaLoRA; measured fc2 at
  58% retention at rank 16). Depth-wise LoRA on a looped block is real and published, at rank
  512 (Relaxed Recursive Transformers).
- Thin / UNVERIFIED: interference between adapters trained for *consecutive loop positions*
  (no published measurement); 48-position banks in a video DiT (no published instance); the
  per-position rank-16 adequacy (proxy measured on a step-distillation adapter); f16 fold
  activation error measured on Gaussian activations, not real H3 latents.
- The one premise that does not survive: "applied once at load, so runtime cost can be zero"
  holds for one adapter per physical block, not for 48 positions sharing one block. The honest
  cost is either 37 GB of resident copies or ~120-165 ms per step of fold-on-switch.
