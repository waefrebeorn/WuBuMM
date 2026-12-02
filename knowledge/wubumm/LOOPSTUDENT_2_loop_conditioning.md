# Loop conditioning: how a looped model tells its twelve iterations apart

Five hops on the question: what makes one physical H3 block behave like twelve different depths?
Every claim below is a literature claim read at source (rung 1) or an author's own measurement
(rung 2). **Nothing here has been reproduced on this rig.** Arithmetic marked `[L0]` is mine, from
the constants in the project brief and the local checkpoint layout notes.

Rig constants used throughout (from the brief and `knowledge/wubumm/2026-12-01-h3-ncnn-vulkan-reference-dossier.md`):

| constant | value | source |
|---|---|---|
| block weights, INT8 | 385 MB | brief |
| step time | 23,423 ms | brief |
| GEMM issue time | 8.63 s | brief |
| unique blocks / loop positions | 4–8 / 48 | brief |
| rank-16 per-loop LoRA, all 48 | 320 MB | brief |
| AdaLN per block | 6 × 5376 = 32,268 floats (129,024 B) | `src/vulkan/adaln_h3.slang` |
| `adaln_proj.linear.weight` | [96768, 8] = 774,144 params = 3.1 MB fp32 | dossier §5 |

`[L0]` derived: 48 × 129,024 B = 6.19 MB of modulation vectors; 50 × 3.1 MB = 155 MB for every
teacher block's AdaLN projection; rank-16 LoRA on out/fc1/fc2 = 1,060,864 params = 4.24 MB fp32 per
loop, 203.7 MB for 48 loops (the brief's 320 MB implies qkv is adapted too, at 1.75M params/loop).

---

## Hop 1: Does a shared block need to be told which iteration it is in — and where must that signal enter?

LOCATE: Universal Transformers (Dehghani et al., arXiv:1807.03819, §2.1, Eqs. 5–7) add a fixed 2-D
(position, time) sinusoidal embedding to the block input at every step:
`A^t = LN((H^{t-1} + P^t) + MHSA(H^{t-1} + P^t))` with
`P^t_{i,2j} = sin(i/10000^{2j/d}) + sin(t/10000^{2j/d})`, and the same for cos. It carries **zero
learned parameters**. The reference implementation sets `act_max_steps = 2 × num_hidden_layers`,
which is **12** for the 6-layer base, with `act_epsilon = 0.01`, `act_loss_weight = 0.01`,
`act_halting_bias_init = 1.0`
(https://github.com/tensorflow/tensor2tensor/blob/master/tensor2tensor/models/research/universal_transformer.py).
LoopDiT (arXiv:2609.40305; write-up at https://wenhaochai.com/exps/loopdit.html) instead adds a
scalar `t_loop = 1 − k/(L−1)` through a 256-dim sinusoidal feature plus a 2-layer MLP (≈0.8M
params, **under 1%** of the model) into the adaLN condition of the shared blocks only, and reports
that **four of five** configurations improve by **1–2 FID** (one degrades) at ImageNet-256, 50k
samples, CFG 2.0, 240 epochs, against a DiT-B/4 baseline of 11.91.

AGAINST: Huginn / recurrent-depth (Geiping et al., arXiv:2502.05171, §3.1) explicitly tested a
step-conditioned core, `s_i = R_i(e, s_{i-1})` — "a core block that takes the current step as
input" — and report that it "interacts badly with path independence, leading to models that cannot
extrapolate." They also tested noise injection `s_i = R(e, s_{i-1}) + n` and found it did not help.
So a *learned per-iteration variant of the block* is not a free win, and any additive term placed on
the token stream of a frozen block moves its input off the distribution it was trained on.

FOR: The two results reconcile once the injection site is separated. UT's `P^t` is fixed, bounded
and zero-mean — no parameters, minimal distribution shift. LoopDiT's index enters the **modulation**
path, so the block's input statistics are untouched and only its affine parameters move; the same
weights become "L slightly different functions" without becoming L different blocks. LoopFormer
(arXiv:2602.11451) conditions each loop on continuous `(t, Δt)` rather than a discrete index and gets
elastic depth from it, which is the continuous generalization of the same site.

DECIDE: CLOSED — the iteration signal belongs in the conditioning/modulation path, never as a
learned additive term on the token stream of a frozen block.

RULE: Pass the loop index as a push constant into `adaln_prep`/`adaln_h3` and add an 8-float code
`e_loop[k]` to the 8-dim timestep vector **before** the `8 → 18·H` projection; `x` is never touched.
Budget: 48 × 8 × 4 B = 1,536 B total. With no trained code, write zeros — the loop is then exactly
the frozen block, which is the safe default and makes the ablation free.

TRAINING: fixed sinusoidal coordinate — none. Learned loop MLP (LoopDiT's 0.8M) — needs training.
Zero code — none, and it is the control arm.

---

## Hop 2: FiLM / AdaLN modulation — how much does it actually cost to vary one block twelve ways?

LOCATE: FiLM (Perez et al., arXiv:1709.07871) applies a feature-wise affine transform
`γ_c · F_c + β_c` conditioned on an arbitrary input, i.e. 2 parameters per feature channel per layer.
DiT (Peebles & Xie, arXiv:2212.09748, §3.2) replaces the fixed LayerNorm affine with six regressed
vectors per block — `shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp` — and
adaLN-Zero initializes the gate MLP to output zero so that every block starts as the identity. H3
already has exactly this layout: `adaln_h3.slang` documents the 32,268-float buffer as
`[0,5376) shift_msa, [5376,10752) scale_msa, [10752,16128) gate_msa, [16128,21504) shift_mlp,
[21504,26880) scale_mlp, [26880,32268) gate_mlp`, and the gates are marked "unused for now" in the
shader while the CPU path applies them at the residual add (`src/wubumm_h3block.c:176` and `:190`).

AGAINST: adaLN is the one conditioning mechanism DiT notes is "restricted to apply the *same
function* to all tokens" — so per-loop modulation can vary the block across iterations but can never
implement per-token depth or per-token exit. It also does nothing for a frozen block unless the
modulation vectors themselves carry real per-depth information; random per-loop modulation is just a
random perturbation, not a new depth.

FOR: LoopDiT measures the loop-index-to-adaLN route at 1–2 FID (four of five configs) for 0.8M
params; LoopMoE
(arXiv:2606.04438) introduces "IterAdaLN", a modulation signal conditioned on the loop index
specifically to "resolve weight-sharing symmetry". The decisive local fact is stronger than either:
H3's per-block AdaLN is `W_b · te(t) + bias_b` with `W_b` of shape [96768, 8] — **774,144 params,
3.1 MB fp32 per block** (dossier §5). The teacher's 50 blocks therefore already carry 50 distinct,
exact per-depth modulation projections, and all 50 together are **155 MB fp32 / 77.5 MB bf16** —
half the size of the proposed 320 MB of per-loop LoRA.

DECIDE: CLOSED — per-loop AdaLN is the cheapest and most faithful conditioning axis available, and
it can be taken from the teacher rather than trained.

RULE: Keep the 50 teacher `adaln_proj.linear.{weight,bias}` tensors resident (155 MB fp32) and have
loop `k` read the projection of the teacher block it stands in for, `mod_k(t) = W_adaln[j(k)]·te(t) +
b[j(k)]`. This costs 18·H×8 ≈ 774k MACs per block per step (≈1.9 G MACs per 49-step take, per the
dossier's own count) and zero training. If 155 MB is unacceptable (bf16 halves it to 77.5 MB), fit
`δ_k ∈ R^8` by least squares so `W_shared·(te + δ_k) ≈ mod_teacher_j − mod_shared`: 8 unknowns
against 96,768 equations, one 8×8 normal-equation solve per loop, 48 solves total, pure C11. That fit
is only approximate — it can express deltas solely in the 8 directions `W_shared` spans — so treat it
as the budget fallback, not the default. Enable `gate_msa`/`gate_mlp` — they are already in the
buffer the shader binds.

TRAINING: none for teacher-indexed AdaLN or the 8-float least-squares fit. A learned modulation MLP
(LoopDiT's route) needs training and buys nothing extra here because the teacher's own projections
are available.

---

## Hop 3: Per-loop LoRA — is it necessary, and what should initialize it?

LOCATE: Relaxed Recursive Transformers (Bae et al., arXiv:2410.20672) add one LoRA per loop
position, initialized by **truncated SVD of the residual** between the original layer weights and the
shared (averaged) weights, then uptrain everything. With 2 looping blocks and rank 512 they recover
58.4% vs 58.6% for full-size Gemma 2B; SVD init is worth up to **+6.5 points** over zero init, and
they report a Pareto frontier in rank rather than a threshold.

AGAINST: "Closing the Loop" (arXiv:2610.00673, §4.4) tests independent **rank-32** LoRA per recurrent
step and finds "little benefit": later-step gains nearly match the shared model, benchmark
differences stay **within two points**, neither variant consistently ahead, shared model used by
default. In their unsmoothed run, rank-8 stepwise LoRA let the exit gate drop the middle exit and its
loss rose to **about 10 nats**. Retrofitting (arXiv:2608.11233) installs recurrence with a **rank-16**
adapter that is **weight-tied across iterations** (6.01M forward-active params vs 180.6M for
full-block), and finds the small budget "slightly preferable through depth 11" — full-block
unfreezing only wins for far-horizon extrapolation. Per-loop adapters are therefore optional in the
published record, and can actively destabilize an exit gate.

FOR: The Relaxed result is the one that fits this project, because our "shared block" is an average
of real teacher blocks and the residual `W_j − W_shared` is exactly the information the averaging
threw away. That delta is computable from the frozen checkpoint with no gradients at all: a rank-16
truncated SVD costs `2·m·n·16` FLOPs per matrix, `[L0]` **8.63 GFLOP per loop** across out/fc1/fc2,
**0.414 TFLOP for all 48** — seconds to a minute on CPU. Rank 16 is 0.8% of the 2048-dim Gemma rank
that was needed to match a full model, so treat it as a first rung, not a destination.

DECIDE: CLOSED — per-loop LoRA is justified only when its delta is `SVD(W_teacher_j − W_shared)`;
random-init or zero-init per-loop LoRA is not supported, and tied adapters are the published default.

RULE: At load, for each loop `k` mapped to teacher block `j`, compute `Δ = W_j − W_mean` in fp32,
truncate to rank r, store `B_k` [out×r] and `A_k` [r×in], and apply on the **activation** side
(`y = Wx + B(Ax)`), never folded. `[L0]` Folding is impossible at 12 loops: 48 folded copies ×
385 MB = **18.5 GB**, and even one block folded 12 ways is 4.62 GB. Activation-side rank-16 costs
**0.39%** of the adapted GEMM MACs. Keep `pi3_apply_lora` for the single-adapter path; the per-loop
path needs a separate delta store keyed by (block, loop, tensor).

TRAINING: SVD init — none (closed form from the checkpoint). Making the adapters *optimal* — needs
uptraining/distillation on teacher latents. Tied rank-16 adapter — needs training.

---

## Hop 4: Depth-wise gates and residual scaling — what keeps twelve loops from diverging?

LOCATE: Loop-µP (Wang et al., arXiv:2606.18524) shows the mechanism precisely: at initialization,
distinct layers add nearly uncorrelated increments so the residual sum grows as `√L`, but a **shared**
layer adds positively correlated increments every loop, so the sum grows **linearly in N**. For one
layer looped N times they prove that multiplying the residual branch by **1/N** while keeping the
learning rate independent of N is the only parameterization with both a stable forward pass and
maximal residual-stream updates. ReZero (arXiv:2003.04887) uses `x_{i+1} = x_i + α_i F(x_i)` with
`α = 0` at init, trains 1,000-layer fully connected nets and 120-layer Transformers, and makes a
12-layer Transformer converge **56% faster** on enwiki8. Looped-DiT (arXiv:2609.40305) finds naive
looping degrades because of "unregulated attention updates that progressively erode local
information" and adds token-dependent, head-wise self-modulating attention gates.

AGAINST: ReZero's `α = 0` and adaLN-Zero's zero gate both rely on **training** to move the gate off
zero; a frozen block has no such gradient, so copying either initialization freezes the model at the
identity. 1/N is also not free in function space: twelve applications of `(I + F/12)` compose to
`≈ e^F` (`[L0]` `(1 + 1/12)^12 = 2.613`), which is a different operator from `F` applied once — it is
better conditioned, but it is not the teacher's function and must be validated against the oracle,
not assumed.

FOR: 1/N is closed-form, derived at initialization, and costs one scalar multiply per residual add —
or nothing at all if folded into `out_proj`/`fc2`. H3's gate slots are already resident in the
32,268-float AdaLN buffer and already applied on the CPU path, so per-loop gate scalars need no new
tensor and no new shader branch. Looped-DiT's gates and UpLoop's (arXiv:2610.25004) hidden-wise
"gated residual writes on the extra loops" both confirm that the gate is where looped models are
stabilized in practice.

DECIDE: CLOSED — scale the looped residual branch by 1/N at load and use the existing
`gate_msa`/`gate_mlp` slots as per-loop scalars initialized to 1.0, never 0.

RULE: Fold `1/N` into the output projections (`W_out ← W_out/N`, `W_fc2 ← W_fc2/N`) so the runtime
pays nothing; at N = 12 that is 8.33% per loop (−21.6 dB). Then set `gate_msa[k] = gate_mlp[k] = 1.0`
for all k as the starting point and let the teacher-indexed AdaLN (Hop 2) supply the variation.
Verification gate, using the existing per-gate dumps: RMS of the residual stream at loop 12 must stay
within [0.5, 2]× of loop 1, and the latent must not collapse to a fixed point before loop 8.

TRAINING: 1/N scaling — none. Per-loop gate scalars at 1.0 — none. Learned gates (ReZero/adaLN-Zero/
Looped-DiT style) — need training and are the wrong default for a frozen block.

---

## Hop 5: Adaptive or variable loop counts — what is a real exit criterion here?

LOCATE: UT-ACT halts per position on a scalar halting probability with threshold `act_epsilon = 0.01`
and cap `act_max_steps = 2 × depth` (= 12 for the 6-layer base), with an `act_loss_weight` of 0.01.
PonderNet (arXiv:2107.05407) makes halting a proper distribution: `λ_n` is the conditional halt
probability, `p_n = λ_n ∏_{j<n}(1 − λ_j)`, expected steps `Σ n·p_n`, regularized by KL to a geometric
prior with mean `1/λ_p`. Mixture-of-Recursions (arXiv:2507.10524, 135M–1.7B) routes per token with a
lightweight router and an expert-choice top-k budget sequenced `N_r/N_r, …, 1/N_r`, caching KV only
for still-active tokens. Huginn exits per token on the **KL between successive states with a fixed
threshold of 5×10⁻⁴**, and reports compute saturating at **8–12 iterations zero-shot**, ~20 with one
example, ~32 with 25–50 examples. ELT (arXiv:2604.09168) gets any-time inference at L = 2…10 from a
single training run only via intra-loop self-distillation.

AGAINST: Every learned halting mechanism above needs a trained head, and the training itself is
fragile — "Closing the Loop" documents exit-gate collapse and needs ε = 0.05 smoothing so that with
T = 3 every step retains at least 0.0167 loss weight. Per-token routing is also the wrong shape for
this engine: MoR's savings come from skipping tokens in attention and KV, whereas a dense 5376-wide
INT8 GEMM that is already **issue-bound at 8.63 s** does not get faster by dropping 20% of rows.
And more loops is not monotonically better — but the ceiling is soft: LoopDiT's loop-count curve at
**80 epochs** peaks near ten loops and falls (FID 15.54 at 10, 16.14 at 12, 16.78 at 20), while the
same 10-loop configuration at **240 epochs** reaches **8.84**, so much of the reversal is
budget-limited rather than a property of the loop; their 16-loop full-budget run is unfinished.

FOR: A **global, step-level** exit needs no head and no router: compare the latent before and after a
loop and stop when the update is small relative to the state. Huginn's KL threshold is exactly this
shape of criterion and is applied post hoc to a frozen model; the only thing that must be calibrated
is the threshold, and this project can calibrate it from the 50 teacher blocks rather than guess:
compute `‖h_{l+1} − h_l‖ / ‖h_l‖` across the teacher's 50 blocks on real prompts and take a low
percentile as τ. The per-block and per-gate dumps that already exist make this a measurement, not a
modeling choice.

DECIDE: CLOSED — implement a global step-level exit on relative latent change, not per-token halting;
keep 12 as the ceiling and expect saturation somewhere in 8–12.

RULE: After each loop compute `r_k = ‖x_k − x_{k−1}‖₂ / ‖x_k‖₂` over the latent (one reduction, well
under 1% of a block's cost) and exit when `r_k < τ` or `k = 12`, with τ set to the 10th percentile of
the teacher's own adjacent-block ratio measured on the same prompts. Log `r_k` and the running cosine
to the existing per-gate dump so the 12× claim is a measured curve, not an assertion.

TRAINING: global latent-delta exit — none (threshold calibration only). ACT/PonderNet halting heads,
MoR routers, ELT-style elastic depth — all need training.

---

## What needs training, and what runs on a frozen block

| mechanism | frozen-block viable? | cost on this rig | evidence rung |
|---|---|---|---|
| fixed sinusoidal loop/position code (UT `P^t`) | yes, zero params | 0 B | 1 |
| 8-float per-loop code in the AdaLN input | yes if zero; fitted closed-form | 1.5 KB total | 1 + `[L0]` |
| teacher-indexed `adaln_proj` per loop | **yes, exact, no training** | 155 MB fp32 / 77.5 MB bf16 | 1 + local layout |
| 8-float LS fit to teacher modulation | yes, closed form | 1.5 KB + 48 solves | `[L0]` |
| per-loop LoRA, SVD-initialized from `W_j − W_mean` | init yes; optimal no | 204 MB fp32 at rank 16 (out/fc1/fc2) | 2 |
| per-loop LoRA, zero/random init | not supported | same | 1 (negative) |
| tied rank-16 adapter across loops | needs training | 6.01M params (published) | 2 |
| residual branch × 1/N | **yes, closed form** | 0 B (folded) | 1 |
| per-loop gate scalars at 1.0 in `gate_msa/gate_mlp` | **yes, already resident** | 0 B | 1 + local layout |
| learned gates (ReZero / adaLN-Zero / Looped-DiT) | no | — | 2 |
| global latent-delta exit | yes, needs τ calibration | one reduction per loop | 1 |
| ACT / PonderNet halting head | no | — | 2 |
| per-token router (MoR) | no, and the GEMM would not speed up | — | 2 |

## The build order these five hops imply

1. **Free, no training:** fold `1/N` into `out_proj`/`fc2`, keep the 50 teacher `adaln_proj`
   tensors (155 MB) indexed by loop, set both gates to 1.0, log the per-loop latent ratio.
   This is the whole "one block, twelve depths" hypothesis tested at zero training cost.
2. **If cos stalls above the gate:** add per-loop LoRA at rank 16 initialized by SVD of
   `W_j − W_mean`, applied on the activation side. Do not fold; 48 folds is 18.5 GB.
3. **Only if 1 and 2 both fail:** train the 0.8M loop embedder, then a halting head. By then the
   measured curve will say whether the depth is missing or the conditioning is.

## What would falsify this

- If teacher-indexed AdaLN plus 1/N lands at cos ≥ 0.999 against the teacher latent, per-loop LoRA is
  unnecessary and the 320 MB is saved — the single most valuable measurement in the plan.
- If the per-loop latent ratio `r_k` flattens before loop 8, the extra loops are buying little at
  this training budget — the published shape of that failure is LoopDiT's 80-epoch curve, though
  their 240-epoch recheck shows the ceiling moves with budget, so measure before concluding.
- If enabling the gates at 1.0 changes nothing but enabling them at 0.5 improves the latent, the
  block is being over-driven and the 1/N fold is mis-scaled — check the fold before adding adapters.

## UNVERIFIED / thin

- Every published number above is the author's, on their model and hardware. None was reproduced
  here; no local forward has been run with any of these mechanisms.
- `[L0]` figures assume the engine's stated shapes (H=5376, IH=7168, FD=14336, 385 MB INT8/block)
  and are arithmetic, not measurements.
- The 155 MB teacher-AdaLN figure assumes 50 blocks × 774,144 params × 4 B and that all 50
  `adaln_proj` tensors are present and fp32-loadable; the checkpoint may store them f16 (halves it).
- LoopDiT's FID deltas are from a single write-up: 1–2 FID on four of five configs, 240 epochs;
  the loop-count reversal is an 80-epoch curve whose own 240-epoch recheck (8.84 at 10 loops vs
  15.54 at 80 epochs) says it is largely budget-limited. Treat the sign as reliable, the magnitude
  as provisional, and the "ten-loop ceiling" as unresolved.
- The claim that per-loop AdaLN is "exact" holds for the modulation only. The block's *weights* are
  still an average of 50 blocks, so the conditioning is right while the operator is approximate.

## Sources

- Dehghani et al., *Universal Transformers*, arXiv:1807.03819 — https://arxiv.org/html/1807.03819
- tensor2tensor UT hparams — https://github.com/tensorflow/tensor2tensor/blob/master/tensor2tensor/models/research/universal_transformer.py
- Geiping et al., *Scaling up Test-Time Compute with Latent Reasoning*, arXiv:2502.05171 — https://arxiv.org/html/2502.05171v1
- Peebles & Xie, *DiT*, arXiv:2212.09748 — https://arxiv.org/html/2212.09748
- Perez et al., *FiLM*, arXiv:1709.07871 — https://ar5iv.labs.arxiv.org/html/1709.07871
- Bae et al., *Relaxed Recursive Transformers*, arXiv:2410.20672 — https://arxiv.org/html/2410.20672v3
- Marchenko et al., *Closing the Loop*, arXiv:2610.00673 — https://arxiv.org/html/2610.00673
- *Retrofitting Recurrent Depth into a Pretrained Language Model*, arXiv:2608.11233 — https://arxiv.org/html/2608.11233
- Wang et al., *Loop-µP*, arXiv:2606.18524 — https://arxiv.org/pdf/2606.18524
- Bachlechner et al., *ReZero*, arXiv:2003.04887 — https://arxiv.org/html/2003.04887
- Banino et al., *PonderNet*, arXiv:2107.05407 — https://arxiv.org/html/2107.05407
- Bae et al., *Mixture-of-Recursions*, arXiv:2507.10524 — https://arxiv.org/html/2507.10524v3
- *Looped Diffusion Transformer*, arXiv:2609.40305 — https://arxiv.org/html/2609.40305
- LoopDiT write-up (Chai) — https://wenhaochai.com/exps/loopdit.html
- *ELT: Elastic Looped Transformers*, arXiv:2604.09168 — https://arxiv.org/html/2604.09168
- Jeddi et al., *LoopFormer*, arXiv:2602.11451 — https://arxiv.org/html/2602.11451
- *LoopMoE*, arXiv:2606.04438 — https://arxiv.org/html/2606.04438
- *UpLoop*, arXiv:2610.25004 — https://arxiv.org/html/2610.25004
