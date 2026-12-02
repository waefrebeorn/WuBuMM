# Looped transformers 2: the newest work (Sep–Dec 2026), five hops

Question driving this pass: the loop hypothesis says one or a few shared blocks make weights resident and
kill the 19.25 GB/step stream. Part 1 (`LOOPED_TRANSFORMERS_1_fundamentals.md`) established that looping is
a checkpoint property, not an inference switch. This pass asks only what has been published since
September 2026 — and above all in the week of 23 Nov – 1 Dec 2026 — about looped and recurrent-depth
models, and what each finding changes in a C11 + Vulkan H3 engine.

Local anchor (measured, RTX 2080 SUPER 8 GB, 448x256, one step, byte-identical latent a8e6515d):
23,423 ms/step = GEMM 8.63 s (4.06 of 11.15 TFLOP/s, issue-bound) + 550 buffer copies 1.55 s at
13.12 GB/s + INT8 dequant 0.88 s + 12.36 s unaccounted (dispatch/idle). 50 distinct blocks x 385 MB =
19.25 GB INT8; block-LRU hit rate 0.0%, reuse distance exactly 50.

Evidence rungs: 1 = abstract or post claim, 2 = paper body / official config / released checkpoint,
3 = reproduced on this rig. Nothing below is rung 3; no looped checkpoint has been run locally. Items whose
date, parameter count or number could not be confirmed from a primary page are marked UNVERIFIED.

Sources searched: arXiv title and abstract listings (`arxiv.org/search`, announcement-date order, 435
distinct hits across 10 queries), arXiv abs pages for 48 papers, Hugging Face daily-papers API by date,
huggingface.co paper pages, research.google blog index for 2026, X posts via the syndication endpoint, and
the MiniMax H3 model card. arXiv's Atom API returned HTTP 403 from this host for the whole session; all
arXiv data here came from the HTML listings and abs pages instead.

## The week is real: a census, not an impression

Papers with `looped|looping|recurrent|recurrence|weight-tied|depth-recurrent` in the *title* on arXiv,
ML-relevant only, grouped by submission week (from the arXiv listing pages):

| week beginning | papers |
|---|---|
| 7 Sep 2026 | 1 |
| 14 Sep | 1 |
| 21 Sep | 1 |
| 28 Sep | 4 |
| 5 Oct | 3 |
| 12 Oct | 3 |
| 19 Oct | 4 |
| 26 Oct | 3 |
| 2 Nov | 2 |
| 9 Nov | 3 |
| **23 Nov** | **20** |
| 30 Nov (to 1 Dec) | 7 |

That is a 5–20x step change in weekly volume, not a trend: 27 looped/recurrent-titled ML papers appeared
between 23 Nov and 1 Dec, against 1–4 per week for the preceding three months. The 23 Nov week alone
contains LoopTitan,
Mixture-of-Loops, LoopFold-class inference papers, four KV/decoding papers, two looped-diffusion papers,
the matched-budget MoE scaling study, and the survey. The user's "huge week" is confirmed by listing
counts; it is not a vibe.

## Hop 1: Has anyone looped a video or diffusion model that does not fit in VRAM — and is H3 itself looped?

LOCATE: The newest looped generative work is real and widening. Distill to Loop turns a pretrained SD3-medium
into a looped student that "matches the teacher ... with two to four loops" at "about 37% of the teacher's
parameters" and, at two loops, "about 58% of the teacher's compute" (submitted 24 Nov 2026,
https://arxiv.org/abs/2611.31977). Loop4D runs a "Dual-Stream Looped Diffusion Transformer" with "shared
Transformer weights" for 4D video/robotics world modeling (submitted 25 Nov 2026,
https://arxiv.org/abs/2611.34199). LoopCache (Loop-DiT caching) reports "3.5x and 4.8x speed-ups" while
keeping "over 99% of the original average score" (submitted 1 Dec 2026, https://arxiv.org/abs/2612.02451).
VLoop loops only "the hidden states of the question and a few latent slots" against cached video frames, so
"each additional loop increases reasoning depth while adding only 1.2% to inference FLOPs" and answers "5x
faster than text-CoT" (submitted 30 Nov 2026, https://arxiv.org/abs/2611.40542).

AGAINST: H3 is not looped, and nothing in the newest literature loops a model of this size or modality mix.
The official model card states "H3-Omni-Transformer is a 33B-parameter dense, single-stream Transformer,
with approximately 13B parameters residing in AdaLN-related branches" and, for scalability, "a relatively
simple Transformer block design" — no weight tying, no recurrence, no loop index
(https://huggingface.co/MiniMaxAI/MiniMax-H3/raw/main/README.md, §H3-Omni-Transformer). Our own 0.0% LRU
hit rate over 50 blocks is the same fact measured from the other side: 50 distinct working sets, reuse
distance 50. An arXiv search for MiniMax-H3 returns no architecture paper at all, and no looped-video paper
exceeds ~1.5B parameters: Loop4D and VLoop report no parameter count in their abstracts (UNVERIFIED),
Distill to Loop's student is ~0.74B (37% of SD3-medium's ~2B), LoopCache's base DiT is unstated
(UNVERIFIED). None targets 2K, 15 s, 24 fps, or joint audio. The looped-diffusion papers also measure FID
and benchmark score, never bytes moved: 0 of the 48 abstracts I read mention PCIe, VRAM, bandwidth, DRAM or
offloading.

FOR: The shape transfers even if the scale does not. Two independent 30 Nov papers converge on the same
asymmetry: the *conditioning* stream needs one pass and the *generated* stream needs many. MoLo unties depth
per modality and finds "the generated modality improves with more loops, whereas the conditioning modality
needs at most one" (188M trainable parameters, beats 13 of 15 published text-to-image generators including
all four above 6B, using "under 3% of their parameters"; submitted 30 Nov 2026,
https://arxiv.org/abs/2611.41582). VLoop is the same pattern at the token level. LoopREG shows test-time
depth is usable on a frozen diffusion checkpoint: one extra inference visit improves SiT-B/2 FID "from 14.71
to 5.34 with unchanged weights" (submitted 13 Oct 2026, https://arxiv.org/abs/2610.17877) — but only when
the recurrence was supervised during training, which is exactly what H3 lacks.

DECIDE: There is no looped video model at H3's scale and no looped H3; the newest work loops image/4D/robotics
DiTs whose sizes are stated run 0.19B (MoLo) to 0.74B (Distill to Loop's student), and H3 looping would be a
retrained checkpoint, not an inference mode.

RULE: Keep the 50-block stream as the shipping path and do not add a "re-run block k" fast path. The only
loop-shaped option allowed in the engine is a checkpoint swap whose per-block weights pass cos >= 0.999 on
the reference latent, and that path must be built for B <= 8 unique blocks (3.08 GB INT8 / 6.16 GB f16),
because B = 8 is the largest set that fits the 6.8 GB budget alongside KV.

## Hop 2: Does the newest matched-budget evidence say looping buys quality — or is the gain something else?

LOCATE: LoopTitan is a direct attack on the looped-MoE gain, with released controls. "Using matched
non-revisit controls, we find that parameter revisit itself buys almost nothing"; a non-revisit control
"retains all the gain", and "most comes from network shape, and the rest from residual scale", where that
scale "acts as a lower learning rate on revisited layers" and "disappears under Muon". Beyond matched
budgets, "a deeper standard MoE at equal parameters and compute obtains 90.2% of that gain under Muon"
(submitted 25 Nov 2026, 45 pages, https://arxiv.org/abs/2611.34821). The released checkpoint makes the real
shape concrete: `num_visits: 2`, `num_experts: 88`, `top_k: 8`, `num_kv_heads: 1`, 18 layers, 1.3B total /
0.2B active params, 17 checkpoints, MIT (config at
https://huggingface.co/NaturalScale/LoopTitan-Looped-1.3B-A0.2B-Muon/raw/main/config.json, created
16 Nov 2026).

AGAINST: The positive matched-budget results are all training-side or optimizer-side. SMELT loops "the middle
half of layers twice" at up to 54B non-embedding parameters and saves "6.8–18.0% of training FLOPs on the
compute-optimal frontier" — a training saving (submitted 1 Sep 2026, v3 11 Sep 2026,
https://arxiv.org/abs/2609.01343). The 26 Nov matched-budget study gets "+1.16 and +2.29 percentage points"
on 69B MLA and 51B KDA MoE models after 1T tokens, with "a single-pass Core depth of 25%-35% of the total
unrolled depth" and the saved parameters "reallocated into extra routed experts" — a parameter-allocation
result, not a speed one (https://arxiv.org/abs/2611.34276). Loo-P finds sharing helps vision (34.6% fewer
parameters at matched encoder compute in 3D reconstruction, 45% in text-to-image) but in language "narrows
but does not close the gap to independent layers" (submitted 26 Nov 2026,
https://arxiv.org/abs/2611.36567). The 26 Nov survey states the general form: "reductions in recurrent
computation do not necessarily translate into practical efficiency gains"
(https://arxiv.org/abs/2611.35712).

FOR: Even after LoopTitan's deflation, the *bytes* result stands untouched, because LoopTitan never measures
a model that does not fit. Its control shows the quality gain is reachable without revisit; it says nothing
about a 33B dense model streamed over PCIe, where revisit is the only mechanism that turns 50 distinct
19.25 GB into a resident 3.08 GB. The matched-budget paper also supplies the one number our design needs:
a looped core of "25%-35% of the total unrolled depth" is competitive, i.e. 13–17 unique blocks standing in
for 50 at equal quality — the same band as our B <= 8–17 residency table.

DECIDE: On quality, the newest matched-budget evidence says looping is largely an optimizer and shape effect;
on bytes, it is still the only lever, and the two ledgers must be argued separately.

RULE: Every loop experiment must report two numbers with separate pass/fail lines — `bytes_per_step` and
`block_evals_per_token` — and no quality paper may be cited as speed evidence. Concretely: a bench that
asserts (a) bytes_per_step <= 3.08 GB for B = 8, (b) block_evals = loops x B, (c) step time, in three
columns, so a shape change cannot be smuggled in as a loop win.

## Hop 3: Can loop count be decided per token or per step — and does that remove block passes?

LOCATE: Per-token halting is now measured, not hypothesised. On a 135M depth-recurrent model the recurrent
state "converges to a per-token fixed point": mean successive-output KL falls "from 3.9e-1 at the second loop
to 8.5e-6 by the sixteenth", "the median token converges by loop six", and "approximately 10 percent of
tokens continue to update at the training-mean depth of eight"; a training-free halt rule "attains uniform
depth-8 quality at 4.94 average loops (a 38 percent reduction in average depth)" (submitted 15 Jul 2026,
https://arxiv.org/abs/2607.14427). SwiftLoop freezes latent positions per token and reports "measured
inference acceleration" over fixed-loop inference (submitted 23 Nov 2026,
https://arxiv.org/abs/2611.31481). CHASE halves recurrent steps on a looped Mamba/hybrid and gets speedups
"once the prefill is compute-bound" (v1 11 Jul 2026, v2 2 Sep 2026, https://arxiv.org/abs/2607.10110).
Accordion's middle budget "captures 89% of this gain using half as many additional layer executions" across
five budgets on a 6B-A0.5B MoE (submitted 23 Oct 2026, https://arxiv.org/abs/2610.32492). MoLo's per-modality
depth grid is the same idea at stream granularity: conditioning gets one loop, generation gets many.

AGAINST: The strongest per-token result refuses to claim a speedup: "We report average depth as a FLOP proxy
with a three-point wall-clock bracket rather than a realized speedup, make no FLOP-matched parity claim"
(same paper). SwiftLoop's and CHASE's numbers are not in their abstracts (UNVERIFIED: no percentage, no
hardware). And the mechanism does not survive contact with our bottleneck: halting a token removes M rows
from a GEMM, but the 385 MB block still has to cross the bus for the tokens that did not halt, so with 50
distinct blocks a 38% reduction in average depth saves GEMM rows and KV rows, not one byte of the 19.25 GB
stream. The survey's line — reductions in recurrent computation do not necessarily translate into efficiency
gains — is precisely this.

FOR: Once B <= 8 and weights are resident, per-token halting becomes a direct cut in block-evals, which is
then the dominant term: at B = 8 and 6 loops the model does 48 block-passes per token, and a 38% depth cut
takes that to ~30. It also cuts KV rows, which is the term that grows with loops (see Hop 4). And the halt
signal is cheap and local: the loop-update norm the LoopCache authors use for warm-up ("monitors the loop
update, i.e. the total change made by the loop passes, and ends once this update settles") is the same
statistic, already computed for free if the loop writes its delta.

DECIDE: Adaptive depth is a loop-and-row budget tool that pays only after residency; before residency it is a
FLOP-proxy win that leaves the transfer term untouched.

RULE: Implement halting as a row mask plus a loop counter, never as a block skip: pad M up to the cooperative-
matrix tile (16 rows for f16 16x16x16) instead of shrinking below it, carry `settled_streak` and require two
consecutive settled passes before a row drops out, and log `avg_loops` next to `block_evals` so the FLOP proxy
can never be reported as a wall-clock result. Halt thresholds are per-model constants in a config file, not
in the shader.

## Hop 4: Which measured inference speedups from looping exist — and does any of them touch the transfer term?

LOCATE: Ten papers this quarter report loop-side inference numbers on real hardware.

- "Towards One-Loop Inference for Looped Language Models": keeping only the first and final loops "lowers
  WikiText-2 loss and yields around a fivefold GPU forward speedup over the original twelve loops"; across
  four architectures "at most two loops bring accuracy within three percentage points of the three-loop
  baseline in all 12 settings, with a 1.34–1.50x GPU forward speedup on text continuation" (v1 27 Nov 2026,
  v2 1 Dec 2026, https://arxiv.org/abs/2611.37142).
- "Speculative Loop": native self-speculation, "mean vLLM speedups are 1.85x on Huginn, 1.93x on Parcae, and
  1.83x on Ouro using full-recomputation verification, with target depths from 4 to 32", three checkpoints,
  four benchmarks (submitted 1 Dec 2026, https://arxiv.org/abs/2612.00989).
- "LoopCache" (self-speculative decoding): "average 10.25x and 14.56x speedup over WFD and LoopSpec", and its
  own diagnosis of the cost: batching tokens from different loops "loads up to Rx the KV cache per step,
  severely amplifying memory traffic" (submitted 18 Nov 2026, https://arxiv.org/abs/2611.24301).
- "LoopFold": 1.4B model, nine-loop vanilla replaced by "five sequential stages", "reduce decoding latency by
  46%", average zero-shot 53.41% -> 56.38% across eight tasks (submitted 26 Oct 2026,
  https://arxiv.org/abs/2610.35556).
- "RAMP": mixed precision across recurrent depth, "up to 1.16x end-to-end first-prefill speedup on an NVIDIA
  H100, corresponding to a 13.9% latency reduction" (submitted 9 Oct 2026, https://arxiv.org/abs/2610.13041).
- "Loop-PP": pipeline schedule for the cyclic stage graph, "bit-identical to a single-stage reference",
  "lowers peak memory by as much as 32.8%", throughput "+12.7%" on 8B–60B MoE (submitted 23 Nov 2026,
  https://arxiv.org/abs/2611.30581).
- "LoopPrune": at "30% structured parameter pruning" the Looped-DiT retains "93.14%" of dense accuracy;
  pruned SDXSv3 cuts "peak allocated GPU memory by 34.36-44.64%" and "accelerates denoising 1.46-1.74x"
  (v1 17 Nov 2026, v2 24 Nov 2026, https://arxiv.org/abs/2611.22757).
- "LoopAhead": training-free self-speculative gridless decoding, "average speedups of 3.75-7.97x over SGLang
  autoregressive decoding under greedy generation", six models, five benchmarks (submitted 29 Nov 2026,
  https://arxiv.org/abs/2611.40037).
- "FlyingStart": a linear warm start fitted in closed form on the frozen model for "under 5% of one loop",
  giving "14-19% fewer decoding layers", "16-18%" batched throughput in two serving engines, and "a further
  10-14%" on top of self-speculative decoding on Huginn-0125 (submitted 25 Nov 2026,
  https://arxiv.org/abs/2611.34492).
- "Intelligence per Iteration": seven looped models on 47 devices, "FLOP estimates miss the cost by up to
  97x", and "94 of our 280 builds run without error yet compute wrong answers" (submitted 29 Nov 2026,
  https://arxiv.org/abs/2611.39471).

AGAINST: Not one of these numbers is a streaming number. Every measurement is on a card where the weights are
already resident (H100, vLLM, SGLang, 8-GPU pipelines); none reports bytes moved; 0 of 48 abstracts mention
PCIe or offloading; and the two papers that do discuss memory traffic discuss the *KV* term. Their speedups
come from doing fewer loops or batching loop stages, and on our engine the loop count is not the transfer
driver — one step over 50 distinct blocks costs 19.25 GB at 13.12 GB/s = 1.47 s (measured 1.55 s) no matter
how many loops the architecture nominally has. The theoretical ceiling for perfect residency without touching
GEMM is 2.43 s of 23.42 s = 10.4% (transfer 1.55 + dequant 0.88), so "loop caching" alone cannot deliver a
1.85x or 5x on this rig. Also, LoopCache's R× KV amplification runs the other way from us: more loops means
more KV traffic, and in a video-length sequence that is the term that would eat the win.

FOR: Two of the ten do transfer. Loop-PP's scheduling model — a static instruction stream per rank that
"separates posting from waiting so communication overlaps local compute" — is exactly the shape a Vulkan
submit loop needs for the 550 buffer copies, and it is bit-identical to the single-stage reference, so it can
be adopted without a numerics risk. LoopPrune's 34–45% peak-memory cut plus 1.46–1.74x denoising is the only
published result in this set that is measured as a *memory* win on a diffusion model. Combined with residency
at B = 8, the arithmetic of our own step becomes: GEMM 8.63 s x (4.06/7.72) = 4.54 s at the measured f16
cooperative-matrix rate, transfer ~0.03 s, dequant 0, other 12.36 s unchanged -> 16.93 s, a 1.38x step
speedup. (The earlier chain doc's "3.45 s at 1.9x" is 8.63/2.5, not 8.63/1.9; 4.54 s is the correct
arithmetic for the 7.72/4.06 = 1.90x ratio.)

DECIDE: Every published loop speedup is a compute-or-KV speedup on resident weights; the only transfer win
available to H3 is B <= 8 residency, worth 10.4% by itself and 1.38x together with the f16 tensor-core path,
after which dispatch idle (52.8% of the step) is the bottleneck.

RULE: Time stages with Vulkan timestamps and keep a per-stage ledger in the bench output; never accept a
FLOP-model estimate as a cost (the 97x error class above). Cap KV at one loop's worth regardless of loop
count — a cyclic single-loop KV rotation as in LoopCache/TALA — and assert `kv_bytes <= 1 x loop_cache_bytes`
in the allocator, so raising the loop count can never multiply KV traffic.

## Hop 5: What block shape do the newest looped MoE and SSM hybrids converge on, and what should we build?

LOCATE: Five design rules recur across the quarter and are stated as rules, not anecdotes.
(i) Loop the middle, flatten the experts: Foil holds "expert parameters and the expert compute per token
fixed" and "(1) flattens the experts, halving the expert layers, doubling the experts per layer and doubling
the passes ... and (2) unties the attention, giving each pass its own attention parameters while the experts
and routers stay shared", ending "0.012 nat below the baseline at equal parameters and compute" at 100B
tokens (submitted 28 Sep 2026, https://arxiv.org/abs/2609.35751).
(ii) Loop placement depends on the binding constraint: "looping the full transformer generally gives the
strongest quality at a fixed parameter budget, whereas looping a middle block of layers gives a better return
when training FLOPs are constrained", with "small loop-specific low-rank adapters" improving quality and
gains that "eventually saturate, reverse, or become unstable" (up to 1B parameters, 32 loops, 155B tokens,
submitted 29 Oct 2026, https://arxiv.org/abs/2610.40325).
(iii) Looped hybrids need attention anchors: a stack where "recurrent mLSTM or Gated DeltaNet blocks
replace most attention layers, periodic Transformer attention anchors retained" — "looped hybrids require
sufficiently frequent attention anchors", and recurrent KV replay keeps "performance close to the full looped
Transformer with separate KV caches" (submitted 14 Nov 2026, https://arxiv.org/abs/2611.19446).
(iv) KV is the tax on loops, and it is now compressible: TALA derives "a single base latent from each token's
initial representation, shares it across all layers and recursions", giving "approximately 12x KV cache
compression" and "28.4% fewer training FLOPs" at lower validation NLL (submitted 29 Nov 2026,
https://arxiv.org/abs/2611.39694). MoLT goes the other way and buys efficiency by eliminating same-position
cross-loop dependence, reaching "1.7x validation cross-entropy token efficiency at 700M" and latency parity
with its non-looped baseline at ~113M: "996.6 vs. 1,000.6 ms" (submitted 25 Nov 2026,
https://arxiv.org/abs/2611.34923).
(v) Layout interacts with the sampler budget, and middle is the safest placement: on flow-matching TTS,
where "seven layouts perform 18 block calls per network evaluation under a common training objective and
sampler", "SEQUENCE applies each of nine blocks twice consecutively, retaining competitive ... quality at
32 sampling steps with 47.1% fewer parameters", "cycling six blocks three times further reduces model size
but raises 32-step word error rates", and "Only Middle ranks first or second in mean word error rate at 32
and four steps on both datasets" (submitted 24 Sep 2026, v2 21 Oct 2026, https://arxiv.org/abs/2609.29768).
This is the only looped *flow-matching* result in the quarter — the same sampler family H3 uses.

AGAINST: The rules are in tension with our memory budget at exactly the point that matters. Foil's flattening
doubles the experts per layer, which makes the *single* layer's weight set bigger — on a streaming engine
that is worse, not better, because the 385 MB unit grows. Untying attention adds per-visit parameters that
H3 does not have. MoLT's latency parity is measured at 113M parameters where nothing is streamed. The hybrid
result says attention anchors are required, and attention is the part of H3 that carries AdaLN and MM-RoPE
machinery, not a cheap substitute. And every one of these is a from-scratch training result: none of them can
be applied to a frozen 50-block checkpoint without retraining, which the project cannot do.

FOR: The released architecture is small and specific, and it looks like what a resident engine wants:
LoopTitan's shipped checkpoint is a 3-cell prefix, a 6-cell core looped `num_visits: 2`, a 3-cell suffix,
88 experts with top-8 routing, **one** KV head, no per-visit attention, no LoRA
(https://huggingface.co/NaturalScale/LoopTitan-Looped-1.3B-A0.2B-Muon/raw/main/config.json). That is 2 visits,
not 50, and 1 KV head, not 12 — the shipped looped model is much shallower in loops and much cheaper in KV
than the "loop it fifty times" framing assumes. DCA (Google Research blog, 23 Nov 2026,
https://research.google/blog/supercharging-transformer-residual-connections/) adds the missing piece for
quality at low unique depth: depth-wise cross-attention over previous layers' outputs gets "the same quality
up to three times faster with a negligible increase in parameters" (paper: ICML 2025,
https://arxiv.org/abs/2502.06785) — which is how a small block set can behave like a deep stack.

DECIDE: The shippable looped shape is a middle-block loop of 8–17 unique blocks with 2–6 visits (the
matched-budget band is 13–17 unique at 3–4 visits), shared FFN,
per-visit low-rank attention adapters, and 1–2 KV heads; that is also the only shape that lands on B <= 8
residency, so architecture and VRAM argue for the same design.

RULE: Build the resident path for B = 8 now, against H3's own 8 blocks, with the tensor layout the looped
target needs: (a) unique blocks in f16, resident, 6.16 GB total; (b) per-visit attention adapters as a
separate small buffer (rank 8 on q/k/v/o at d = 1056 is 67,584 bytes per visit — kilobytes, not megabytes);
(c) KV allocated for 1–2 heads with a hard cap of one loop's cache; (d) a `loops` field in the config that
defaults to 1 and is refused above 6 until the cos gate passes on the reference latent.

## Paper ledger

| arXiv | exact date as found | what it is | params | loops | headline measured number |
|---|---|---|---|---|---|
| 2612.02451 | submitted 1 Dec 2026 | LoopCache, training-free caching for Looped-DiT | UNVERIFIED | UNVERIFIED | 3.5x / 4.8x speedup, >99% of average score |
| 2612.00989 | submitted 1 Dec 2026 | Speculative Loop, native self-speculation | 3 checkpoints (Huginn, Parcae, Ouro) | target depth 4–32 | 1.85x / 1.93x / 1.83x vLLM speedup |
| 2611.37142 | v1 27 Nov, v2 1 Dec 2026 | One-Loop Inference, predictor + final native loop | UNVERIFIED | 12 -> 1–2 | ~5x GPU forward speedup; 1.34–1.50x across 4 archs |
| 2611.39471 | submitted 29 Nov 2026 | Intelligence per Iteration, cost audit | 7 models | varies | FLOP estimates off by up to 97x; 94/280 builds silently wrong |
| 2611.39694 | submitted 29 Nov 2026 | TALA, shared token latents for looped KV | UNVERIFIED | UNVERIFIED | ~12x KV compression; 28.4% fewer training FLOPs |
| 2611.40037 | submitted 29 Nov 2026 | LoopAhead, foresight-guided speculative decoding | 6 models | multiple | 3.75–7.97x over SGLang autoregressive decoding, greedy |
| 2611.40542 | submitted 30 Nov 2026 | VLoop, adaptive looped latent reasoning for video | UNVERIFIED | adaptive (ALDER) | +7.2 temporal points; 1.2% extra FLOPs/loop; 5x faster than text-CoT |
| 2611.41582 | submitted 30 Nov 2026 | MoLo, per-modality loop depth | 188M trainable | conditioning <=1, generation many | beats 13/15 T2I models, all four >6B, at <3% of their params |
| 2611.35712 | v1 26 Nov, v2 30 Nov 2026 | survey: architecture, training, inference | — | — | "reductions in recurrent computation do not necessarily translate into practical efficiency gains" |
| 2611.38273 | submitted 27 Nov 2026 | LM-written weight edits for loop scaling | Ouro | up to 16 | +6% at 3 loops to +72% at 16 loops, no training |
| 2611.36567 | submitted 26 Nov 2026 | Loo-P, structured residuals + transfer | UNVERIFIED | recurrence sweep | 34.6% fewer params (3D), 45% (T2I) at matched compute |
| 2611.34821 | submitted 25 Nov 2026 | LoopTitan, revisit ablation + 17 models | 1.3B total / 0.2B active | num_visits 2 | revisit "buys almost nothing"; deeper MoE gets 90.2% of the gain under Muon |
| 2611.34923 | submitted 25 Nov 2026 | Mixture-of-Loops (U-MoLT) | 700M / 1.5B dense, 3B MoE | loop forcing, MoL-Hybrid-2 | 1.7x CE token efficiency at 700M; 996.6 vs 1,000.6 ms latency at ~113M |
| 2611.34276 | v1 25 Nov, v2 26 Nov 2026 | looped MoE under matched budgets | 69B MLA, 51B KDA | core = 25–35% of unrolled depth | +1.16 / +2.29 pp over budget-matched baselines after 1T tokens |
| 2611.34199 | submitted 25 Nov 2026 | Loop4D, looped DiT for 4D world modeling | UNVERIFIED | UNVERIFIED | qualitative 4D generation + manipulation validation; no loop-count or param number in abstract |
| 2611.34492 | submitted 25 Nov 2026 | FlyingStart, learned cross-token warm start | Huginn-0125 + 3 models | fixed-point stop; -14–19% layers | +16–18% batched throughput; +10–14% on top of self-speculation |
| 2609.29768 | v1 24 Sep, v2 21 Oct 2026 | looped flow-matching TTS, layout ablation | 9 shared blocks (47.1% fewer than unshared) | 18 block calls / eval | SEQUENCE 9x2 keeps quality at 47.1% fewer params; "Only Middle" ranks top-2 WER at 32 and 4 steps |
| 2611.31481 | submitted 23 Nov 2026 | SwiftLoop, position-wise freezing | UNVERIFIED | adaptive | "measured inference acceleration", no number in abstract (UNVERIFIED) |
| 2611.30581 | submitted 23 Nov 2026 | Loop-PP, pipeline schedule for cyclic stages | 8B–60B MoE | multiple visits | -32.8% peak memory, +12.7% throughput, bit-identical |
| 2611.24301 | submitted 18 Nov 2026 | LoopCache, self-speculative decoding | UNVERIFIED | R recurrent steps | 10.25x / 14.56x over WFD / LoopSpec; up to R× KV per step |
| 2611.22757 | v1 17 Nov, v2 24 Nov 2026 | LoopPrune, recurrent pruning | Looped-DiT B/16, SDXSv3 | UNVERIFIED | 30% prune keeps 93.14%; 1.46–1.74x denoise; -34.36–44.64% peak memory |
| 2611.19446 | submitted 14 Nov 2026 | looped hybrid mLSTM / Gated DeltaNet + KV replay | UNVERIFIED | UNVERIFIED | recurrent KV replay retains near-parity with per-iteration caches |
| 2610.40325 | submitted 29 Oct 2026 | How to Loop Your Transformer | up to 1B | up to 32 | middle-block loop wins under training-FLOP constraint; per-loop LoRA |
| 2610.37833 | submitted 27 Oct 2026 | block-recurrent ASR, on-device | 2 shared blocks | block-recurrent | 97.4% of large-model accuracy with 2 shared blocks |
| 2610.35556 | submitted 26 Oct 2026 | LoopFold, folding recurrent depth | 1.4B | 9 loops -> 5 stages | -46% decoding latency; 53.41 -> 56.38 zero-shot avg |
| 2610.32492 | submitted 23 Oct 2026 | Accordion, elastic-depth inference | 6B-A0.5B | 5 budgets | +3.01 pp over 37 tasks; middle budget gets 89% at half the executions |
| 2610.25646 | submitted 19 Oct 2026 | Spherical Fixed-Point Reasoners, halting | UNVERIFIED | adaptive | 96.6 / 87.9 / 59.1 on Sudoku-Extreme / Maze-Hard / Mini-ARC |
| 2610.17877 | submitted 13 Oct 2026 | LoopREG, recurrent depth in diffusion | SiT-B/2, -L/2, -XL/2 | +1 visit at test time | FID 14.71 -> 5.34, weights unchanged |
| 2610.13041 | submitted 9 Oct 2026 | RAMP, mixed precision across depth | UNVERIFIED | recurrent depth | 1.16x first-prefill, 13.9% latency cut on H100 |
| 2610.02185 | submitted 1 Oct 2026 | LoopCD, decoding looped models (Apple MLR) | Ouro-2.6B etc. | — | AIME 2024 Ouro-2.6B 61.9 (per X post 2 Oct 2026, https://x.com/onloglogn/status/2105919307364663546) |
| 2609.36108 | submitted 28 Sep 2026 | LoopICL, a single looped block | 1 block | variable + exit gate | ~90% fewer parameters at equal FLOPs |
| 2609.35751 | submitted 28 Sep 2026 | Foil: flatten experts, untie attention | UNVERIFIED | doubled passes | -0.012 nat at 100B tokens, equal params/compute |
| 2609.21605 | v1 18 Sep, v2 13 Oct 2026 | Latent Recurrent Transformers, depth vs time | 16/20-layer NanoChat MoE | 1 thought token | 89% of double-depth gains at ~48% fewer params |
| 2609.01343 | v1 1 Sep, v3 11 Sep 2026 | SMELT scaling laws, compute-matched MoE | up to 54B non-embed | middle half x2 | 6.8–18.0% training FLOP savings |
| 2607.14427 | submitted 15 Jul 2026 | per-token fixed-point convergence | 135M | 4.94 avg vs 8 | -38% average depth at depth-8 quality; FLOP proxy only |
| 2607.10110 | v1 11 Jul, v2 2 Sep 2026 | CHASE, looped SSM/Mamba skip exit | UNVERIFIED | ~half steps | near-full-compute perplexity at ~50% of recurrent steps |

Practitioner and lab sources, with dates exactly as published:

- @akshay_pachaar, 29 Nov 2026: "Inkling 2 Mini and GLM-5.4 both loop their layers, and OpenAI's Astra is
  rumoured to do the same" (https://x.com/akshay_pachaar/status/2127047136789557369). Rung 1; the looped-layer
  claim for Inkling-2-Mini and GLM-5.4 is UNVERIFIED against a primary model card in this pass.
- @BoWang87 (MoLT author), 26 Nov 2026: "more expressivity means slower inference. Can we get the first
  without the second?" (https://x.com/BoWang87/status/2126004417816326147) — matches arXiv 2611.34923.
- @onloglogn (Apple MLR), 24 Nov 2026: LoopCD applied to Inkling-2-Mini "with zero extra training"
  (https://x.com/onloglogn/status/2125295749613363374); original LoopCD post 2 Oct 2026.
- @WanqiYang1, 25 Sep 2026: "Every loop adds compute and KV cache. The key to inference efficiency is
  exploiting cross-loop redundancy", `pip install flashloop`
  (https://x.com/WanqiYang1/status/2103568732538978810). Rung 1; no paper located for `flashloop` in this pass
  (UNVERIFIED).
- Google Research blog, 23 Nov 2026, "Supercharging transformer residual connections" (DCA): "the same
  quality up to three times faster with a negligible increase in parameters"
  (https://research.google/blog/supercharging-transformer-residual-connections/).

## Extrapolation to every part of the engine

| engine part | newest evidence | what changes | number to hold |
|---|---|---|---|
| weight upload (550 copies, 1.55 s) | 0/48 abstracts mention PCIe; Loop-PP overlaps post/wait | nothing until B <= 8; then one block's upload per step | 1.55 s -> ~0.03 s at B = 8 |
| INT8 dequant (0.88 s) | RAMP: early loops tolerate low precision | at B = 8, resident f16 removes dequant entirely | 0.88 s -> 0 |
| GEMM (8.63 s at 4.06 TFLOP/s) | f16 cooperative matrix measured 7.72 TFLOP/s locally | residency unlocks the tensor-core path | 8.63 -> 4.54 s (1.90x) |
| dispatch / idle (12.36 s, 52.8%) | Loop-PP static instruction stream, posting separated from waiting | becomes 73% of a resident step; it is the next bottleneck | 16.93 s step = 1.38x, not 5x |
| KV cache | TALA 12x compression, KV replay, LoopCache R× warning, LoopTitan 1 KV head | cap at one loop's cache; 1–2 heads; rotate | kv_bytes <= 1 x loop_cache |
| sampler / denoise steps | LoopREG (+1 visit, FID 14.71 -> 5.34), LoopCache 3.5–4.8x, loop guidance 88.2 -> 99.2 | test-time depth only helps when supervised; on frozen H3, gate it | no loop step without the cos gate |
| text / context rows | MoLo: conditioning modality "needs at most one" loop | loop only generated rows; text rows once | cond loops = 1 |
| video latent rows | VLoop: 1.2% extra FLOPs per loop when only a few tokens loop | loop a token subset, keep frame KV cached | loops x 1.2% of a full pass |
| block cache (0.0% hits) | reuse distance 50; Belady's optimum is also 0% | not a bug and not fixable in the cache; only B <= 8 fixes it | 0.0% until B <= 8 |
| verification | Intelligence per Iteration: 94/280 builds silently wrong; compare hidden state after 2 iterations | add a 2-iteration numeric check to CI for any looped kernel | max abs diff at iter 2 |
| scheduling / config | LoopTitan config: `num_visits: 2`, 1 KV head, no per-visit attention | default `loops = 1`, refuse > 6 | loops field, hard-clamped |

Net arithmetic on this rig, stated once: perfect residency + the f16 tensor-core path is 23.42 s -> 16.93 s
(1.38x) with dispatch idle untouched. The five-hop literature therefore does not support the 5x hopes that
loop papers report — those are measured where weights are resident and loops are the only cost. On H3 the
loop question is worth 10.4% alone (transfer + dequant) and 1.38x combined, and it is a checkpoint question,
not an inference one.

## What does not exist (checked, and expected things that are absent)

- No looped MiniMax-H3, no H3 architecture paper, and no claim anywhere in the 48 abstracts that H3 is looped
  or weight-tied. The model is documented as a dense single-stream 33B with 13B AdaLN parameters.
- No looped video generator at H3's scale, resolution or duration. The looped video-adjacent work is Loop4D
  (4D robotics world model, 25 Nov) and VLoop (video *reasoning*, 30 Nov); looped image DiTs top out around
  1–2B (Distill to Loop's student ~0.74B).
- No paper measuring a loop-side win on a model that does not fit in VRAM: zero mentions of PCIe, host
  memory, offloading, DRAM or VRAM in 48 abstracts, and no bytes-moved column in any of the inference papers.
- No paper reporting a looped model at 50 loops: the largest trained loop count is 32 (How to Loop Your
  Transformer), Speculative Loop's measured target depths run 4–32, and the one released checkpoint with a
  readable config (LoopTitan) uses 2.
- `flashloop` (X, 25 Sep 2026) was announced as a package but no paper or repo was located in this pass —
  UNVERIFIED.
- arXiv's Atom API (export.arxiv.org) returned 403 from this host all session; dates here come from the
  listing and abs pages, which is why several are recorded as "v1/v2" pairs rather than a single date.
