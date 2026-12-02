# Inference-only feature and step reuse: five hops, no retraining

Question driving this pass: H3 is 50 distinct blocks and every block is touched exactly once per step
(block-LRU hit rate 0.0%, reuse distance exactly at the width of the step). If the *output* of a block,
or a token inside it, changes little between adjacent denoising steps, that work can be cached instead of
recomputed — with no weight change and no training. What does the literature actually measure, on what
hardware, and how many denoising steps does each technique need before the bookkeeping pays for itself?
The target checkpoint is a 2-step variant, the realistic take is 6 steps, so "pays off at 50 steps" is a
different answer from "pays off at 6".

Local anchor (measured on this rig, RTX 2080 SUPER 8 GB, 448x256, one step, byte-identical latent):
23,423 ms per step; of that, the seven weight GEMMs per block are 8.63 s (36.8%) at 4.06 of 11.15 TFLOP/s
(issue-bound), transfers 1.55 s (6.6%), INT8 dequant 0.88 s (3.8%), and 12.36 s (52.8%) is attention,
norms and elementwise work inside the blocks. Per-block average across 50 blocks: **468.5 ms** — that is
the ceiling on what skipping one block can save, because attention and norms live inside the block too.
A full-trajectory cache of all 50 block outputs at 448 tokens x 5376 dim x f16 is 4.82 MB per block,
**241 MB for all 50**: it fits in VRAM and is not the constraint.

Evidence rungs: rung 1 = abstract or claim; rung 2 = paper body, table, or official config with specific
numbers; rung 3 = reproduced on this rig. Nothing in this document is rung 3. Every speedup below was
measured by someone else, on someone else's GPU, mostly at 30-250 steps.

## Hop 1: Does reusing high-level features across denoising steps buy real time without retraining, and how does it decide what to reuse?

LOCATE: DeepCache reuses U-Net high-level features across steps and refreshes only the low-level branch.
Reported "2.3x for Stable Diffusion v1.5 with only a 0.05 decline in CLIP Score, and 4.1x for LDM-4-G
with a slight decrease of 0.22 in FID on ImageNet", throughput measured on a **single RTX 2080**, 50 PLMS
and 250 DDIM steps respectively (Ma, Fang, Wang, CVPR 2024, https://arxiv.org/html/2312.00858, abstract).
The decision is *not* learned and not per-sample: it is a fixed cache interval **N** (recompute every N-th
step) plus a fixed *skip branch* choice — "we choose the skip branch 3/1/2 for DDPMs, LDM-4-G and Stable
Diffusion respectively" — plus a non-uniform 1:N schedule that spends full-forward steps where the measured
feature similarity drops, "around 40% of the denoising process" for LDM
(https://arxiv.org/html/2312.00858, Sec. 3.1 and 4.1).

AGAINST: The quality cost is not flat in N, it is a cliff, and the cliff arrives well before the speedup
does. On CIFAR-10 DDPM at 1000 steps (same table, RTX 2080): baseline FID 4.19 at 1.0x; N=2 → 1.40x,
FID 4.35; N=3 → 1.61x, FID 4.70; N=5 → 1.85x, FID 5.73; N=10 → 2.07x, **FID 9.74**. Doubling the speedup
from N=5 to N=10 more than triples the FID. DeepCache is also explicitly a U-Net method: it works because
the skipped high-level blocks are *re-derived cheaply* from the skip-branch concatenation. A DiT has no
skip branch — a skipped H3 block is simply absent, so the same reuse ratio costs more quality per skip.
Independent confirmation of that asymmetry: on Latte at 50 steps, Δ-DiT (the direct DiT port of this idea)
reaches only 1.02-1.23x and, in TeaCache's own comparison table, drops Latte's VBench from 77.40% to
**52.00%** (https://arxiv.org/html/2411.19108, Table 1).

FOR: The mechanism is trivially implementable with no new weights and no training: a per-block output
buffer plus a recompute-index table. **Payoff threshold: T >= 2N + 1.** With N=5 (the SD1.5 setting) you
need at least 11 steps before a single full recompute cycle completes; at T=50 there are 10 recompute
steps and 40 hits, which is where the 2.3x comes from. At T=6 with N=2 you get 3 recomputes and 3 hits of
half the network; at T=2 with N=2 you get **one** hit, and it is the single worst hit available, because
it spans the entire trajectory (t=1 → t=0 is the largest feature change in the whole schedule). DeepCache
itself concedes the low-step regime: the added shallow-network passes "improve the 50-step DDIM by 0.32
and the 10-step DDIM by 2.98" FID points (https://arxiv.org/html/2312.00858, Sec. 4.5) — i.e. at 10 steps
the method is a net quality loss.

DECIDE: CLOSED for the 2-step checkpoint (one hit, worst possible interval, and the DiT variant of this
idea already measures a VBench collapse); IN-FLIGHT for 6 steps only with N=2 and only over the last
third of the schedule, to be gated by the cosine check in Hop 5.

RULE: Add a block-output cache with an explicit recompute bitmask over step indices (`uint64_t` covers 64
steps), default N=2, and refuse to enable it when T < 6; allocate 50 x 4.82 MB f16 block-output slots
(241 MB) at take start rather than per step, and leave the mask in a plain C table so a take can be
re-run with a different mask without recompiling.

## Hop 2: In a diffusion *transformer*, how much can be reused per token rather than per block, and does that survive at 2-6 steps?

LOCATE: ToCa caches features per token, arguing "different tokens exhibit different sensitivities to
feature caching, and feature caching on some tokens may lead to 10x more destruction to the overall
generation quality compared with other tokens"; it then applies layer-type- and depth-dependent cache
ratios. Reported "2.36x and 1.93x acceleration ... on OpenSora and PixArt-α with almost no drop in
generation quality" (Zou et al., ICLR 2025, https://arxiv.org/html/2410.05317v4, abstract). The PixArt-α
row is the useful one because it states the step count: 20 DPM++ steps, 0.682 s → 0.390 s at N=3/R=70%
(1.93x) with FID 28.09 → 28.33, and 2.62x at R=90% with FID 29.73 (Table 1). R is the fraction of tokens
whose features are reused. AdaCache goes further and makes the *schedule* per-video: "some videos require
fewer denoising steps to attain a reasonable quality than others", adding Motion Regularization to spend
compute where motion is high, "up to 4.7x on Open-Sora 720p - 2s video generation" on a **single A100**,
evaluated at 100 steps for ablations (Kahatapitiya et al., https://arxiv.org/html/2411.02397, abstract
and Sec. 5.1). Learning-to-Cache treats each transformer *layer* as the cache unit and reports the
strongest removal figure in the literature: "up to 93.68% of the computation in the cache steps (46.84%
for all steps), with less than 0.01 drop in FID" on U-ViT-H/2.

AGAINST: L2C's own table is the cleanest measurement of step-count decay, and it is bad news for short
takes. DiT-XL/2 256x256, DDIM: 50 steps 5.72 s → 4.36 s (1.30x), FID 2.26 → 2.27; 20 steps 2.29 s → 1.78 s
(1.27x), FID 3.48 → 3.46; **10 steps 1.14 s → 1.04 s (1.10x), FID 12.38 → 12.79**
(https://arxiv.org/html/2406.01733). The gain falls with T because the fraction of steps that can be a
cache hit falls, and the FID cost appears exactly where the gain disappears. L2C is also not training-free
in the sense this task requires: the router is optimised with AdamW for one epoch on ImageNet across
**8x A5000**, albeit with only 560 trainable scalars for DiT-XL/2 at 20 steps. And ToCa's baseline row
shows the cost of the crude version of this idea: "50% steps" (compute every other step, reuse the rest)
gives 2.00x with FID 28.09 → **37.46** — a 33% FID regression for 2x.

FOR: Token-level reuse is the only variant whose cost scales with the *fraction* reused rather than with
whole blocks, and the reported ratios are large: 70-90% of tokens reused at 1.93-2.62x with FID within
+0.24 to +1.64. **Payoff threshold: T >= 12** for anything above 1.5x; at 20 steps ToCa still nets 1.93x.
Local arithmetic for our shape: M=448 tokens padded to 128-row tiles is 4 tiles (3.5 rounded up), so a
token mask only pays when it crosses a tile boundary — 50% reuse gives 2 tiles (2.0x on that GEMM), 70%
still gives 3 tiles (1.33x), and the gather/scatter of a masked activation costs bandwidth we have not
measured (UNVERIFIED locally).

DECIDE: IN-FLIGHT(owner: engine, gate: 6-step take with a 50% token mask on middle steps only) —
token masking is worth a prototype at 6 steps and is arithmetically dead at 2 steps, where there is no
middle step to mask.

RULE: Do not build per-token reuse until the mask provably drops the tile count: instrument
`wubumm_gemm_gpu_run` with an M-tile counter, and enable the mask only when `ceil(M_kept/128) < ceil(M/128)`
— at 448 tokens that means keeping <= 256 tokens, so the only useful ratio is 50-57%, not 70-90%.

## Hop 3: In video, the temporal axis adds redundancy on top of the step axis — is that extra redundancy available at 2 steps, where the step axis is not?

LOCATE: PAB finds that "attention difference in the diffusion process exhibits a U-shaped pattern,
indicating significant redundancy", and broadcasts attention outputs forward in a pyramid (different
broadcast ranges per attention type: spatial α, temporal β, cross γ), reporting "up to 1.58x on a single
GPU" and, with distributed broadcast sequence parallelism, "10.5x ... reaching up to 35.6 FPS"
(https://arxiv.org/html/2408.12588, abstract and Table 1). FasterCache attacks the same redundancy from
the feature side and states the video-specific fact plainly: "directly reusing adjacent-step features
degrades video quality due to the loss of subtle variations", so it adds a dynamic reuse strategy plus
CFG-Cache that reuses conditional/unconditional redundancy *within* a timestep. On a **single A100**:
Open-Sora 1.2, 192 frames, 480P, T=30, 192.07 s → 118.44 s (**1.62x**) with VBench 78.79% → 78.46%;
Open-Sora-Plan 65 frames 512x512, T=150, 103.76 s → 61.68 s (1.68x), VBench 80.16% → 80.19%
(https://arxiv.org/html/2410.19355v2, Table 1). TeaCache makes the *decision* nearly free: it thresholds
the accumulated relative-L1 drift of the timestep-embedding-modulated latent, δ=0.1 (slow) / 0.2 (fast),
with a polynomial rescale fitted on 70 prompts, and needs no forward pass to decide. On **A800 80GB**,
Latte 16 frames 512x512, T=50: 26.90 s baseline, 1.86x at VBench 77.40% (identical), 3.28x at 76.69%
(https://arxiv.org/html/2411.19108, Table 1 and Sec. 4.1).

AGAINST: The video numbers are not larger than the image numbers, they are *similar*, and the extra
redundancy is mostly absorbed as quality cost. On Open-Sora 1.2 at T=30 the crude version of the same
idea (Δ-DiT, Nc=28) already gets 1.34x by itself, at VBench 76.60% (-2.19) — so FasterCache's 1.62x at
78.46% buys 0.28x more speed and 2.47 points more quality through tuning, not through a bigger free lunch
(FasterCache Table 1). PAB's speedups come with the largest published quality bill of any method surveyed
here: in Skip-DiT's comparison on Latte, PAB at ranges (4,6,9) scores VBench 71.64% against 76.14%
(-4.50) and PSNR 17.40 against 22.78 (https://arxiv.org/html/2411.17616v2, Table 3). And both PAB and
TeaCache's headline speedups are at 30-50 steps; none of these papers reports a 2-step or 6-step result,
so the low-step behaviour is UNVERIFIED rather than measured-good.

FOR: The frame axis is orthogonal to the step axis, which is exactly what a 2-step take needs. Cross-frame
attention reuse (broadcast K/V from a subset of frames, or reuse attention output across the frame axis)
is available at *every* step, including both steps of a 2-step take, because it does not depend on the
timestep being adjacent to another timestep. **Payoff threshold: T >= 1 for the frame axis** (it is a
per-forward optimisation, not a cross-step one); T >= 6 for the step axis, per Hops 1 and 2.

DECIDE: IN-FLIGHT(owner: attention, gate: measure per-head attention-output variance across frames on a
2-step take) — the frame axis is the only reuse axis that can pay at 2 steps, and it is the one we have
not measured.

RULE: Keep the two axes in separate caches with separate switches: a per-forward frame-axis K/V broadcast
cache (enabled at any T) and a cross-step feature cache (enabled only at T >= 6). Decide the frame-axis
broadcast from measured per-head variance, computed once on the first take and stored as a per-layer
bitmask, never from a hardcoded "reuse every other frame" rule.

## Hop 4: Can whole blocks be skipped (not just cached-and-reused), and what does block-level ranking buy over a fixed schedule?

LOCATE: Two independent block-level results. Skip-DiT caches high-level features from a chosen *point in
the trajectory* (65% or 75% of timesteps) and then reuses them with interval n, reporting on a **single
A100** for Latte at 50 steps: baseline 28.72 s / VBench 75.60%; 75% + n=2 → 18.25 s (1.57x) / 75.36%;
n=3 → 14.88 s (1.93x) / 75.07%; n=4 → 13.03 s (2.20x) / 74.43%; and 65% + n=2 → 19.28 s (1.49x) /
75.51% with PSNR 29.52 (https://arxiv.org/html/2411.17616v2, the Latte/VBench table in Sec. 4.2 — the HTML caption numbers
the video and image tables inconsistently, so cite the model and metric, not the number). SortBlock
replaces the fixed
schedule with a ranking: per interval it "ranks DiT blocks based on the similarity of residual changes
between the first two timesteps and selectively recomputes blocks with the lowest similarity", plus a
linear extrapolation of the cached feature. On **H100**, HunyuanVideo at 50 steps: 53 s → 22 s (**2.40x**)
with VBench 79.04% → 78.29% at K=5 (https://arxiv.org/html/2508.00412, Table 2); Flux.1-dev on **A800**:
2.00x (K=5) and 2.39x (K=9) (Table 1).

AGAINST: Naive block *dropping* is not viable and L2C says so in one line: "dropping layers without
retraining is not feasible. Removing even a few layers significantly degrades image quality"
(https://arxiv.org/html/2406.01733, Sec. 4.3). Skip-DiT's headline numbers are also not free for us: its
2.20x is measured on a model that was *modified*, with a skip branch trained for "approximately two days"
on 8x H100 before the caching result exists — the caching is free, the architecture is not. SortBlock's
gain is the honest one for a stock checkpoint, but it is 2.40x at 50 steps with a -0.75 VBench cost, and it
degrades as the reuse interval widens: "excessive reuse can introduce compounding errors, leading to
distorted structures and misalignment with prompts".

FOR: SortBlock's unit — the transformer block, ranked by residual drift — is exactly our unit: 50 blocks
with a measured 468.5 ms average cost each, and a ranking pass that costs two extra residual comparisons
per block per interval. **Payoff threshold: T >= 6, with at least 2 intervals** (the ranking needs a
first-two-steps measurement per interval, so T=2 gives one interval and no ranking signal at all). Local
arithmetic at 6 steps, all-or-nothing skipping: skip 25 blocks on 3 of 6 steps → 1.33x; skip 40 blocks on
3 of 6 steps → 1.67x; skip 40 blocks on 5 of 6 steps → 3.00x; skip all 50 on 5 of 6 steps → 6.0x (which is
the arithmetic ceiling of "reuse everything", and precisely the case Hop 5 says collapses).

DECIDE: CLOSED for full-block skip without a cache (L2C measured that it fails); OPEN for ranked,
extrapolated block-group reuse at T >= 6, capped so that at most 40 of 50 blocks are ever skipped.

RULE: Implement skipping as a per-interval ranked group mask, not a fixed schedule: after the first two
steps of an interval, compute `||res_t - res_{t-1}||` per block on device, sort the 50 values, mark the
lowest-ranked group for reuse (cap 40 blocks), and reconstruct its output as the linear extrapolation
`x_t = 2*x_{t-1} - x_{t-2}` rather than a flat copy — the extrapolation is the difference between
SortBlock's 78.29% and the flat-reuse numbers around 76.6%.

## Hop 5: What breaks when cached features are reused too aggressively, and what does that imply for a 2-step checkpoint?

LOCATE: The failure has been decomposed formally. ERTACache splits cumulative cache error into "feature
shift error, caused by inaccuracies in cached outputs, and step amplification error, which arises from
error propagation under fixed timestep schedules", and shows that fixing only the first is not enough —
its whole method is a joint correction (offline residual profiling + timestep adjustment + closed-form
residual linearisation), reported at "over 2x inference speedup" on Open-Sora 1.2, CogVideoX and Wan2.1
on **A800 40GB** GPUs (https://arxiv.org/html/2508.21091, abstract and Sec. 4.1). The measured severity at
30 steps: Open-Sora 1.2 T=30, 44.56 s / VBench 79.22% baseline; Δ-DiT **1.03x** / 78.21%; T-GATE 1.19x /
77.61%; PAB-slow 1.33x / 77.64%; TeaCache-fast 2.25x / 78.48%; ERTACache-fast 2.47x / 78.64% (Table 1).

AGAINST: Aggressive reuse fails in three distinct, documented ways, and two of them get *worse* as steps
get fewer. (1) Loss of the small stuff: "directly reusing adjacent-step features degrades video quality
due to the loss of subtle variations" (FasterCache). (2) Compounding: error grows through the fixed
timestep schedule (ERTACache's step amplification term), which is why DeepCache's N=10 on CIFAR lands at
FID 9.74 against 4.19 and Δ-DiT on Latte at 50 steps lands at VBench 52.00% against 77.40%. (3) The
step-distilled case, which is our case: "the quality loss becomes more severe when simply applying
training-free feature caching to the step-distilled models, due to the sparser sampling steps" (DisCa,
Tencent Hunyuan, https://arxiv.org/html/2602.05449, abstract) — and DisCa's fix is a *learned* predictor
under 4% of model size, i.e. training, which is off the table here. There is also a per-unit variance
problem that makes "average cos" an unsafe gate: ToCa measures that caching some tokens is "10x more
destruction" than others, so a global threshold can pass while a few tokens are destroyed.

FOR: The published evidence is consistent about where reuse is safe: late in the trajectory, on coarse
units, with an error-correcting reconstruction, and never on a 2-step schedule. **Payoff threshold for
the whole family: T >= 6 to be worth building, T >= 20 to reach the headline 2x+ numbers.** Local
arithmetic for our take: at T=6, skipping 25 of 50 blocks on 3 steps is 1.33x (35.1 s saved of 140.5 s)
and skipping 40 blocks on 3 steps is 1.67x (56.2 s saved); at T=2 the only possible hit is the single
worst-conditioned one, and its arithmetic ceiling — skip 25 blocks on that one step — is 1.33x, bought
with a full-trajectory feature substitution that no paper reports as survivable.

DECIDE: CLOSED for 2-step (arithmetic ceiling 1.33x on one maximally-drifted hit, against a documented
collapse mode specific to step-distilled models); IN-FLIGHT for 6-step, capped at 40 of 50 blocks and
gated per step by cos >= 0.999 against the CPU oracle, which we already have byte-identical.

RULE: Make the gate structural, not advisory: a take runs with caching only if, for every skipped step,
`cos(latent_skipped, latent_oracle) >= 0.999` AND the visual check passes; store the per-step cosine in
the take's log next to the mask, and make the default build path compile the cache out (`-DWUBUMM_NOCACHE`)
so a regression can never be attributed to a cache that was silently on.

## Step-count ledger

Every entry is "measured at", then the smallest T at which the technique can pay at all, then what it
would be worth on our 23,423 ms/step take (ceiling = skip 40 blocks on 3 of 6 steps, 1.67x; or the
single-hit 2-step ceiling of 1.33x).

| technique | measured at (hardware) | headline | pays from | 2-step | 6-step |
|---|---|---|---|---|---|
| DeepCache (N=5) | 50 PLMS / 250 DDIM (RTX 2080) | 2.3x SD1.5, 4.1x LDM-4-G | T >= 2N+1 = 11 | no (1 hit) | only N=2, last 3 steps |
| Δ-DiT / uniform skip | 30-50 steps (A800, A100) | 1.03-1.34x | never cleanly | no | worst quality per x |
| ToCa (token, R=70%) | 20 DPM++ (GPU UNVERIFIED) | 1.93x, FID +0.24 | T >= 12 | no | prototype at 50% mask |
| AdaCache (per-video schedule) | 100 / 50 steps (A100) | up to 4.7x @720p | T >= 20 | no | schedule has 6 points |
| L2C (layer, learned router) | 10/20/50 steps | 1.10x / 1.27x / 1.30x | T >= 20 | no | needs trained router |
| TeaCache (δ on t-embed) | 50 steps Latte (A800) | 1.86x @ same VBench | T >= 15 | no | plausible, δ recalibrated |
| PAB (attention broadcast) | 50 steps (A100, 1 GPU) | 1.58x (10.5x = 4 GPUs) | T >= 30 | frame axis only | frame axis |
| Skip-Cache (65-75% + interval) | 50 steps (A100) | 1.57-2.20x | T >= 6, hits after 65% | no | yes, tail only |
| SortBlock (ranked blocks) | 50 steps (H100) | 2.40x, VBench -0.75 | T >= 6 (2 intervals) | no | best fit |
| FasterCache (CFA + CFG) | 30-150 steps (A100) | 1.62-1.68x | T >= 20 | CFG reuse only | yes |
| ERTACache (corrected schedule) | 30 steps (A800 40GB) | 2.47x | T >= 20 | no | needs offline profile |

What this changes for the build: the only reuse that can pay on the 2-step checkpoint is the frame axis
(Hop 3), and that is the one thing not yet measured here. Everything else waits for a 6-step take, where
the ranked block-group mask with linear extrapolation (Hop 4) is the best-measured training-free fit, at
a hard cap of 40 of 50 blocks and a per-step cos gate at 0.999.
