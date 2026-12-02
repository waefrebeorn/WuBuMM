# H3 engine: it runs end to end now — and here is exactly how it still differs from the reference

Runtime artifact (verified): `wubumm_h3_engine.exe` on the plain int8 weights, synthetic text embeds,
`H3_LATENT_T=13 … 1 step 32 32` → `rc=0`, 50 blocks, latent `24 x 13 x 2 x 2` written, 5008 B.
`tools/h3_make_dummy_text.c` (C, no python) produces the conditioning file; the take is a pipeline
check, not a quality claim.

## What was structurally wrong before this change

The old loop had **no latent space at all**: it packed 5376-wide noise straight into token rows,
Euler-stepped the residual hidden states (`x = x_before + dt*(x - x_before)`, where `dt` was a
hand-built 14.6 → 0.01 linear walk), applied the 96-wide video head once after the last step, and
saved rows instead of a latent. That cannot be made correct by tuning — the state space was wrong.

Now, per step: `latent → patchify → video_patch_proj → 50 blocks → final layer → unpatchify → Euler
in latent space`, with sigma from the reference schedule and AdaLN from the curve table.

## Reference contracts now implemented (and pinned to torch goldens)

| contract | source | state |
|---|---|---|
| sigma schedule `shift*base/(1+(shift-1)*base)`, base `linspace(1,0,N)`, endpoint exact | sampler_core.shifted_sigma_schedule | `wubumm_h3_time.c`, 182/214 values bit-identical to torch, rest ≤1e-6 |
| AdaLN curve table `lerp(table, t)` with `lower` clamped to `grid-2`, **no silu** | adaln_curve.interpolate_curve_table, `apply_silu = not use_adaln_curves` | same module, golden-checked |
| Euler `x' = ratio*x + (1-ratio)*x0`, `x0 = x - sigma*v` | sampler_core.euler_eta0_step / rf_velocity_to_x0 | same module, golden-checked |
| patchify order `[B,C,T,H,W] → rows (t,h,w), row = (c,pt,ph,pw)` | sampler_core.patchify_video_latent | inline in `wubumm_h3_engine.c` |
| token tags video=0, text=1, audio=2, else -1 | runtime/packing/sequences.py:84-87 | done (was text=0, video=1) |
| AdaLN params `(shift, scale, gate) x (attn, mlp)`, slot = `t_idx*3 + tag` | dit/_impl.py:967-971, adaln_proj `expand_ratio=6, modality_count=3` | engine's offsets match (shift 0, scale H, gate 2H) |
| eps: norm/qk/final all 1e-5; patch (1,2,2); latents_dim 24; audio 32 | model_loader/_impl.py:70-84 | engine matches |

## Known-wrong, verified against the checkpoint and the reference (NOT hand-waving)

1. **Text input contract is wrong.** The model takes 5120-dim text and projects it:
   `condition_proj [5376,5120] + bias`. The engine expects `[seq,5376]` and uses it raw.
   → text embeds must be read as 5120 and projected.
2. **`token_refiner` is not run at all.** The checkpoint ships 2 refiner blocks
   (`qkv [21504,5376]`, `out [5376,7168]`, `fc1 [28672,5376]`, `fc2 [5376,14336]`, q/k norms, norm1/2)
   plus `token_refiner.final_norm [5376]`. The reference runs this over the conditioning tokens before
   the 50 DiT blocks. This is a whole missing stage, not a detail.
3. **Final layer ignores its own AdaLN.** `final_layer.adaln_proj.linear.weight [10752,8]`
   (`final_adaln_out_features = 2*5376`) gives `shift, scale`; the reference computes
   `normed = norm(h)*(1+scale) + shift` before `video_out`. The engine currently applies only
   `norm(h)*final_norm_w`.
4. **Attention is not causal.** The reference calls varlen SDPA with `cu_seqlens` and no causal flag —
   bidirectional within the sequence. The engine masks `j <= i`. Every generated token should see every
   other token in the take.
5. **No audio path.** `audio_patch_proj [5376,32]`, `final_layer.audio_out [32,5376]`, tag 2, and the
   audio clock (shift 3) are all absent; the engine generates video only.

## Speed: measured, and the reason it is slow

One step, 21 tokens, 50 blocks: **311.8 s**. At 5070 tokens (480x832, 13 latent frames) that
extrapolates to ~21 h/step. Cause is not I/O: `h3_init` loads all 19.27 GB of weights into RAM once.
It is the **scalar `gemv_i8`** per token. `gemm_int8_f32_batched` (AVX2 FMA, OpenMP over weight rows,
`C[s*M + r]`, per-row scales) already exists in `src/gemv_int8_fast.c` and measures 118 GFLOP/s at
N=256 vs 17 GFLOP/s serial. The engine does not call it. Rewriting `forward_block` to batch over the
token dimension is the single biggest available win (est. 20–70x on the GEMV portion), and it is also
where the causal-mask and full-attention fix belongs.

## Order of work (each item is one measurable step)

1. Batched `forward_block` (speed) + full attention (correctness) — same rewrite.
2. `condition_proj` + `token_refiner` stage (needs exporter support and a 5120-dim text input).
3. Final-layer AdaLN (`final_layer.adaln_proj`), then the audio heads + audio clock.
4. Only then: parity numbers against a reference take. Everything above is a precondition for a
   parity claim, not an optional polish pass.

## The conditioning stage, verbatim from the reference (needed to close gap 1 and 2)

`MiniMaxH3DiTModel._encode_condition` (dit/_impl.py:1206-1240):

    text_rows = prompt_embeds[:text_length]        # [T, 5120]
    projected = condition_proj(text_rows)          # -> [T, 5376]
    refined   = token_refiner(projected)           # 2 blocks, then RMSNorm
    # `refined` becomes the text rows of the packed sequence

`MiniMaxH3TokenRefinerBlock.forward` — a plain pre-LN transformer block with **no AdaLN and no RoPE**
(`rope_cache=None`), full (non-causal) attention over the text tokens only:

    h = h + attn(norm1(h))
    h = h + mlp(norm2(h))
    return h

`MiniMaxH3TokenRefiner.forward`: run both blocks, then `final_norm` (RMSNorm, eps 1e-5).

Weights to export (checkpoint shapes, all present):
    condition_proj.weight [5376,5120] + bias [5376]
    token_refiner.blocks.{0,1}.attn.qkv_proj.weight [21504,5376]
    token_refiner.blocks.{0,1}.attn.out_proj.weight [5376,7168]
    token_refiner.blocks.{0,1}.attn.q_norm.weight [128]
    token_refiner.blocks.{0,1}.attn.k_norm.weight [128]
    token_refiner.blocks.{0,1}.mlp.fc1.weight [28672,5376]
    token_refiner.blocks.{0,1}.mlp.fc2.weight [5376,14336]
    token_refiner.blocks.{0,1}.norm1.weight [5376]
    token_refiner.blocks.{0,1}.norm2.weight [5376]
    token_refiner.final_norm.weight [5376]

The engine's text input contract must change with it: read `[T, 5120]`, not `[T, 5376]`.

## Done since the first run

- `forward_block` is batched over tokens (`gemm_int8_f32_batched`): one step at 21 tokens went
  **311.8 s -> 7.2 s** (43x), and the result is bit-stable across runs (identical md5).
- Attention is full, not causal, with a 1024-row query block (the ncnn cap) so scores are bounded.
- Final-layer AdaLN is wired: `norm(h)*(1+scale)+shift` from `final_layer.adaln_proj` [10752,8].
- New C tools: `h3_latent_stats` (finiteness/rms/histogram gate) and the engine links statically so a
  bare `./engine.exe` runs without MSYS DLLs on PATH (libgomp-1.dll bit the first background run).

## The reference forward is not video-only: audio tokens are always in the sequence

`MiniMaxH3DiTModel.forward` (`runtime/dit/_impl.py:1051,1373`) takes **packed kwargs** and *requires*
both streams:

    x                    video latent rows  -> returns rows of width latents_dim * prod(patch_size)
    audio_x              audio latent rows  -> returns rows of width audio_latents_dim
    img_position_ids, unique_timesteps, inverse_indices, update_mask, ...
    returns (video_rows, audio_rows)

`FORWARD_SUPPORTED_KWARGS` is validated and any unexpected kwarg is a TypeError, so there is no
"video only" entry point. The audio rows are part of the single attention sequence, exactly as the
token tags say (video 0 / text 1 / audio 2).

**Consequence for parity work:** our engine's sequence is text + video only. Every time the reference
would have audio rows attending to video rows, we are missing units of attention context. Two runs
(ours and the reference) cannot be compared step by step until the audio branch exists, because the
difference would be structural, not numerical.

So the order of work is now fixed by the reference contract, not by preference:

1. **audio branch** in the engine -- `audio_patch_proj`, audio rows in the packed sequence with tag 2,
   per-token AdaLN slot selection for audio, and `final_layer.audio_out` (+ audio unpatchify).
   Weights for all of these are already in the checkpoint; the exporter just has to emit them.
2. **reference trajectory**: `MiniMaxH3DiTModel` instantiated directly from
   `minimax_h3_pi4step_f16.safetensors` (the vendored loader in `runtime/model_loader/` is
   ComfyUI-coupled, so assign tensors per block in fp32 to dodge a 38 GB peak read), one real
   geometry, the real 49-step schedule, dumping `(video_rows, audio_rows)` per step.
3. **step-by-step diff** against the engine, which is also the first honest quality measurement.

Anything that claims take quality before step 1 lands is measuring our own bug, not H3.

## The oracle runs: the reference DiT executes on this machine, fp32, in 3 GB

`tools/ref_h3_oracle.py` drives `MiniMaxH3DiTModel` itself (reference class + reference packer), not a
snippet of ours. First successful run, latent 13x2x2:

    packed: seq_len 64 (used 47), video 13, audio 26, text 8
    resident model-level tensors: 32 / 2.98 GB fp32
    streaming 50 blocks
    video out (13, 96) rms 1.265597939491272
    audio out (26, 32) rms 1.5393524169921875

How it fits in 3 GB when the model is 38.6 GB fp32: `blocks.N` parameters are pulled from the
checkpoint just before their block runs and released after. Everything else (embeddings, refiner,
final layer, the AdaLN curve table) is 2.98 GB and stays resident.

Three hard-won facts baked into the file:

1. **`safetensors.safe_open(...).get_tensor()` segfaults** on this 19 GB file (mmap path). A plain
   header+seek numpy reader works, and is what every golden script here already used.
2. **A `meta` Parameter cannot be assigned** -- `p.data = t` raises "incompatible tensor type". The
   supported route is `load_state_dict(..., assign=True)`, which is what the resident tensors use.
3. **`refined_prompt_embeds_length=None` means "the model refines for you"**: the model then runs
   `condition_proj` + token refiner on 5120-wide text itself. Passing an int instead demands
   5376-wide (already refined) embeddings and raises "refined prompt embedding width must be 5376".

Structural facts the packer states outright, which our engine does not yet implement:

    layout      [text | audio | video | pad], padded to PACKED_ALIGNMENT (47 used -> 64)
    audio rows  audio_t * audio_channel  (13 x 2 = 26 for a 13-frame latent, stereo)
    tags        text 1, audio 2, video 0, pad -1
    cu_seqlens  [0, used, seq_len]  -> the pad is a *separate document* (document_id 1), i.e. the pad
                rows do not attend to the real sequence
    audio t     text_len + arange(audio_t), repeated per channel
    audio w     _audio_width_positions(steps, channels, left=w_grid[0], right=w_grid[-1])
    video t     _video_t_grid(latent_t, float(text_len))

The last three lines are RoPE inputs. If our rope t-grid differs from `_video_t_grid`, every video
token's rotation is wrong -- and the rope gates we have only prove our own consistency.

## First whole-model comparison: the input stages are exact, block 0 is where the gap starts

`tools/cmp_h3_oracle.py` feeds the engine literally the tensors the oracle consumed (H3_INIT_ROWS96
bypasses the latent<->rows layout on purpose) and diffs the final layer's rows. First result on the
47-row sequence (text 8 | audio 26 | video 13), t = 1.0:

    video rows: cos 0.976524770  max|diff| 2.108  rms 2.243251 vs 2.332575   FAIL
    convrot weights instead: cos 0.975811720                                    (no better)

So quantisation is *not* the dominant term -- convrot, which is 6x better per matrix, does not move the
number. Bisecting the stages instead:

    packed video/audio embedding   cos 1.000000000 / 1.000000119  (max|d| 3.8e-6, 6.7e-6)   EXACT
    rope tables (47 x 96)          max|d| 2.5e-6 on cos, 2.4e-6 on sin                      EXACT
    engine inv_freq vs 10000^(-2k/32)  max|d| 0.0                                            EXACT

Per-block, engine vs oracle (`tools/cmp_h3_blocks.py`, oracle trace = 64-row blocks, engine 47):

    blk  0  cos 0.992758870     blk 19  0.997883797     blk 30  0.963279545
    blk  1  cos 0.998265743     blk 20  0.996353447     blk 35  0.908180594
    blk  5  cos 0.998450935     blk 26  0.992688477     blk 40  0.756125689
    blk 10  cos 0.998405159     blk 28  0.986839414     blk 43  0.711451113

Two facts worth more than the headline number:

1. **Block 0 is 0.99276 here but 0.99998 in the isolated block gate.** The isolated gate ran 8 random
   tokens with RoPE forced to identity; this runs 47 real tokens with the real rotary basis. Same
   weights, same code -- so the 7e-3 is input-dependent, and the isolated gate was flattering us.
2. **The gap grows exactly where the residual stream explodes** (rms 108 -> 380 -> 550 -> 2500), the
   same shape as the synthetic 50-block stack. A relative error held at ~2e-3 through block 25 says the
   per-block math is close; the collapse after block 30 says something amplifies without bound.

AdaLN slot contract, learned the hard way: `inverse_indices` is the **timestep** index per row, not the
modality. The model forms the slot itself as `inverse_indices * ADALN_MODALITY_COUNT + token_tags`
(_impl.py:1592) and validates the value against `len(unique_timesteps)`. Feeding tag-derived values
raises `inverse_indices contains a value outside unique_timesteps`; feeding zeros is correct for a
single-timestep forward. A harness that gets this wrong looks exactly like an engine bug (cos 0.9765).

## Why a 480x832 take is not 90 seconds: the arithmetic, not a guess

A 13-frame 480x832 latent is 30x52 patches = 5,070 video rows, so 5,078 tokens. Per DiT block the
matrix work is roughly

    qkv + o    4 x 5078 x 5376 x 5376   = 0.59 TFLOP
    mlp        3 x 5078 x 5376 x 14336  = 1.17 TFLOP
    total      ~1.8 TFLOP per block, x50 = ~90 TFLOP per denoise step

At the ~50 GFLOP/s this Ryzen 5 3600 sustains on the int8 GEMV/GEMM path, one step is ~30 minutes, so a
20-step take is ~10 hours. Measured supports it: 216 tokens = 83 s (dominated by the same fixed weight
traffic), and the 480x832 run is still inside `step 1/1` after 40 minutes at block 3+.

Consequence for the build order: **the take path needs the GPU (or a blocked sgemm) before sampler
quality matters.** Spending the next week on a 0.98 -> 0.999 parity chase while a take costs 10 hours
would be polishing a machine that cannot ship a clip. The parity work still gates correctness, but the
throughput number is now a stated constraint rather than a surprise.

The earlier `rc=15` on this same geometry was transient: the identical command now runs past block 0
and keeps going, so it was memory pressure from the other processes of the moment, not a code limit.

## The bug that the isolated gate could not see: partial rotary applied across the whole head

Whole-model cos went **0.9765 -> 0.9987** (max|diff| 2.108 -> 0.647) from one two-line fix.

Symptom that pinned it: the engine's block-0 output on the real 47-row sequence read 0.99276 against
the fp32 reference, rms 112.85 vs 107.86, while the same block on 8 random tokens read 0.99998. Same
weights, same code -- so the difference had to be something the isolated gate removed: RoPE, which that
gate forced to identity. Checking the rope *tables* found nothing (max|d| 2.5e-6), so the error was in
how they were applied:

    bug   for (int d = 0; d < HD/2; d++)      /* 64 pairs over the full 128-dim head */
              pairs qr[d] with qr[d + HD/2]  /* offset 64 */
    ref   rotary_dim = 6 * rope_inv_freq_len = 96, _rotate_half on that slice only:
          chunk(-1, 2) -> cat(-x2, x1), i.e. 48 pairs, d with d+48, dims 96..127 untouched

With cos=1, sin=0 both forms are identical, which is why the identity-rope gate was blind to it.

After the fix, per block against the oracle:

    blk 0  0.999973655      blk 20 0.999991059      blk 36 0.999023557
    blk 5  0.999991477      blk 30 0.999955595      blk 40 0.994828522
    blk 10 0.999991477      blk 33 0.999729156      blk 43 0.987759531

Twenty-seven consecutive blocks at 0.99999, rms matching to four decimals. The drift only becomes
visible after block 36, exactly where the residual stream climbs 1084 -> 2446, i.e. where int8 weight
error has somewhere to accumulate. `first block below 0.999: 37`.

Whole model, final video rows, 47-token sequence, t=1.0:

    plain   cos 0.998680115   max|diff| 0.6469   rms 2.281495 vs 2.332575
    convrot cos 0.993957937   max|diff| 1.397    rms 2.218177 vs 2.332575

Convrot is now clearly *worse* over the full stack although it is better per single block (0.999996 vs
0.999983). That inversion is the open question -- and it means plain int8 is the base to keep.

Decomposition that made this findable (`tools/cmp_h3_block0_decomp.py`, all four numbers on one input):

    A  fp32 block(oracle input) vs oracle trace   cos 1.000000119   <- harness and rope call are right
    B  fp32 block(engine input) vs A              cos 0.999988258   <- our input costs only 1.2e-5
    C  engine block-0 vs A                        cos 0.992758870   <- BEFORE the fix
    D  engine block-0 vs B                        cos 0.992786825   <- BEFORE the fix

Hand-edited traps in this loop, both silent:

* `rope_cache` for a block is ONE combined `[S, 96]` = `cat(cos[:48], sin[:48])`; the block splits it
  itself (`_apply_rope_qk`, attention.py:262). Passing separate cos and sin makes it read sin from
  `cos[:, 48:]`, which produced a 5% error that looked exactly like an engine bug.
* the packed block takes `[seq, hidden]` with no batch dim, and `cu_seqlens` as `[0, seq]`.

## The audio head is now a verifiable output, and the refiner is ruled out as the limiter

The final layer computes `video_out(h)` and `audio_out(h)` over the **same** normed+modulated hidden
state (one modality for the final layer, `_impl.py:1048`), then selects rows. The engine now does both:

    video rows  cos 0.998680115   max|diff| 0.6469   rms 2.281495 vs 2.332575
    audio rows  cos 0.996355116   max|diff| 0.53     rms 1.273575 vs 1.283965

Audio sits lower than video because the audio rows are themselves noise (their own rms is 1.28), but it
is the same order, which is what a shared hidden state should give.

Next question was whether the refiner's 1.3e-4 text error drives the residual gap. It does not:
`H3_TEXT_ROWS=<file>` overrides the refined conditioning with the oracle's own rows, and

    with our refiner     video cos 0.998680115
    with oracle's rows   video cos 0.998646736     <- slightly WORSE, i.e. refiner error is not limiting

So all of the remaining 1.3e-3 lives in the 50 int8 DiT blocks, not in conditioning. The final layer is
not implicated either: `final_layer_video_out_weight.f32` and `audio_out_weight.f32` are exported **fp32**
(2,064,384 and 688,128 bytes, n=516096), so the head is exact given a correct hidden state.

Where that leaves the ladder, honestly:

    embeddings    1.000000000     rope        exact (1 ulp)      final layer   exact (fp32)
    refiner       0.99987         blocks 0-26 ~0.99999           blocks 37+   0.9985 -> 0.9878
    whole model   0.998680 (video) / 0.996355 (audio)

The degradation tracks the residual stream (rms 250 -> 2446) and the exporter's own matrix-level error,
whose worst entries are in late blocks (block 43 `ff2` at 1.5e-2 relative). That is the concrete target:
those matrices need more than int8, via mixed precision per matrix rather than a global bit-width.

## Attention was 1.5 GFLOP/s: measured, then fixed to 18-21x faster with identical output

The 480x832 run (5,078 tokens) had not finished 10 of 50 blocks after **87 minutes** -- days per clip --
while 216 tokens does 50 blocks in 83 s. `tools/bench_h3_attn.c` times the engine's own `attention_full`
via the include-the-TU trick, so the number is the shipped function:

    n= 216    0.43 s     1.5 GFLOPS
    n=1024   10.11 s     1.5 GFLOPS      (quadratic in n, as an O(n^2) attention should be)

1.5 GFLOPS is the tell: the score loop was a scalar `double` multiply-add, one element at a time, and the
softmax called `expf` per element (1.4 G calls per block at take size). Three changes, each measured:

    AVX2 f32 dots, 8-lane accumulate          1024: 10.11 -> 2.76 s
    4-way unrolled keys (latency hiding)      1024:  2.76 -> 2.35 s
    vector exp256 (poly + exponent field)     1024:  2.35 -> 1.54 s
    OpenMP over heads, per-thread scores      1024:  1.54 -> 0.55 s   <- 18.4x total

    n= 216   0.43 -> 0.02 s  (21x, 44 GFLOPS peak)
    n=1024  10.11 -> 0.55 s  (18x, 27 GFLOPS)

The checksum of the output is bit-identical across all four versions (`sum -14.938` at n=1024), and the
whole-model parity is unchanged: video cos 0.998680115 exactly as before, audio 0.996355116 ->
0.996355236 (one more f32 accumulation order, 6th decimal).

Two notes for whoever touches this next:

* The shared `scores` scratch cannot be used inside the parallel region -- heads would race on the same
  rows. Each thread now allocates `H3_QBLK * n` floats (~20 MB at take size) and frees it. That is the
  cost of the head parallelisation and it is small next to the 19 GB of weights.
* `H3_ATTN_SCALAR=1` keeps the old scalar path alive as the A/B baseline. The refiner gate was written
  against it, so never delete it while that gate exists.

## At take size the speedup is only 3.4x, and the reason is measurable

The 18x above is the n=1024 number. At the geometry a real clip needs it is much smaller:

    n= 216   0.43 -> 0.02 s    (21x)
    n=1024  10.11 -> 0.55 s    (18x)
    n=2048     --  -> 9.46 s   (12 threads) / 23.37 s (1 thread)  <- scaling collapses
    n=5078    249 -> 72.07 s   (3.4x)   <- a 480x832 13-frame take

Thread scaling at n=2048, measured: 1 thread 23.37 s (2.6 GFLOPS), 4 threads 10.20 s (5.9), 12 threads
9.46 s (6.4). Past four threads nothing is gained, and per-thread throughput is ~2.5 GFLOPS whether n is
1024 or 5078. Two candidate causes were ruled out by measurement, not by argument:

* score-buffer size: shrinking H3_QBLK 1024 -> 128 changed take-size time by 0.6% (73.21 -> 72.73 s)
* score-buffer page faults: moving the per-head malloc out to one shared pool (indexed by thread id)
  changed 73.21 -> 72.07 s

What is left is the K/V access pattern: for each key row the head slice is 128 contiguous floats but
consecutive keys are 28,672 B apart (`IH = HD * heads`), so the score loop streams with a 448-cache-line
stride and no reuse -- arithmetic intensity ~0.06 flop/byte, which at ~25 GB/s caps it at ~1.9 GFLOPS per
core. That matches the 2.5 GFLOPS measured. The fix is key blocking (flash-style: hold a 256-key panel in
L2 and sweep query rows inside it so each K/V byte is reused), not more unrolling.

Budget today at 480x832: 72 s of attention + ~36 s of int8 GEMM per block, so ~1.8 h per denoise step and
days per clip. Still not shippable -- but it is 3.4x closer and the remaining cost is now located.

## Key-blocked attention: 7.1x at take size, same answer

`attention_tiled` (src, `H3_QB 128` query rows x `H3_KB 256` key panel, online softmax) holds the K/V
panel in L2 and sweeps 128 query rows through it, so each K/V byte is reused 128 times instead of being
re-streamed per row. Measured on the shipped function:

    n= 216    0.02 s   (was 0.43 scalar, 0.06 row-at-a-time AVX2)
    n=1024    0.55 -> same order, 12 threads
    n=2048    9.46 -> 1.65 s    (36.5 GFLOPS)
    n=5078   72.07 -> 10.09 s   (36.6 GFLOPS)   <- 480x832 13-frame take, 7.1x

Correctness was checked the only way that counts: the bench's output checksum against the f64 scalar
reference at n = 216, 256, 300, 512, 1024, 2048 and 5078, all identical (-14.938 at n=1024, -29.288 at
n=2048, -71.933 at n=5078). Whole-model parity is unchanged: video 0.998680055 (was 0.998680115),
audio 0.996355057.

One false alarm worth recording: an intermediate run reported n=2048 sum -1052.741 and looked like a
broken multi-panel rescale. It was the benchmark's argv parsing overwriting its own size array. The kernel
was right; the harness was wrong. Re-measured properly, the sums match exactly. Do not debug a kernel
against a harness you have not verified -- check the harness's own output for plausibility first.

## The real wall was the GEMM: 18.8 -> 162.6 GFLOP/s by tiling tokens

`tools/bench_h3_gemm.c` (the 7 int8 GEMMs of one DiT block, 385.4 M weights) was flat-out lying about the
cost of a take, and the reason was loop order:

    N=  128   block   0.60 s    165.0 GFLOP/s
    N= 1024   block  22.76 s     34.7 GFLOP/s     <- 4.8x collapse
    N= 4096   block 168.02 s     18.79 GFLOP/s    <- 8.8x collapse

`gemm_int8_f32_batched` looped `r` (output row, OpenMP) outside and tokens inside, so every output row
re-streamed the entire activation matrix from DRAM: at N=4096, K=5376 that is 88 MB x 7168 rows = 632 GB
for one q/k/v GEMM. The weights were already row-resident; the activations were not.

Fix: tile the token dimension so an activation tile stays in L3, and sweep all rows over it:

    NT = min(N, 8 MiB / (K * 4)) rounded down to a multiple of 32     (256 at K=5376, 128 at K=14336)

    N=  128   block   0.61 s    161.7 GFLOP/s
    N= 1024   block   4.85 s    162.8 GFLOP/s     (4.7x)
    N= 4096   block  19.42 s    162.6 GFLOP/s     (8.7x)

Throughput is now flat in N, which is what a correctly cached kernel looks like. Parity is bit-identical
to before the change (video 0.998680055, audio 0.996355057) because the per-row dot product is untouched
-- only the loop order around it moved.

Updated take arithmetic for 480x832 (5,078 tokens, one forward): ~24 s of GEMM + ~10 s of attention per
block, so ~34 s x 50 blocks = **28 minutes per denoise step** on the Ryzen 3600, down from 3.2 hours. With
a turbo LoRA at 2-6 forwards (see the h3-ncnn-vulkan note) a take is tens of minutes of DiT, not days.

## Borrowing WuBuTiling's method: gate first, then time, and sweep the panel

`~/code/WuBuTiling` measures nine tile/loop orders on the same GEMM and reports per-thread GFLOP/s. Two
of its findings applied to our int8 path immediately.

**1. Our kernel was at scalar speed.** Their scalar `i-k-j` reference is 32.7 GFLOP/s on one thread; our
AVX2 per-row dot measured **30.0**. The vector code was doing the arithmetic but converting every int8
weight to f32 *inside the token loop*, so each weight was converted once per token, and it kept one
accumulator instead of a register tile.

`src/gemm_int8_mr8.c` packs the current 8-row weight block once to an f32 panel laid out `[K][8]`, then
holds eight `__m256` accumulators (one per token) fed by a single 32-byte panel load:

    threads   row-dot        mr8        speedup
       1      30.0 GF/s    79.8 GF/s     2.66x     <- the kernel is right
       6     130.7         166.5         1.27x
      12     151.9         203.2         1.34x     <- bandwidth, not FLOPs, is the limit

Gate before timing, per their rule: cos 1.000000000, max|diff| 7.99e-06 (accummation order only).

**2. Panel sizing was 4x of performance, not 34%.** With `H3_GEMM_NT` swept on the K=5376 shape:

    NT=64    53.2 GF/s      NT=368  179.4
    NT=128   95.6           NT=512  202.9     <- best: ~11 MB activation panel in 32 MB L3
    NT=256  153.2           NT=1024 163.2     <- panel now competes with everything else

The rule is now `NT = 12 MiB / (K*4)` rounded to a multiple of 8. Measured again by K: mr8 wins at
K=5376 (1.34x) and *loses* at K=14336 (154.6 vs 163.6), so the dispatcher keeps row-dot for the ff-down
matrix. And it needs `N >= 256`: at 242 tokens the token loop has fewer iterations than threads, every
8-row block spawns a nearly empty parallel region, and the 47-token smoke went 12.7 s -> **45.3 s**. Both
conditions are in `gemm_int8_f32_batched`.

## Take-scale truth: 33.75 s per block, measured by differencing

`H3_MAX_BLOCKS` was added so a take-size block can be timed without running 50 of them:

    832x480 geometry, latent 13x52x30, 5104 tokens
      H3_MAX_BLOCKS=1   36.6 s
      H3_MAX_BLOCKS=5  171.6 s
      => slope 33.75 s/block, 2.85 s fixed

Before tiling + mr8 the same block was ~210 s of GEMM alone plus 249 s of attention. Consequences:

    1 forward (50 blocks)     28 min
    4-step turbo take         1 h 53 min        <- usable
    50-step take              23 h 30 min
    2-step take               57 min

## V2V / partial denoise entry exists now

The sampler is `x_s = x0 + s*eps` (Euler: `x_s2 = (s2/s1)*x_s1 + (1 - s2/s1)*x0`), so entering a schedule
at sigma s0 is `x_s0 = z0 + s0*eps`. Two env hooks:

    H3_INIT_LATENT=<file>    raw [24, T, H, W] f32 latent (the engine's own output format)
    H3_START_STEP=<k>        index into the same shifted schedule; work is proportional to the rest

Verified: re-entering at step 6 of 7 ran one step (13.0 s vs 90.3 s for all seven). Structure retention
scales with entry sigma as it should -- a 3-step run started from a latent at sigma 0.96 keeps cos 0.1438
with that latent where the same 3 steps from noise keep 0.0047.

Still missing for the face recipe: a regen **mask** (tile-only redraw), and pinning pass-1 audio rows so a
refine pass cannot re-roll the dialogue. Both are small once the entry point exists.

## Attention: the P*V loop was re-reading V once per query row

`bench_h3_attn` at take size (5,078 tokens) read 10.59 s / 34.9 GFLOP/s. Two defects in the P*V inner
loop:

1. the accumulator round-tripped through memory on **every 8 MACs**
   (`_mm256_storeu_ps(a+d, fmadd(w, loadu(vj+d), loadu(a+d)))` — a load and a store per vector FMA), and
2. the loop order was query-outer, key-inner, so **each query row re-read the whole V block**: at KB=256
   that is 128 KB per query, ~16 MB per 128x256 tile instead of 128 KB.

Rewritten as four queries x sixteen lanes with keys swept once and the accumulators held in eight ymm
registers (rows past the tile clamp to the last valid query so the inner loop stays branch-free; their
results are simply not stored). Then softmax moved to `exp2f(x*log2e)`, which is the same value as `expf`
to the last ulp.

    attention @5078 tokens   10.59 s -> 7.68 s   (48.2 GFLOP/s, 1.38x)
    checksum                 -71.933 before and after  <- identical, so the tiling is numerically inert
    model parity             audio rows cos 0.996355057, unchanged

A first attempt at the tiling wrote `acc` with plain stores instead of accumulating, and the bench checksum
caught it (`-71.933` -> `-2.931`). Keep the checksum in the bench: it is the only reason that bug did not
ship.

Take-scale block, differenced with `H3_MAX_BLOCKS`: 36.6/171.6 -> 34.1/164.7 => **32.65 s/block**.

## int8 activations: 2.9x GEMM for 4e-3 of model parity

`src/gemm_int8_q8.c` is the Q8 shape llama.cpp uses: quantize the activation per token row
(`scale = amax/127`), then `vpmaddubsw`/`vpmaddwd` for 32 MACs per instruction with the sign trick
(`|q|` unsigned x `w*sign(q)` signed). Results, gated against the f32 path:

    M=5376  K=5376    159.7 -> 381.8 GFLOP/s (2.39x)   gate cos 0.9999643
    M=14336 K=5376    161.4 -> 464.5 GFLOP/s (2.88x)   gate cos 0.9999643
    M=5376  K=14336   154.8 -> 442.5 GFLOP/s (2.86x)   gate cos 0.9999843

but the **model-level** gate says no: video rows 0.998680 -> 0.994608 with all GEMMs on q8, and 0.994419
with q8 restricted to the two MLP matrices. So the loss is not concentrated in the attention projections the
way a 0.35% activation error on Q would suggest — it is distributed, and it compounds across 350 GEMMs.
`H3_GEMM_Q8=1` keeps it opt-in for draft takes; the default f32 path is unchanged.

The fix that should recover parity while keeping the throughput is the packed-lane variant: repack the
weights so each `vpmaddwd` lane carries a *different* 32-element block, then the eight accumulator lanes are
eight block partial sums and one `cvtpi32_ps` + FMA with eight block scales replaces the per-block horizontal
sum entirely (and per-32 block scales cut the quantization error ~5.6x versus per-row). Written up here
before it is built so the measurement that decides it is already specified: per-GEMM gate cos >= 0.999995
and model parity >= 0.998.
