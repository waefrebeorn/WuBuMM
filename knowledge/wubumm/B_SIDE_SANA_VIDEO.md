# B-side: SANA-Video (WuBuMM's second model)

Requested 2026-11-30: *"pull this as b side and also a second model to run"* — the X post is
SANA-Video 2.5 by Enze Xie (NVIDIA). A-side stays MiniMax-H3; this becomes B.

## Verified facts (paper arXiv:2611.37711, submitted 2026-11-27)

- **16B total**: 14B hybrid video model + 2B **parallel audio stream**, joined by time-aligned
  cross-attention at every layer. Generates 5-15 s of **768p video WITH synchronised sound**.
- Linear attention keeps a **fixed-size state at any length** -> long-horizon generation without
  the KV growth that H3 pays.
- **Staged pre-training**: audio bootstrapped beside frozen LoRA-adapted video weights, then all
  16B train jointly.
- **Cross-latent few-step distillation**: 4- and 8-step students learn from the **33B MiniMax-H3
  teacher in its own latent space**; a Gauss-Newton pullback through a learned adapter lifts the
  realised cosine of the teacher update from 0.33 -> 0.88.
- Speed on one GB200: 4-step student = 5 s 768p + audio in **2.9 s** (~45x the 50-step teacher,
  6-7x few-step H3). 8-step student = 15 s clip in **14.7 s**, or **9.0 s** with Sol-Engine +
  MXFP8 + tiny VAE decoder. Beats both on HPSv3.
- Reference-bank fine-tuning: video+sound from multiple reference images/clips/sounds, following H3,
  each asset bound to a subject in the prompt.

**This is the same Sol-Engine** our `wubu-h3-sol-engine` skill covers, and the same teacher (H3)
WuBuMM already runs — so the B-side shares the student/teacher lineage rather than being unrelated.

## Status of weights (checked, not assumed)

- `https://nvlabs.github.io/Sana/Video25/` says: **"Model links will appear here at release."**
- HF API `?search=SANA-Video` (30 results) contains **no 2.5 repo**. Newest siblings:
  `SANA-Video_2.0_5B_720p` (3,271 dl) and `SANA-Video_2.0_5B_720p_4step` (3,177 dl).
- Code lives in `github.com/NVlabs/Sana` (main branch carries SANA-Video 2.0 support).

So 2.5 cannot be pulled yet. Pulling the closest runnable sibling now, which drops into the same
slot when 2.5 lands.

## Pulled (running, D: because C: is at 91%)

```
D:/AI/models/sana_video2/
  config.yaml                                              3,044 B
  adapters/SANA_Video_2.0_5B_720p_RL500_LoRA_rank128.pt   587,418,315 B  (0.55 GB)
  checkpoints/SANA_Video_2.0_5B_720p_4step.pth         17,871,905,340 B  (16.64 GB)
```

D: had 665 GB free before the pull.

## Why 2.0-5B-4step is the right stand-in

- Same **hybrid linear/softmax attention + Attention Residuals** backbone that 2.5 scales.
- **4 steps** — the few-step regime WuBuMM cares about, and the regime whose distillation 2.5
  improves (its 4-step student is the 2.9 s number).
- 5B fits an 8 GB card far better than 16B; 16.64 GB checkpoint still needs streaming/INT8, which
  is exactly the machinery WuBuMM already has (`convrot_i8_f16`, residency, r2x staging).

## Architecture as read from the reference config (`configs/sana_video2/SanaVideo2_5B_720p.yaml`)

```
model          SanaVideo2_5B
blocks         softmax_ratio 0.25   -> 3/4 of layers are LINEAR attention, 1/4 softmax
               linear_head_dim 128, softmax_head_dim 256
               attn_res_block_size 8   (Attention Residuals)
ffn            SwiGLU, mlp_ratio 4.0      <- NOT MoE (H3 is SSD-paged MoE)
pos embed      wan_rope, qk_norm, cross_norm
vae            LTX2VAE (LTX-2.3), latent_dim 128, downsample 32, stride [8,32,32]
text encoder   gemma-2-2b-it, caption_channels 2304, max_length 300
               plus a "chi_prompt" enhancement preamble
scheduler      flow matching, predict_flow_v, linear_flow
               flow_shift 6.0 train / 12.0 inference, flow_dpm-solver
data           81 frames @ 16 fps
```

### Why this fits 8 GB where 2.5 does not

- 5B at bf16 = ~10 GB (does not fit). At INT8 = ~5 GB, leaving room for activations.
- The LTX VAE compresses hard: **32x spatial, 8x temporal** -> a 768p clip's latent is a couple of
  million elements, not the tens of millions H3 carries.
- **Linear attention holds a fixed-size state**, so activation memory does not grow with clip length.
  This is the opposite of H3's problem and is why 15 s clips are feasible.
- 16B (2.5) would be ~16 GB at INT8 — needs the streaming path, not residency.

### Port implications (honest)

The block is **not** reusable from H3: linear attention + SwiGLU + no MoE + different RoPE is a
different module. What *is* shared: flow-matching scheduling, VAE plumbing, text-encode, tokenise,
and the INT8/ConvRot dequant machinery. So the B-side is a new block kernel plus reuse of the rails,
not a reskin of `h3vk2_safetensors_v2.c`.

## The kernel to port (`diffusion/model/nets/sana_video2_blocks.py`)

`GatedLinearAttention` is the 3/4-majority layer. Channel-first, per head, **no attention matrix**:

```python
q, k, v = qkv(x).reshape(B, T, 3, C).unbind(2)
q = q_norm(q).transpose(-1,-2).reshape(B, heads, head_dim, T)   # RMSNorm over channels
k = k_norm(k).transpose(-1,-2).reshape(B, heads, head_dim, T)
v = v.transpose(-1,-2).reshape(B, heads, head_dim, T)
q = rope_channel_first(q); k = rope_channel_first(k)
beta = sigmoid(beta_proj(x))            # per head, scalar gate
k_gated = k * beta
key_value = v @ k_gated.transpose(-1,-2)     # (B, heads, head_dim, head_dim)  <- FIXED STATE
out = key_value @ q                          # (B, heads, head_dim, T)
out = o_norm(out)                            # RMSNorm over head_dim (norm_dim=-2)
out = out * sigmoid(output_gate(x))
return proj(out)
```

**The state is `head_dim x head_dim` = 128x128 per head, independent of T.** That is the whole
reason 15-second clips cost no more memory than 1-second clips — the opposite of H3, whose KV/SSM
and MoE routing grow with length.

Two numerical notes that will matter for 1:1 parity:

1. **There is no softmax denominator.** The comment says the former ReLU-kernel denominator was
   scalar along `head_dim` and got cancelled by the following RMSNorm. So `out` is an unnormalised
   sum over T tokens and **its magnitude grows linearly with T**. The accumulation must be fp32;
   fp16 accumulation over a long clip will lose the tail.
2. Order is `(v @ k^T) @ q`, i.e. state-then-query, not `(q @ k^T) @ v`. Associativity differs in
   floating point, so a port must follow this exact order to match.

`GatedSoftmaxAttention` (the 1/4 anchor layers) is a plain `scaled_dot_product_attention` with the
same q/k RMSNorm, RoPE, and output gate — cheap to write, and it can reuse H3's existing SDPA shader.

Post-script on both: `out * sigmoid(output_gate(x))` — a **learned output gate per layer**, mirrored
by `attn_res_block_size: 8` (Attention Residuals) at the block level.

### Block structure (`SanaVideo2Block.forward`)

```
x -> norm1 (LayerNorm, elementwise_affine=False, eps 1e-6)
   -> modulate(shift_msa, scale_msa)         # from t + scale_shift_table[6, C]
   -> attn (linear | softmax)  -> *gate_msa  -> + x
   -> cross_attn(x, y)                       # text/y cross-attention  -> + x
   -> norm2 -> modulate(shift_mlp, scale_mlp) -> SwiGLU mlp -> *gate_mlp -> + x
```

- `scale_shift_table` is a learned `[6, C]` table **added to the timestep embedding** then chunked
  into the six shift/scale/gate vectors. Not a pure projection — the table is a parameter.
- Modulation can be **per-token** (`t.ndim > 2` -> `token_groups`), not just per-batch.
- Every block also has `cross_attn` to the text embedding, so text is injected **32 times**, not once.

### Attention Residuals (`attn_res_block_size: 8`)

The block exposes `forward_attn_sublayer` / `forward_mlp_sublayer` which return the **delta without
accumulating it** ("Return the ... delta without accumulating it"). The caller owns the residual
mixing: across a group of 8 blocks, completed block states are aggregated by a *learned attention*
(`BlockAttentionResidual.attend(attn_proj, completed, partial)`, with a `key_norm` over the stacked
values) rather than a plain `x += delta`.

Port consequence: **the residual is a module, not a `+`.** A C11 port that accumulates deltas
directly will diverge from the reference even with every kernel bit-exact. This is the piece most
likely to be missed.

### Attention Residuals, exact (`BlockAttentionResidual`)

```python
attn_proj / mlp_proj / final_proj : Linear(hidden, 1, bias=False)   # a learned DEPTH direction
key_norm                          : DepthRMSNorm(eps=1e-6)          # RMS over the depth axis
logits  = einsum("d,nbtd->nbt", query, keys)     # one scalar per (token, batch, source)
weights = softmax(logits, dim=0)                 # softmax ACROSS DEPTH, not across tokens
out     = einsum("nbt,nbtd->btd", weights, values)
```

The inference loop (`_forward_attn_res_inference`) allocates `values/keys` of
`ceil(depth/attn_res_block_size)+2 = 6` slots, seeds `values[0] = x`, and for each of the 32 blocks:

1. `hidden = attend_buffer(attn_proj, values, keys, active_count, partial_block)` — the running
   partial sum of the current 8-block group is written into slot `active_count` and attends too.
2. `partial_block += block.forward_attn_sublayer(hidden, y, t0, ...)`
3. `hidden = attend_buffer(mlp_proj, ...)`; `partial_block += block.forward_mlp_sublayer(hidden, t0)`
4. at the end of each group: `values[active_count] = partial_block`, `keys[...] = key_norm(...)`,
   `active_count += 1`, `partial_block = None`
5. finally `attend_buffer(final_proj, values, keys, active_count, None)`

**All three projections are zero-initialised.** So at init every logit is 0, the softmax is uniform,
and Attention Residuals degenerates to a **plain mean over depth**. The network learns to deviate
from averaging. Consequences for a port:

- It is numerically gentle — no runaway weights at init.
- Bits matter: a mean is not order-sensitive, but `softmax` over the *depth* axis with
  `DepthRMSNorm` keys is. `DepthRMSNorm` normalises **across the stacked depth sources**, so its
  statistics depend on how many sources are active (1..5). That count changes every block, so the
  norm is not a fixed function — it must be recomputed per attendance, exactly as written.
- The op itself is tiny (C-length dots, <=6-way softmax, weighted sum): cheap in C11, and it is the
  piece whose omission silently ruins parity while every matmul still looks correct.

### Model-level forward (`SanaVideo2.forward`)

```
f,h,w = x.shape[-3:] // patch_size            # latent grid -> token grid
x = x_embedder(x)                             # patchify LTX latent (C=128) -> 2560 tokens
rope_linear  = rope_linear((f,h,w))           # head_dim 128  (the 24 linear layers)
rope_softmax = rope_softmax((f,h,w))          # head_dim 256  (the 8 softmax layers)
t  = t_embedder(timestep); t0 = t_block(t)    # t0 is the per-block modulation condition
y  = y_embedder(text) -> attention_y_norm     # gemma-2-2b embeddings, 2304 -> 2560
x = _forward_attn_res_inference(x, y, t0, mask, rope_linear, rope_softmax)
return _unpatchify(final_layer(x, t))
```

**Two RoPE tables, not one.** `_rope_for_layer` picks `rope_softmax` when
`block_attention_types[i] == "softmax"` and `rope_linear` otherwise, because the two layer families
have different head dims (256 vs 128) and therefore different frequency schedules. A port that
builds one table and shares it across all 32 blocks will be wrong on 8 of them.

Pipeline order is: `final_layer(x, t)` (with the timestep, not just x) -> `_unpatchify`.

## VERIFIED — reference instantiated, dims match the paper exactly

Run on the dedicated venv `D:/venvs/sana` (py3.11.15, torch 2.9.1+cu128, diffusers 0.39.0,
transformers 4.57.3, fla v0.3.2). Live construction of `SanaVideo2_5B()`, not doc-scraping:

```
depth 32 · hidden 2560 · params 4,466,980,960  == expected 4,466,980,960  MATCH
attn_types Counter({'linear': 24, 'softmax': 8})  anchors [3,7,11,15,19,23,27,31]
block0 GatedLinearAttention: 20 heads x 128
GatedSoftmaxAttention      : 10 heads x 256
attn_res_block_size 8
```

Weight integrity (after two interrupted resumes), sha256 vs HF-recorded LFS blobs:
`ckpt e4902fe1b2418783a84e9d3f5d66b857f90c853065da34534342988832b02654` ✓
`adapter d6b531e60a8f45e9e8214a3ac203cd76d4e18425fadb7eff7990ee1f79b839af` ✓ (both exact)

Hardware: **63.9 GB RAM (44 GB free), 8,192 MiB VRAM**. 5B in bf16 is ~10 GB, so a GPU reference
run OOMs on this card; the reference capture runs on CPU, where ~18 GB fp32 also fits.

### Windows/portability fixes the reference needed (real deps, no stubs)

- `fla`: PyPI wheel has no `fla.modules`; upstream main requires transformers 5.x. **v0.3.2 is the
  version that satisfies the repo's `transformers==4.57.3` AND provides `fla.modules.ShortConvolution`.**
- `mmcv==1.7.2`: builds from source with `--no-build-isolation` and `setuptools<80`; its NPU module
  crashes on py3.11 because `hasattr()` fires diffusers' PEP 562 lazy `__getattr__` mid-`sys.modules`
  iteration — fixed by iterating a snapshot.
- `fcntl`: POSIX-only; the WIDS loader needs `flock`. Implemented on `msvcrt` (real locking, verified).
- Never install this stack into `WuBuMedia/.venv_win`: the repo pins torch 2.9.1 and will silently
  re-resolve torch 2.6.0+cu124 away.

## VERIFIED — first real fp32 forward (reference activations captured)

`capture_ref_activations.py` builds the model, loads the published checkpoint, and runs one forward on
CPU with deterministic synthetic inputs (seed 1234; latent `1x128x1x8x8` = 64 tokens; zero text
embedding `1x300x2304`; timestep 0.5). Outputs land in `D:/AI/models/sana_video2/ref_activations/`.

```
built SanaVideo2 params 4,466,980,960
weights loaded fp32: missing=1 unexpected=0   (pos_embed only)
  exact upcast y_embedder.y_embedding: bfloat16 -> float32 (lossless)
params confirmed torch.float32 (native, not cast)
FORWARD OK  out (1, 128, 1, 8, 8) finite True
  x_embedder   (1, 64, 2560) mean +0.017517 std 0.955812
  final_layer  (1, 64, 128) mean +0.005007 std 0.763339
```

### Four traps that produced plausible-but-fake references

1. **`_normalize_model_state_dict` returns a WRAPPER** — `{"state_dict": inner}`. Passing the wrapper
   to `load_state_dict` leaves **every** weight at random init and still forwards to finite numbers
   (`x_embedder` std 0.315 instead of 0.956). The official path unwraps `["state_dict"]`.
2. **`pos_embed` must be deleted, not loaded.** It is a zero buffer
   (`register_buffer("pos_embed", torch.zeros(...))`) and `pos_embed_type` must be `wan_rope`; RoPE
   replaces it. Whitelist exactly that key and assert `count_nonzero == 0`.
3. **`load_state_dict(..., assign=True)` re-parameterises the module with checkpoint tensors**, so a
   bf16 checkpoint tensor makes the model non-fp32. The published ckpt is fp32 for 796/797 tensors;
   the only bf16 one is `y_embedder.y_embedding` (300x2304, the learned null-prompt embedding).
4. **A cast is not a widening.** `model.to(bf16).float()` = bf16 precision in fp32 storage — invalid
   ground truth. bf16 -> fp32 *up*cast is exact (8 mantissa bits ⊂ 23) and is the only cast allowed
   here. True fp32 comes from `torch.load(..., mmap=True)` + unwrap + `assign=True` (disk-backed, no
   second resident copy) — peak stays inside 64 GB.

**Determinism proven:** two full runs produced byte-identical artifacts —
`sha256 6a029acf38fb492132810202f95272e3479ee432f1084f21a715b3137085f865` for both
`ref_small.pt` and `ref_small_run1.pt` (3,521,453 B). A parity target that is not reproducible is
worthless, so this gate runs before any C11 comparison.

**First C11 parity gate passed** — `src/sana/xemb_parity.c` (C11, `-O2 -Wall -Wextra` clean) reads
raw fp32 exports (`export_ref_for_c11.py`, no `.pt` reader needed) and computes the patch-embedding
projection `out[t][h] = Σ_c x[t][c]·W[h][c] + b[h]`:

```
tokens=64 channels=128 hidden=2560
cos=1.000000000  max_abs=3.815e-06  mean_abs=1.192e-07   PARITY OK
```

`max_abs 3.8e-06` is accumulation-order (double accumulator vs torch's fp32 BLAS on a 128-length dot),
not a layout bug — the export itself proved bit-exact (`max_abs 0.0`). The gate derives all shapes from
file sizes and refuses to run on a mismatch; its first version did exactly that and caught a bad
`tokens` derivation in my own code.

**Block-0 MLP sublayer parity PASSED, and adjudicated** — `src/sana/block_mlp_parity.c` implements
`forward_mlp_sublayer` exactly (LayerNorm eps 1e-6 no-affine → `t2i_modulate` → SwiGLU → `gate_mlp *`),
checked stage by stage against the real module:

```
tokens=64 C=2560 FF=10240
normed     cos=1.000000000 rel_L2=6.786e-08 ok
mlp_input  cos=1.000000000 rel_L2=7.419e-08 ok
mlp_out    cos=1.000000000 rel_L2=2.479e-07 ok
delta      cos=1.000000000 rel_L2=2.137e-07 ok   BLOCK-MLP PARITY OK
```

**The absolute-error gate was wrong and I fixed the metric, not the tolerance.** An absolute `1e-4`
threshold is meaningless across tensors whose scales differ by orders (hidden ~O(1), `delta` std 45.5),
so the first run "failed" at `max_abs 5.5e-04` while every stage had `cos = 1.000000000`. A float64
recomputation (`tools/sana_audit_block_mlp.py`) adjudicates who is accurate:

```
torch fp32 ref vs float64 truth: rel_L2=2.171e-07
C11 double-acc vs float64 truth: rel_L2=7.205e-08   <- 3x closer
```

The error was entirely the reference's fp32 BLAS; the C11 port is the more accurate implementation.
Gate rule from here on: `cos >= 0.999999 AND rel_L2 <= 1e-6`, with a float64 adjudication whenever a
gate trips — never a loosened tolerance.

**Block-0 GatedLinearAttention parity PASSED (all 12 stages)** — `src/sana/block_attn_parity.c`:

```
T=64 C=2560 heads=20 dim=128 rope_pairs=64 rope_heads=1
q_normed/k_normed/v/q_rope/k_rope/beta/k_gated/key_value/pre_onorm/post_onorm/gated/out
   all cos=1.000000000, worst rel_L2=3.200e-07, BLOCK-ATTN PARITY OK   (2.0 s)
float64 adjudication: torch ref 1.523e-07 | C11 3.142e-08  -> C11 5x closer
```

Facts that had to be read, not assumed:
- **The RoPE table is `(1, 1, T, R)` complex128 and broadcast across heads** — a per-head table would
  have silently mis-indexed. The gate derives `rope_heads` from the file size and accepts 1 or `heads`.
- **RoPE is computed in float64** (`.double()` in `_apply_rope_channel_first`), so the export is `.f64`
  and the C11 rotation is double; exporting float32 angles would have injected avoidable error.
- **`o_norm` uses `norm_dim=-2`** with `weight_shape[norm_dim] = -1`, i.e. the weight broadcasts along
  `dim`, not the last axis. `norms.py:182` is the real class (`fastlinear/.../norm.py` has no `norm_dim`).
- `qkv` has **no bias**; `beta_proj` is per-head and broadcast across `dim`.
- Scale sanity: `key_value` std 594.8, `pre_onorm` max_abs 0.31 — yet `rel_L2` 1.8e-07. This is the
  clearest proof that absolute-error gates are meaningless and `rel_L2` is the correct measure.

## Full block parity — VERIFIED (2026-12-01)

A complete `SanaVideo2Block` (block 0, linear-attention layer) now runs in C11 and matches the PyTorch
reference at every stage. This is the unit a 32-deep stack is built from; with it green, stacking is
plumbing rather than discovery.

```
T=64 C=2560 | attn H=20 D=128 rope_heads=1 | cross H=20 D=128 | S=300 cond_dim=2560 | FF=10240
  attn_in      cos=1.000000000 rel_L2=7.446e-08
  attn_delta   cos=1.000000000 rel_L2=1.004e-07
  h1           cos=1.000000000 rel_L2=9.945e-08
  cross_delta  cos=1.000000000 rel_L2=2.025e-07
  h2           cos=1.000000000 rel_L2=1.937e-07
  mlp_input    cos=1.000000000 rel_L2=2.139e-07
  mlp_delta    cos=1.000000000 rel_L2=2.698e-07
  block_out    cos=1.000000000 rel_L2=2.836e-07   (10.1 s)
FULL BLOCK PARITY OK
```

**Blocks never receive the raw text embedding.** `kv_linear` is `Linear(d_model, 2*d_model)`, so the
model passes `y_embedder(y)` — shape `(1, 300, 2560)` — not the raw `(1, 300, 2304)` embedding. Passing
the raw one fails loudly (`mat1 and mat2 shapes cannot be multiplied (300x2304 and 2560x5120)`); assuming
`cond_dim == 2304` anywhere downstream would fail silently instead.

**Cross-attention is exercised with random `y`, not the canonical zeros.** The real forward feeds zero
text embeddings, which collapses `k` and `v` to their biases for all 300 tokens — a gate built on that
cannot fail. The capture uses seeded random `y` (`cross_delta` std 11.45, block out std 24.05) so the
softmax, the value path and the projection are all genuinely tested.

**Cross-attention detail** (`sana_blocks.py:48-113`): q/k RMSNorm over `C` with eps **1e-6** (attention's
own norms use 1e-5 — the two are not the same constant), `cross_norm: true` in the 5B config, 20 heads of
128, SDPA default scale `1/sqrt(head_dim)`, no mask.

**Staged replay is bit-exact**: recomputing the block sublayer-by-sublayer in PyTorch reproduces the real
`blk(...)` output at `max_abs 0.000e+00`. The capture refuses to write anything otherwise, so a stage gate
can never be comparing against a fiction.

### Module layout (one implementation per concept)

`src/sana/` — `nn_ops.h` (linear / LayerNorm / RMSNorm / SiLU), `gla.h` (GatedLinearAttention),
`cross.h` (MultiHeadCrossAttention), `swiglu.h` (feed-forward), `f32_io.h` (raw fp32/f64 I/O + gate
metrics). Gates: `block_full_parity.c` (whole block, 8 stages) and `block_attn_parity.c` (GLA alone,
12 stages, diagnostic). The attention gate was refactored onto `gla.h` and re-verified: every stage
reproduced the identical `rel_L2` to 4 significant figures, so the shared header is the same math.

`cross_heads` is the only quantity not recoverable from tensor sizes (q/kv/proj are all square in
`d_model`), so the gate reads it from `meta.json` rather than assuming it.

## Plan

1. **Reference first, per `reference-parity-doctrine`.** Run NVlabs/Sana in PyTorch on this machine
   to capture a reference latent/video for a fixed seed+prompt, so a C11 port has a 1:1 target
   rather than a vibe.
2. Diff the architecture against H3: it is linear attention (fixed state) vs H3's hybrid SSM+GQA+MoE,
   so the block module is **not** reusable as-is; only the surrounding plumbing (VAE, text encoder,
   schedulers, tokenisation) overlaps.
3. When 2.5 weights appear, swap the checkpoint; the audio stream is a **new** subsystem (cross-attn
   into every layer) and needs its own module.

## Softmax-attention layers (blocks 3,7,11,…,31) — VERIFIED (2026-12-01)

8 of the 32 layers are dense softmax attention, not GLA: `get_softmax_layer_indices(depth=32, ...)`
returns exactly `[3,7,11,15,19,23,27,31]`. They are a different unit, not a parameter variant of the
linear one.

```
T=64 C=2560 heads=10 dim=256 rope_pairs=128 rope_heads=1 scale=1/256
  q_normed 1.463e-07 | k_normed 1.189e-07 | v 1.650e-07 | q_rope 1.485e-07 | k_rope 1.209e-07
  scores   2.292e-07 | gate 6.074e-08                        (vs fp32 reference)
  probs 2.002e-07 | ctx 1.833e-07 | gated 2.085e-07 | out 2.065e-07   (vs float64 oracle)
SOFTMAX ATTN PARITY OK
```

Differences that matter numerically:
- **10 heads × 256**, not 20 × 128. `heads = dim // softmax_head_dim = 2560 // 256`.
- **Its own RoPE table** (`rope_softmax`, R = 128 pairs = 2× the linear table's 64). Captured shape is
  `(1,1,64,128)` complex128 and is broadcast across heads, same as the linear table.
- **RoPE is token-first**: `(B,T,H,D) -> transpose(1,2) -> view_as_complex(float64) -> * freqs -> back`.
  The pairing is still (d, d+1) inside each head, so the same rotation code applies to a `(T,C)` layout
  with `c = head*dim + d`.
- **Full softmax over all 64 tokens**, scale `1/sqrt(head_dim) = 1/16` — a far harder numeric target than
  GLA: the scores are sharply peaked (`probs.max 0.9974`) and span ~30 orders of magnitude.
- `RMSNorm` eps is **1e-5** here, against **1e-6** for cross-attention in the same model. Constants are
  not uniform.

## The fp32 reference is not an oracle (metric doctrine)

The first run of this gate **failed** at `rel_L2 1.098e-06` on probs while `cos = 1.000000000` throughout.
Adjudication in float64, straight from the exported fp32 weights:

```
                    vs float64 truth      vs fp32 reference
probs  reference    1.067e-06                —
       C11          2.002e-07               1.098e-06
out    reference    1.028e-06                —
       C11          2.065e-07               1.047e-06
```

The C11 port is **5.3× closer to truth than the reference is**. The 1e-6 line was below the reference's
own rounding error, so it was unpassable by construction — and loosening it would have concealed that
instead of proving anything. The fix is not a tolerance change: export the float64 oracle
(`probs_true.f64`, `ctx_true.f64`, `gated_true.f64`, `out_true.f64`) and gate those stages against it
(`f64_gate` in `f32_io.h`). Stages whose fp32 reference is already well-conditioned stay gated on the
fp32 capture.

The oracle can be produced after the fact by `tools/sana_audit_sm_attn.py --dump` from the exported fp32
weights — no re-capture, no model reload.

## Model-level dataflow: blocks are never called whole

`_forward_attn_res_inference` does not call `block(x, y, t, ...)`. It calls

```python
h_attn = self.blocks[i].forward_attn_sublayer(x_blockout_prenorm, y, t_block, ...)
x = self.attn_res.attend_buffer(x, x_blockout, h_attn)      # aggregator
... forward_mlp_sublayer ...
```

so the `hidden` a sublayer sees is produced by **BlockAttentionResidual.attend_buffer** over a buffer of
completed block outputs (`block_count = ceil(32/8) = 4`, keys via `key_norm`, plus the raw input and the
current partial). The full-block gate is therefore a correct *unit* gate, but model-level parity still
requires AttnRes: a plain residual chain would be the wrong dataflow, and its error would not show up in
any per-block gate.

Next units, in order: `BlockAttentionResidual.attend_buffer` → full 32-block stack → `final_layer` +
unpatchify → VAE decode + ImageNet denormalisation.

---

## BlockAttentionResidual (attend_buffer) — VERIFIED (2026-12-01)

The inference path never calls a whole block. `_forward_attn_res_inference` calls
`forward_attn_sublayer` / `forward_mlp_sublayer` and hands each one a `hidden` produced by this
aggregator, over a buffer of completed group outputs plus the group in progress:

```
values[0] = x, keys[0] = key_norm(x);  active = 1
for each group of 8 blocks:
    hidden = attend(attn_proj, values, keys, active, partial)   # partial is None only for the group's first block
    partial += block.forward_attn_sublayer(hidden, y, t0)       # returns attn_delta + cross_delta
    hidden = attend(mlp_proj, values, keys, active, partial)
    partial += block.forward_mlp_sublayer(hidden, t0)           # returns gate_mlp * mlp(...)
    values[active] = partial; keys[active] = key_norm(partial); active += 1
return attend(final_proj, values, keys, active, None)
```

`attend` is depth-wise attention **per token**: `logits[j] = <query, keys[j]>`, softmax over the source
axis `j` (not over tokens), then the same weights applied across channels. `query` is
`projection.weight.squeeze(0)`, shape `(C,)`.

`DepthRMSNorm` is parameter-free and normalises over the **hidden** dim with eps `1e-6`. That matters:
applying it to a single in-progress partial is well-defined, and the key does not collapse to a sign.
Had it normalised over the depth axis, the `n = 1` case would have been degenerate.

### Verified

Capture wrapped the bound method, so `values` / `keys` / `active_count` / `partial` are the exact tensors
the model used. Five call shapes occur at depth 32: `ceil(32/8) = 4` groups, so `active` reaches 5 and the
maximum source count is **5** (the buffer is sized `block_count + 2 = 6` but never needs the sixth slot —
`final_proj` is called with no partial).

| capture | sources | projection | partial | `rel_L2` vs reference |
| --- | --- | --- | --- | --- |
| `src2_attn_proj` | 2 | attn | yes | 1.150e-07 |
| `src2_mlp_proj` | 2 | mlp | yes | 4.146e-07 |
| `src5_attn_proj` | 5 | attn | yes | 2.433e-07 |
| `src5_mlp_proj` | 5 | mlp | yes | 4.663e-07 |
| `src5_final_proj` | 5 | final | no | 1.667e-07 |

All `cos = 1.000000000`; weights sum to 1 within `3.7e-08`; weight range per capture shows the softmax is
genuinely spread (`0.021 .. 0.747`), i.e. it is not silently collapsing onto one source.
Capture is self-verifying: the exported buffers recompute to the module's own output with
`max_abs 0.000e+00` for all five, so the artifacts are not a reconstruction.

Files: `src/sana/attn_res.h` (`ar_attend`), `src/sana/ar_parity.c`, `tools/sana_audit_attnres.py`,
captures under `ref_activations/attnres/`.

### Why the per-block gate did not cover this

`SanaVideo2Block.forward` computes the same deltas but applies them to a single residual stream. The
AttnRes path instead mixes *several* streams per token before each sublayer and adds the deltas into a
group-local accumulator. A block gate can be green with the aggregation wrong, and the model output would
still be wrong — which is exactly why this unit was gated separately.
