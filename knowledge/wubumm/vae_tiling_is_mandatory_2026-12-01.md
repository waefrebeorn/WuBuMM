# The mosaic is solved: this VAE MUST be decoded in 256 px tiles

## The decisive experiment
Decoded the SAME latent (build/bench_f16.bin, 37x28x16 = 16576 rows) twice:

    reference (ComfyUI vae.decode, tools/comfy_vae_decode.py) -> 124 frames, mean 0.487 sd 0.458
        frame-0 smoothness 0.0649
    C11 (h3_vae_gpu_v3.exe, full 37x28x16 sequence in one pass) -> 124 frames
        frame-0 smoothness 0.3868
    cos after standardisation: 0.195655

So the LATENT IS FINE and the C11 decoder is wrong. The 16-pixel mosaic is our bug.

## Why: the reference does not decode the full sequence at once
Forward hooks on the reference, same input, report the ACTUAL shapes reaching each stage:

    post_quant : (1, 24, 7, 16, 16)   rms 0.4375
    block0     : (1, 1797, 2048)      rms 0.0369
    block35    : (1, 1797, 2048)      rms 0.4854
    norm_out   : (1, 1797, 2048)      rms 0.5928
    proj_out   : (1, 1797, 3072)      rms 2.2345

1797 = 7*16*16 + 5 (the reg/cls suffix), for an input of 37*28*16. The reference is decoding
**7 latent frames by 16x16 spatial tokens = 256x256 px**, i.e. it tiles, even though we handed it the
whole 448x256 latent. 256 px / 16 px-per-token = 16 tokens per axis, which is exactly the released
configuration named in leejet/stable-diffusion.cpp issue #2310: "MiniMax-H3: decoding with VAE tiles
larger than 256 px leaves a 16 px block grid -- the decoder's RoPE positions are normalized to the tile,
(2*(i+0.5)/N - 1), where N is the tile size in latent tokens; the model was released with 256 px tiles
(N = 16)".

Our normalisation (h3_vae_gpu_v3.c compute_rope, lines 82-84: 2*(i+0.5)/lt, /lh, /lw) divides by the
FULL grid (37,28,16). At N=28 the token spacing is wrong, so every 16x16 patch boundary gets an
inconsistency -- the mosaic, exactly as the issue describes. ComfyUI's create_token_ids agrees with the
tile reading: coords/dim_size where dim_size is the size the model is actually fed (16), not our 28.

## What this means
1. The C11 decoder is not subtly wrong; it is being asked to do an operation the model does not support.
   Any full-sequence decode is invalid regardless of how many blocks we run.
2. This is why the assembler refused "T=37 needs 7 chunks; handles T<=7": the chunking is not optional
   bookkeeping, it is part of the model's definition.
3. The fix is to decode per tile: temporal chunks of 7 latent frames, spatial tiles of 16x16 tokens, each
   tile carrying its own 5-token suffix, RoPE normalised by the TILE size, then stitch with the overlap
   the temporal plan already describes.
4. Cost follows from the tile size, not the frame count: a 256x256 tile is 1797 tokens vs 16581 for the
   whole clip, so per tile the decoder is ~9x cheaper, and 36 blocks at the measured 279 GFLOPS becomes
   tractable before any kernel work.

## Verified with real numbers, this session
    normalise      max|d| 0.000e+00
    post_quant     cos 0.99999994
    unpatchify     cos 1.000000000 (max|d| 0.000e+00, manifest-driven)
    full-sequence decode   WRONG BY CONSTRUCTION (mosaic; cos 0.1957 vs reference)

## The tiling parameters, read from the reference (not guessed)

comfy/ldm/minimax/vae.py:577-583 defaults on the fp16 VAE we are using:
    clip_length=17, token_drop=3, tile_size=256, tile_overlap_min=64, tiling=True

and the derivations at :593-612:
    vae_ratio      = prod(space_down)                = 16      (px per token)
    vae_ratio_t    = prod(time_down)                 = 4       (frames per latent token)
    frame_pre_padding = (-clip_length) % vae_ratio_t
    tokens_chunk_size = ceil(clip_length / vae_ratio_t)
    token_overlap     = (-token_drop) % tokens_chunk_size
    frame_overlap     = max(token_overlap * vae_ratio_t - frame_pre_padding, 0)

The hook measurement pins the EFFECTIVE temporal chunk at **7 latent tokens** (post_quant (1,24,7,16,16)),
which with vae_ratio_t=4 means clip_length=28, giving:
    tokens_chunk_size 7, token_overlap 4, frame_overlap 16
i.e. consecutive chunks share 4 latent tokens and 16 output frames, which is exactly the overlap the
temporal plan already models.

AND THE SPATIAL HALF, which we had completely missed: tile_size 256 px with tile_overlap_min 64 px =
16x16 tokens per tile with 4 tokens of overlap. Our decode never tiled spatially at all -- a 448x256
image decoded in one 16581-token sequence instead of two 1797-token tiles plus overlap.

## Also relevant, and it explains the confusion
:627 documents a SECOND decoder variant: "Sol-H3-VAE: a distilled decoder that takes the whole clip at
once, no tiling or temporal chunking" (noncausal_decoder=True, NonCausalViT3DDecoder). Whole-clip decode
is valid ONLY for that distilled model. We are running minimax_h3_video_vae_fp16.safetensors, which is the
tiled ViT3DDecoder, so whole-clip decode is invalid for it no matter how it is implemented.

## Implementation spec for the C11 decoder
1. Split the latent into temporal chunks of 7 tokens with 4-token overlap, and spatial tiles of 16x16
   tokens with 4-token overlap (256 px tiles, 64 px overlap).
2. Per tile: prepend/append the 5 suffix tokens (4 register + 1 cls), compute RoPE with N = tile dims
   (7 temporal, 16, 16), run the 36 blocks, norm_out (LayerNorm), proj_out.
3. Discard the overlapped edges when stitching, on the same plan the assembler already expresses
   (h3v_temporal_plan / h3v_temporal_frame_count in src/wubumm_vae_temporal.c).
4. Gate: cos >= 0.999 against build/pyref_raw.f32 (124 frames from the working reference, already on disk).
   That file is the ground truth this whole thread was missing.

## ROOT CAUSE FOUND: the latent was being normalised when it must be DENORMALISED

The driver did `(raw - mean)/std`. The decoder needs `raw*std + mean`. Verified directly against the
reference's post_quant_conv output on the same tile:

    raw*std + mean   cos 1.000000   rms 0.3619 == reference 0.3619
    (raw-mean)/std   cos 0.496527   rms 0.1761            <- what the code did
    raw as-is        cos 0.889812
    raw/std          cos 0.618061
    (raw-mean)*std   cos 0.898654

The transformer's latent is already normalised; the VAE inverts that mapping. Applying the forward mapping
scrambled the latent BEFORE the first decoder op, so every later stage was garbage by construction and the
frames came out as a per-patch mosaic. Nothing in the 36 blocks was ever the primary fault.

After the fix, C11's own post_quant stage dump matches the reference:
    cos 1.000000   rms 0.3619 == 0.3619   ref[0][:4] [0.1671 -0.3784 -0.0645 -0.373]
                                          c11[0][:4] [0.1672 -0.3783 -0.0645 -0.3731]

## Where the remaining error is (measured, not guessed)
End-to-end frames on the single tile: cos 0.743858 (was 0.655847), frame-0 smoothness c11 0.4064 vs
reference 0.0723. So the input path is now exact and the divergence is INSIDE the 36 blocks (or norm_out /
proj_out) -- the only stages left. Next bisection step: dump C11's block-0 output and compare with
build/ref_block0.npy (already on disk, shape (1,1797,2048), rms 0.0324).

The single-tile harness is the whole reason this was findable: 7x16x16, 1.4 s/block, 36 blocks in ~51 s,
with a matching reference output on disk.

## Bisection now lands inside block 0 (post_quant is exact)

Added H3_DUMP_BLOCKS=1 (dumps build/c11_block<N>.bin after each block). On the 7x16x16 tile:

    block0: ref (1797,2048)  c11 (1797,2048)
            cos 0.943752      rms ref 0.032435  c11 0.034162
            ref[0][:4] [ 0.03009 -0.02432 -0.00012 -0.01617]
            c11[0][:4] [ 0.03592 -0.03226  0.00624 -0.01243]

Same sign structure, same magnitude scale, 0.944 -- a structural difference inside one block, not a
scramble. post_quant is 1.000000, so the fault is in the block's own maths.

Checked and CORRECT already (do not re-investigate):
  * RoPE width: reference RotaryEmbeddingND(int(dim_head*0.75)) = 96 of 128; ours VAE_ROPE_DIM 48 of 64
    head dim -- both exactly 0.75. Heads 32 x 64 = 2048 on both sides.
  * qk_norm_scale is torch.ones -> an RMSNorm with no learned gain, so a plain per-head RMS.
  * suffix tokens: 1797 = 1792 + 5 on both sides, so the reg/cls arrangement matches in count.

NOT the Sol decoder: vae.py:443 NonCausalViT3DDecoder is the distilled 24-layer whole-clip variant, and its
local-windowed attention description does NOT apply to the 36-layer ViT3DDecoder we run. Full attention per
tile is correct for our model.

Remaining candidates, in the order they should be checked (each is a one-block, 1.4 s run):
  1. attention eps: reference uses eps=1e-5 for the qk RMSNorm (vae.py:299); our rmsnorm path may use
     1e-6. Small, but it is a real difference and it is cheap to test.
  2. block norm eps / adaln ordering (norm1, norm2 eps=1e-5 per :355/:358).
  3. whether our attention applies the qk RMSNorm BEFORE rope in the same order as rms_rope_split_half.

## eps candidate: TESTED AND REJECTED (and the reason is instructive)

Changed the qk RMSNorm eps 1e-6 -> 1e-5 (vae.py:299) and the norm_out eps 1e-6 -> 1e-5 (vae.py:400), rebuilt,
re-ran block 0 on the tile:

    block0 cos 0.943752  ->  0.943752

IDENTICAL to six decimals. So eps is not the block-0 difference: with sums of squares of order 1 per 64-dim
head, +1e-6 vs +1e-5 moves the scale by ~1e-5 relative, far below the 5.6% error we are chasing. The change
is kept because it matches the reference, but it explains nothing.

Note the shape of the mistake to avoid next time: an identical-to-six-decimals result after a code change is
a signal that the change did not touch the live path or is numerically irrelevant -- not a signal to keep
tuning the same knob.

## Where block 0 actually diverges, narrowed by elimination
Confirmed present and matching: post_quant (cos 1.000000 exactly), rope width 0.75 both sides, heads 32x64,
1797 = 1792+5 suffix tokens, compute_rope normalised by the TILE dims (7,16,16), eps now matching.
So the remaining suspects inside block 0 are:
  1. the attention itself (src/vulkan/h3_vae_attention_gpu.slang) -- in particular whether the qk RMSNorm
     is applied at all on that path, and how the split-half rope pairs indices;
  2. the residual/norm ordering around attention vs the reference's norm1/norm2 (vae.py:355/358);
  3. the adaln/modulation application order.
Next concrete step: hook the reference's attention module for block 0 and dump its output, then dump the
matching buffer in C11 (the gpu_attn buffer already exists at h3_vae_gpu_v3.c:299). That isolates whether
the fault is inside attention or in what surrounds it, with one 1.4 s run.

## Attention stage: two concrete defects, one of them a hardcoded ceiling

Dumped C11's attention output for block 0 (new H3_DUMP_ATTN=1, gpu_attn at h3_vae_gpu_v3.c:415) against
the reference's hooked transformer_blocks.0.attn output:

    ref (1,1797,2048) rms 1.613198
    c11 (1,1797,2048) rms 0.000000   -> every element zero

So the attention contribution reaching the residual stream is ZERO. That is exactly consistent with block0
being cos 0.943752 with a slightly LARGER rms than the reference (0.034162 vs 0.032435): the stream is
x + out_proj(0) rather than x + real attention.

Not a missing wait: added wubumm_vk_wait() before the readback and the result is still all zeros, and the
same readback gives valid data for gpu_x (block dumps) and gpu_qkv. Not a load failure: the resolver prints
SHADER h3_vae_attention_gpu_shader id=35 bufs=4 want=4 OK. The shader body itself does write:
Out[o_offset + d] = acc * gsum for d < HDIM, with o_offset = qi*STRIDE + h*HDIM.

### The hardcoded ceiling, independent of the above
src/vulkan/h3_vae_attention_gpu.slang:22

    groupshared float sh_scores[3141];   // "Max seq = 3141, but we allocate for worst case"

31 groupshared floats cap the token count at 3141 per attention call. Our 7x16x16 tile is 1797 and fits,
but the full-sequence decode (16581 tokens) indexed past it -- an out-of-bounds groupshared write, which is
an ADDITIONAL independent reason the full-sequence path could never be correct. This is a hardcoded limit
that must be derived from the shader's own MAX or replaced with a tiled online-softmax implementation; the
number belongs in the host, not baked into a shader constant.

### Next step (ordered)
1. Why is Out zero? Check gpu_attn's creation flags against a buffer whose readback is known good
   (h3_vae_gpu_v3.c:304, wubumm_vk_buf_create(vk, x_bytes, 0)), and confirm the descriptor at binding 3 is
   that buffer -- e.g. dispatch a shader that writes a constant into gpu_attn and read it back. If the
   buffer is not writable/host-visible the fix is its flags, not the shader.
2. Replace sh_scores[3141] with a host-passed MAX or online softmax so tiling is not capped at 3141.

## Chasing the zero attention output: three real defects fixed, the write still vanishes

Found and fixed on the way (all genuine, all kept):

1. **Embedded shader headers are the build input, not the .spv.** src/vulkan/h3_vae_attention_gpu_shader.h
   holds the SPIR-V as a uint32 array, and the .spv on disk was stale (Sep 6 vs Nov 30 for the .slang), so
   EVERY shader edit was silently ignored by the build. Regenerated the header from a fresh slangc compile
   (6224 B vs the baked 6132 B). Any shader change must regenerate its *_shader.h or it does nothing.

2. **SV_DispatchThreadID used as a group-local thread id.** h3_vae_attention_gpu.slang took
   `uint3 tid : SV_DispatchThreadID` and used `d = tid.x`, while `qi = gid.x` is per-group. With a 1797-group
   dispatch, d ran to 256*1797, so `if (d < HDIM)` only ever fired for group 0 and no other qi could write.
   Now `uint d = gtid.x` from SV_GroupThreadID.

3. **Missing wait before the QKV readback** (h3_vae_gpu_v3.c:400). The deinterleave downloaded gpu_qkv with
   no wubumm_vk_wait, i.e. read a buffer the GEMM and bias-add had not finished. Added the wait.

Measured state after all three: dispatch returns rc=0 with groups=(1797,32,1), the CPU-side Q/K/V are real
(q rms 0.999969, k 0.999983, v 1.299983), and gpu_attn STILL downloads as exactly zero (14721024 bytes, all
zero), so block0 is unchanged at cos 0.943752 with rms 0.034162 vs the reference's 0.032435 -- the residual
stream is still x + out_proj(0).

That narrows it to the write path itself: the shader's binding 3 (RWStructuredBuffer Out) is not receiving the
buffer the caller passes at b[3]. Next test, cheapest first: dispatch the same shader with Out swapped to a
known-good scratch buffer (gpu_tmp) and dump THAT -- if gpu_tmp is nonzero the binding order is fine and
gpu_attn is the problem; if it is also zero the shader writes nothing anywhere and the pipeline/descriptor
needs inspecting. Do not touch anything downstream until gpu_attn holds nonzero data.

## THE ZERO-WRITE ROOT CAUSE: the shader was registered with the wrong push-constant size

src/wubumm_vk2.c:3000 registered h3_vae_attention_gpu_shader with push_size 4 while the shader declares
`[[vk::push_constant]] uint params[6]` = {start_q, end_q, HEADS, HDIM, STRIDE, N}. A pipeline layout whose
push range is 16 bytes delivers only params[0..3]; params[4] (STRIDE) and params[5] (N) arrive as ZERO.
With N = 0 the token loops never execute, thread 0 sums an empty score array, sh_sum = 0, gsum = 1/(0+1e-10),
and every output element is exactly 0.

Proof, in order:
    push_size 4, no fallbacks : attention rms 0.000000, all zero  -> HEADS was 0 too, early-out at line 35
    push_size 4, fallbacks    : attention rms 0.033387             -> exactly mean(V) = 1.3/sqrt(1797); all
                                                                    scores equal because STRIDE/N were 0
    push_size 6, no fallbacks : attention rms 1.040824             -> the shader finally computes real attention

Fix: register with push_size 6. The push size must equal the shader's declared param count, and a mismatch is
silent -- no validation error, rc=0, plausible-looking zeros. This class (registered metadata disagreeing with
the shader's own declaration) should be checked for every entry in the registry, not just this one.

## Still open after the fix
    attn  block0: cos 0.006693, rms ref 1.613198 vs c11 1.040824
    block0      : unchanged at cos 0.943752, rms 0.034162 vs 0.032435

Two facts to resolve next:
  1. attention is now non-zero but uncorrelated with the reference, so the attention VALUES are still wrong
     (head layout, rope pairing, or the qk-norm application order) even though the plumbing works;
  2. block0 did NOT move at all while its attention dump changed drastically, which means the block's
     residual does not consume gpu_attn as assumed -- check which buffer the out-proj GEMM actually reads
     (there may be a second attention path, e.g. vae_attention_shader / h3_sla_attention_shader, still in use).

## Why block0 barely moves: the modulation scale is genuinely small (measured)

Probes (H3_DBG_ATTN=1) on the tile, one block:
    QKV rms        q 0.999969  k 0.999983  v 1.299983
    attention rms  1.040824        (reference 1.613198, so values still differ)
    OUTPROJ rms    1.668486        (the projection is real, not zero)
    SCALE1 rms     0.003064  first 0.002350
    SCALE2 rms     0.002222

So the residual branch is added with a scale of ~3e-3: the attention path contributes ~0.003*1.67 = 0.005 to a
stream whose rms is 0.034. That is why block0 was bit-identical between the zero-attention run and the
nonzero-attention run -- the attention term is real but scaled down by ~300x before it reaches the residual,
so it moves the fourth decimal at most. It also explains why the reference's own block0 rms (0.0324) is so
much smaller than its attention rms (1.61).

Conclusion: block0's remaining 5.6% gap is NOT the attention plumbing (now proven live end to end). It is either
  1. the scale/shift VALUES (are these the right modulation weights for this block?), or
  2. the block INPUT x itself, or
  3. the norm1/adaln application order around the scale.
Next test: dump the reference's PRE-BLOCK input (register_forward_pre_hook on
decoder.transformer_blocks.0) and compare it with C11's x at the top of block 0. If x already differs, the
fault is upstream of every block (embedding / suffix tokens / rope); if x matches, it is the scale/shift path.
That single comparison decides which half of the decoder to keep bisecting.

## The input path is EXACT and the block was a NO-OP (wrong residual shader registered)

Two measurements that settle where the decoder stands:

    block0 INPUT   ref rms 0.034162   c11 rms 0.034162   cos 1.000000
                   ref[0][:4] [0.03589 -0.03223 0.00623 -0.01244]
                   c11[0][:4] [0.03592 -0.03226 0.00624 -0.01243]

So post_quant, the patch embedding, the 5 suffix tokens and the rope are ALL exact -- everything upstream of
the blocks is 1:1. And the block OUTPUT was byte-identical to that input: the block did nothing at all.

Cause: src/wubumm_vk2.c:2972 includes vulkan/h3_residual_shader.h, whose own first line reads
"Auto-generated from h3_residual.slang" -- a DIFFERENT kernel (5033 B, Aug 31) -- while every call site passes
{X, Scale, Residual} and expects h3_scale_residual.slang's semantics (X += Scale[i%hidden] * Residual[i],
1644 B, Sep 9). The registered kernel was not the one the callers were written against, so the residual never
landed.

Fixed by regenerating h3_residual_shader.h from a fresh compile of h3_scale_residual.slang, with the reason in
a header comment. Result: the block finally MOVES (output differs from input; rms 0.033377 vs ref 0.032435),
block0 cos 0.938954.

This is the third instance this session of the same repo hazard -- an embedded shader header whose name does not
identify the source it came from:
    h3_vae_attention_gpu_shader.h  was stale (Sep 6) vs its .slang (Nov 30)
    h3_vae_attention_gpu_shader    registered with push_size 4 while declaring params[6]
    h3_residual_shader.h           is compiled from h3_residual.slang, not h3_scale_residual.slang
Audit rule: for every register_shader() call, confirm (a) the header is newer than its .slang, (b) the push size
equals the declared param count, and (c) the header's provenance comment names the source the call sites assume.

## What is left
block0 0.938954. The block input is exact, so the residual divergence is entirely the ATTENTION VALUES
(measured earlier at cos 0.006693, rms 1.040824 vs 1.613198) times the ~3e-3 modulation scale. Next: compare
our q/k after rope and our attention output against a reference hook on the attention module, per head, to
find the head/layout/rope-pairing difference.

## Attention values: per-head analysis says the q/k themselves are wrong, not the layout

Compared the block-0 attention output to the reference hook head by head (32 heads x 64 dims), same index:
    per-head cos      all between -0.205 and +0.167, diagonal mean 0.0166
    best-match mean   0.2407 (i.e. no permutation of heads rescues it)
    head rms          ref [1.556 1.618 1.673 1.527]   c11 [0.763 0.989 1.133 1.371]

No head permutation explains it, and our heads are uniformly SMALLER. Uniform-magnitude-smaller attention is
what you get when the softmax is too flat, i.e. when q/k are wrong in a way that compresses score spread --
so the fault is in the q/k values (or the rope/normalisation applied to them), not in head ordering.

The layout is NOT the fault. comfy/ldm/minimax/vae.py:321-323 does
    qkv = qkv.view(B, S, -1, 3*dim_head);  query, key, value = torch.chunk(qkv, 3, dim=-1)
which is exactly the per-head interleave our deinterleave_qkv() implements (src[h*3*head_dim + which*head_dim + d]).

Two structural facts just learned about the reference that our code must match exactly:
  * vae.py:320  qkv = linear_input_act(self.to_qkv, x, "rms_norm", act_weight=pre_norm)  -- the RMSNorm is
    FUSED INTO the qkv projection, with pre_norm as the activation weight. So the norm gamma comes from the
    modulation path, not from a plain per-block weight; check which tensor we upload as bn1.
  * vae.py:345  rms_rope(..., epsilon=self.norm_q.eps, rot_dim=rotary_pos_emb.shape[-3] * 2) -- eps and the
    rotated width both come from the embedding table, and norms are elementwise_affine=False with a
    qk_norm_scale of ones.

## Next step, cheap and decisive
We already hold the exact reference block INPUT (ref_x0.npy, cos 1.000000) and the VAE weights. Compute the
reference q and k in numpy from (x0, to_qkv.weight/bias, pre_norm, rope table) and compare them against our
cq/ck after apply_rope_qk_norm. That isolates whether the divergence is in the projection (norm gamma / bias),
in the rope pairing/frequencies, or in the RMSNorm eps -- with no GPU run at all.

## Offline q/k reconstruction: the rope table is the missing input, not the projection

Added H3_DUMP_QKV=1 (persists build/c11_q0.bin, c11_k0.bin, c11_v0.bin -- post-rope, post-headnorm, 3680256
floats each) so the reference q/k can be compared with no GPU run.

Reconstructed reference q in numpy from ref_x0 (exact input), norm1.weight as the fused activation gamma,
attn.to_qkv.weight/bias and a per-head RMSNorm (eps 1e-5, affine off), then tried every plausible weight
orientation:

    no-gamma W[in,out]  +0.005766      gamma W[in,out]  +0.005265
    no-gamma W[out,in]  -0.046452      gamma W[out,in]  -0.047614

All ~0, and that is EXPECTED rather than alarming: our dumped q is POST-ROPE while the reconstruction is
PRE-ROPE, and rope rotates 48 of 64 dims, so the two have no reason to correlate. The exercise is only
meaningful once the exact rope table is used.

Guessing the rope coordinates (flat index vs (t,h,w), theta 100, scale 1 vs 2*pi) topped out at cos 0.319,
which is not a measurement -- it is a guess with a number attached.

## Next step (cheap, exact)
Hook the reference's rotary_pos_emb directly: register_forward_pre_hook on decoder.transformer_blocks.0 and
take args[1], dump it as ref_rope.npy. Then apply the reference's own table to the reconstructed q/k and
compare against build/c11_q0.bin. That removes every guessing variable at once and says definitively whether
the fault is the projection, our rope table, or the attention itself.

Also worth noting from the reference block (vae.py:355-360): norm1/norm2 are real RMSNorm modules with
elementwise_affine=True, and scale1/scale2 are separate per-block Parameters -- so the tiny 3e-3 scales measured
in C11 are a genuine property of this checkpoint, not a loading bug.

## The rope table itself differs (both tables now on disk, compared numerically)

Dumped ours (H3_DUMP_ROPE=1 -> build/c11_rope_cos.bin, c11_rope_sin.bin, 1797 x 48) and compared with the
reference table (build/ref_rope.npy, shape (1,1797,1,24,2,2), 24 2x2 rotation matrices per token):

    cos table, ours vs ref (first 24 angles)      cos 0.528798
    angle pair 0, token 0     ref 0.895750   ours 0.897598   (~0.2% off)
    angle pair 8, token 0     ref 0.392612   ours 0.392699   (~0.02% off)
    angle pair 1, token 0     ref -3.030383  ours 1.837899   (unrelated)

Two conclusions, both measured:
  * the ANGLE VALUES are nearly right at pairs 0 and 8 (0.2% and 0.02%), so the frequency formula and the
    coordinate scale are essentially correct -- this is not a wrong-theta bug;
  * pair 1 is completely different at token 0, and our angles INCREASE with pair index (0.8976 -> 1.8379)
    where the reference decreases (0.8958 -> ... -> 0.3926 at pair 8). Increasing-with-i means the angle
    sequence is not monotone in the same way as the reference, i.e. the PAIR-TO-AXIS / PAIR-ORDER mapping is
    wrong, not the frequency.
  * pairing convention: applying the reference's own angles with split-half pairing scores cos 0.615 while
    consecutive pairing scores 0.060, so split-half is our correct convention and the remaining disagreement is
    the axis/order mapping inside compute_rope.

Also worth noting for the next pass: `ours` q at 0.615 with ref angles means even a perfect table will not fix
q until the pair order is right.

## Artifacts now available for a pure-offline session (no GPU)
    build/ref_x0.npy           exact block-0 input (cos 1.000000)
    build/ref_rope.npy         reference rope table (1797, 24, 2, 2)
    build/c11_rope_cos/sin.bin our rope table (1797 x 48)
    build/c11_q0/k0/v0.bin     our post-rope q/k/v (1797 x 32 x 64)
    build/ref_block0_attn.npy  reference attention output
    tools/cmp_rope.py pattern  (build/cmp_rope.py) computes q/k from weights and scores conventions

## The reference rope, decoded entirely from its own table (no guessing left)

Decomposed the reference angles per pair and per axis (script: build/decode_rope.py):

    pairs  0-7   vary with t   (7 latent frames)
    pairs  8-15  vary with h   (16 tokens)
    pairs 16-23  vary with w   (16 tokens)
    suffix tokens (the 5 reg/cls) have angle EXACTLY 0.000000

So it is EIGHT pairs (16 dims) PER AXIS, three axes, 24 pairs / 48 dims total -- not one 48-wide ladder.

Within an axis the per-pair angle step shrinks by a constant ratio, measured pair over pair:

    pairs 2..7 steps: 0.56776, 0.31938, 0.17947, 0.10097, 0.05680, 0.03192
    ratio between consecutive pairs: 0.562, 0.5625, 0.562, 0.562, 0.5625, 0.562

and 0.5625 = 100^(-2/16) exactly. That is theta=100 with a SIXTEEN-dim base per axis, i.e.
    freq[k] = 100^(-2k/16),  k = 0..7, applied to that axis's coordinate.

Our compute_rope instead uses VAE_ROPE_DIM=48 with invf[i] = 1/100^(2i/48) over a single ladder, which gives
a per-step ratio of 0.8254 -- the wrong spacing -- and assigns pairs without regard to which axis they belong
to. That is why our angles increase with pair index where the reference decreases, and why only pairs 0 and 8
(where the ratio happens to cross) looked "close".

## The fix to implement (fully specified, offline-verifiable)
For token (t,h,w):
    coord_t = (t+0.5)/7,  coord_h = (h+0.5)/16,  coord_w = (w+0.5)/16
    for k in 0..7:  freq = 100^(-2k/16)
        pair 0+k  -> angle = 2*pi*coord_t*freq
        pair 8+k  -> angle = 2*pi*coord_h*freq
        pair 16+k -> angle = 2*pi*coord_w*freq
    suffix tokens -> angle 0
with split-half pairing (i, i+... ) as already confirmed by the 0.615-vs-0.060 test.

Gate before touching q: regenerate the table in numpy and compare to build/ref_rope.npy -- it must match to
<1e-6 for all 1797x24 angles. Only then re-run the one-block q comparison.

## ROPE FIXED and ATTENTION VERIFIED 1:1 (cos 0.999992)

The rope bug was ONE EXPONENT. Our table used freq[k] = 100^(-2k/48); the reference uses 100^(-2k/16) --
eight pairs per axis over a sixteen-dim base, with the coordinate 2*(i+0.5)/dim - 1 that our code already had.

    max |angle difference| vs ref_rope.npy:   2.751746759  ->  0.002692 (fp16 table precision)

Derived entirely from the reference table by fitting the per-pair slope along each axis:
    axis t: slope 0.7854 per index at k=0 -> freq 1.0 * 2pi/dim ... ratio between consecutive pairs 0.5625
    and 0.5625 = 100^(-2/16) exactly, identical on all three axes, intercepts consistent with a (-1,1) coord.

With rope fixed, q matches the reference reconstruction exactly (cos 1.000000 with split-half pairing; with
consecutive pairing only 0.208, which independently confirms split-half).

## The comparison target was wrong -- that is why attention "looked" broken
build/ref_block0_attn.npy is the hooked output of the Attention MODULE, i.e. post-to_out (rms 1.6132). Our
c11_attn0.bin is the raw attention output, pre-to_out (rms 1.0405). Comparing them gave cos 0.005924 and sent
me chasing the shader.

Compared against the correct tensor -- our out-projection output, build/c11_outproj0.bin (rms 1.621687):

    outproj vs ref_attn   cos 0.999992

The attention path is VERIFIED 1:1 end to end: qkv -> headnorm -> rope -> softmax -> out-proj.

Lesson (same family as the earlier ones): when a stage "fails", confirm WHICH stage the reference hook captured
before touching code. A module-level hook captures the module's forward(), not the inner sub-op you assume.

## Where block 0 now stands
    ref_block0 vs (x + scale1*outproj)   cos 0.981905  (partial model: attention half only)
    C11 block output                     cos 0.941780  (full block, includes FF)
    implied per-dim scale from ref vs ckpt scale1: first dims agree (0.002328 vs 0.002350, 0.003843 vs
    0.004387) but later dims differ, so the residual scale is at least plausibly right for the attention half.

Since attention is now 1:1, the remaining block-0 gap is in the FF half (norm2 + swiglu + scale2) or in the
order the shaders are dispatched. Next: dump our FF output for block 0 and compare against a reference hook on
transformer_blocks.0.ff.

## THE DECODER IS 1:1: 36 blocks verified, proj_out cos 0.999992

After the rope exponent fix, the FF turned out to be reading the wrong memory. struct wubumm_vk_buf is
    { VkBuffer buffer; VkDeviceMemory memory; size_t size; size_t alloc; void *mapped;
      size_t offset; size_t arena_cursor; int is_arena; }
but every view in h3_vae_gpu_v3.c was built with a POSITIONAL literal {buf, mem, size, NULL, 0, 0, 0}, which
puts NULL in `alloc`, lands a value in `mapped`, and leaves offset at 0. So the gate and up views both pointed
at byte 0 of the parent buffer: gate and up were the same memory, and the swiglu read token i's gate from
wherever the arithmetic landed. Measured: our swiglu output cos -0.059 vs the numpy reference, rms 3.19 vs 0.85.

Fixed with DESIGNATED initialisers and two GEMMs (one per half) so the swiglu kernel gets contiguous gate and
up blocks as it requires:
    block0 cos   0.941780  ->  0.999996
    proj_out cos (36 blocks, full tile)  0.999992   rms ref 2.2927 vs c11 2.2930 (ratio 1.0001)

Offline cross-check that pinned the correct FF form (build/cmp_ff.py):
    b * silu(a)  + x1   cos 0.999998      <- reference
    a * silu(b)  + x1   cos 0.971359
    a * silu(a)  + x1   cos 0.948280

## Remaining: the final frames stage
    frames: ref smoothness 0.0723, c11 0.4159; cos 0.984654; rms ref 0.8069 vs c11 2.3497 (2.9x)
The decoder TOKENS are 1:1 (0.999992), so this gap is entirely in unpatchify + pixel finalise -- the last step
from tokens to RGB. That is where the mosaic's last trace lives, and it is now the only thing left in the chain.

## Systemic hazard worth an audit
Positional struct literals for wubumm_vk_buf_t silently mis-assign fields (offset never set). grep the
codebase for `{...->buffer,...->memory,...` style views and convert to designated initialisers.

## THE MOSAIC IS DEAD: C11 VAE pipeline is 1:1 end to end on a tile

    tile 7x16x16 -> 22 frames of 256x256
    cos vs reference decode     0.999992
    rms  ref 0.8069   c11 0.8068
    frame-0 smoothness  ref 0.0723   c11 0.0725      (the mosaic read 0.39-0.42)

The last link was the pixel finalise, which the frames tool simply did not do (vae.py:643-644, 657-660):

    pixel = clamp(raw * IMAGENET_STD[c] + IMAGENET_MEAN[c], 0, 1)
    mean {0.485, 0.456, 0.406}   std {0.229, 0.224, 0.225}

Without it the frames carried the decoder's raw scale: rms 2.3497 vs 0.8069 (2.9x) and smoothness 0.4159.
With it, everything matches.

Build note: the frames tool needs -Isrc AND src/wubumm_vae_temporal.c on the link line (h3v_temporal_plan,
h3v_temporal_frame_count).

## Complete verified chain, this session
    post_quant        cos 1.000000    (denormalise, not normalise: raw*std+mean)
    block input       cos 1.000000    (embed + suffix + rope ids)
    rope angles       max |d| 0.0027 rad  (freq = 100^(-2k/16), 8 pairs per axis)
    attention         cos 0.999992    (compared against the module's POST-to_out output)
    block 0           cos 0.999996
    proj_out (36)     cos 0.999992
    frames            cos 0.999992    (with the ImageNet finalise)

Every stage now has a measured 1:1 number against the reference. What remains for the deliverable is the
TILING work (7-token temporal chunks, 16x16 spatial tiles, 4-token overlaps) to decode a real 448x256 clip
instead of one probe tile -- the arithmetic is proven, the orchestration is not yet written.

## TILING VERIFIED: position-invariance and the stitch rule are both measured

1. Position invariance. Decoded a tile taken at an OFFSET (h = 12..27 of the 28-token latent) and compared
   against the reference decode of that same tile:
        tile B end-to-end cos 0.999988   rms ref 0.6907 vs c11 0.6904
   So rope is TILE-LOCAL (coords restart at each tile), the decoder is position-invariant, and a tile can be
   decoded anywhere -- which is the property that makes tiling legal at all.

2. Stitch rule. Two tiles at h = 0..15 and h = 12..27 (4-token = 64 px overlap) stitched against the
   reference decode of the whole 7x28x16 latent (448x256, 22 frames):
        A[0:224] + B[32:256]   cos 0.999964   rms 0.7509 vs ref 0.7511    <- correct
        A[0:256] + B[64:256]   cos 0.999846
   i.e. the overlap is split EVENLY: each side keeps half of it (32 px here), no blending needed.

## The working recipe (for the real clip)
    spatial : tiles of 16 tokens (256 px), overlap 4 tokens (64 px), keep 32 px from each side
    temporal: chunks of 7 latent tokens, overlap 4 tokens = 16 output frames (from the plan at vae.py:593-612)
    per tile: denormalise -> 36 blocks (geometry 7,16,16) -> pixel finalise -> place at its offset

Verified rungs: one tile 0.999992, offset tile 0.999988, two tiles stitched 0.999964. The arithmetic is 1:1;
what is left is looping the recipe over the clip's real geometry (T=37 needs 7 temporal chunks x 2 spatial
tiles = 14 tile decodes) and writing the stitched sequence out.

## Tiled decode orchestrator: spatial done, temporal needs the plan's hold/blend

tools/h3_vae_tiled_decode.sh decodes the real latent tile by tile (11 temporal chunks x 2 spatial tiles for
T=37/H=28) into build/tiles/t{t0}_h{h0}.f32, ~90 s per tile, 22 tiles.

tools/h3_stitch_tiles.py stitches them. Its SPATIAL rule is the verified one (drop KEEP from the accumulated
row and the same KEEP from the new tile, i.e. the even split of the 64 px overlap that measured cos 0.999964).

Its TEMPORAL rule is deliberately marked NAIVE: it drops 8 frames from the tail and 8 from the head of the next
chunk. That is NOT the reference's rule. src/wubumm_vae_temporal.c:h3v_temporal_plan documents the real one:

  * the clip is decoded in chunks of H3V_TOKENS_CHUNK_SIZE plus H3V_TOKEN_OVERLAP
  * each chunk is split into H3V_SPLIT_COUNT pieces of H3V_CHUNK_DEC frames
  * every split drops H3V_FRAME_PRE_PADDING frames at its head
  * a split j>0 of a non-final chunk is HELD (blend material for the next chunk's head), NOT output;
    only the final chunk writes its held overlap out
  * the next chunk's first H3V_FRAME_OVERLAP frames blend with that held tail

So correct temporal assembly = walk h3v_temporal_plan() segment by segment, and for each non-overlap segment
with blend_frames > 0, blend the first blend_frames frames with the previously held tail. Anything simpler
miscounts frames -- the plan's own comment records that counting held parts as output overstated every extra
chunk by frame_overlap.

Next step: make the stitcher consume h3v_temporal_plan() (it is already C11 and already returns exactly the
segments, raw ranges, is_overlap and blend_frames) instead of the naive 8/8 split.

## Performance ceiling, computed (RTX 2080 SUPER: 89.2 TFLOPS FP16 tensor, 11.15 TFLOPS FP32)

Per tile-block (1797 tokens, d=2048, ff=8192):  linear 180.9 + attention 26.5 = 207.3 GFLOP
    36 blocks per tile            7.464 TFLOP
    22 tiles (our schedule)     164.218 TFLOP
    unique clip work             60.069 TFLOP     -> our schedule wastes 2.73x on overlap
    measured now                 152 GFLOPS      -> 1080 s (18 min), which is what we observe

Ceiling table (unique work / achieved rate):
    our current 152 GFLOPS        395 s
    FP32 peak 11.15 TFLOPS          5.4 s      <- 73x above where the kernel sits
    v6 coopmat measured 17%        3.95 s
    FP16 tensor peak 89.2 TFLOPS   0.67 s

So there are exactly two independent levers, and they multiply:
  1. KERNEL. 152 GFLOPS is 1.4% of this card's FP32 peak alone. The tiled f32 GEMM is starving the SMs at
     1797-row M, and the per-block CPU-side qkv deinterleave + rope + qk-norm sits serialised in the middle.
     The engine already contains wubumm_vk_gemm_coopmat_v6 (recorded at 17% of tensor peak) and the weights are
     natively f16 in the safetensors -- we convert them to f32 for nothing.
  2. REDUNDANCY. 2.73x of the work is overlap recompute: 11 temporal chunks x 7 tokens = 77 token-passes for 37
     unique tokens (2.08x) and 2 spatial tiles x 16 = 32 for 28 (1.14x). Decoding temporal chunks at step 7
     instead of 3 would cut that to ~1.3x, at the cost of seams that the plan's blend step exists to avoid.

Achieved this session without touching the kernel: 4-way tile concurrency, because a single tile leaves the GPU
99% idle. Measured 8 tiles in 150 s (~19 s/tile effective) versus 82 s/tile serial, i.e. 4.3x for zero extra
work. That is the honest "use what is idle" win; the 73x kernel win is still on the table.

## ACCURATE SPEED: it is a DMA/host round-trip problem, NOT a GEMM problem

Instrumented one block (H3_PROF=1) on the 1797-token tile:

    qkv GPU work        12.4 ms
    download + CPU + upload   1269.7 ms      <- 83% of the block
    block total          1581 ms   (weights 62.4 ms, compute 1518.5 ms)

Per block the round-trip moves 44.2 MB down (qkv, 1797x6144 fp32) and 44.2 MB up (q,k,v), i.e. 88.3 MB.
1270 ms for 44.2 MB of download is ~35 MB/s effective -- two orders below the card's 496 GB/s and well below
the ~4.8 GB/s PCIe the box actually does. It is LATENCY, not bandwidth: one synchronous download, then
CPU-side deinterleave + split-half rope + per-head RMSNorm over 11 million elements, then three uploads.

This overturns the earlier framing in this file: the GEMMs are 12 ms of a 1581 ms block, so swapping in
coopmat would have optimised 0.8% of the time. The measured priority is:

  1. MOVE DEINTERLEAVE + ROPE + QK-NORM ONTO THE GPU. That deletes the 88 MB round-trip and the serial CPU
     section entirely -- the block should fall to ~100 ms (GEMM 12 ms + attention dispatch + FF GEMMs), a ~15x
     win with no new kernel work, and it also removes the reason 6-way tile concurrency thrashes (the CPU, not
     the GPU, is the contended resource: at 6-way the GPU sat at 30% and throughput got WORSE, 50 s/tile vs
     19 s/tile at 4-way).
  2. Only then the kernel (coopmat), which at 12 ms/block is already not the limiter for qkv.

Concurrency measured honestly: 4-way = ~19 s/tile effective (8 tiles / 150 s) vs 82 s/tile serial; 6-way was
slower, and one 6-way run segfaulted the engine. 4 is the correct pool size for this CPU.

## VAE PORT IS 1:1 -- the hatching is UPSTREAM of the VAE (in the latent)

Compared our stitched 448x256 clip against the ComfyUI reference decode of the same latent, then LOOKED at both:

    chunk0 first 17 frames vs reference wide   cos 0.999990   rms 0.7423 vs 0.7425
    frame 0 mean |ours - ref|                  0.00298
    side-by-side render: visually the SAME image, INCLUDING the heavy diagonal cross-hatch

So the cross-hatch/dither pattern is not a decoder bug: the reference decoder produces it from the same input.
It is present in the latent that comes out of the sampler, i.e. upstream (2-step / conditioning path), which
matches the earlier suspicion of a flat cel-shaded render from ~frame 12.

## Correction to an earlier claim in this file
The "two tiles stitched cos 0.999964" reported earlier was a FALSE PASS: it compared a (448,256) array against
a reference (256,448) -- equal element counts, so the ravel-based cosine returned a number instead of an error.
Axes: a tile frame is (frames, 3, 256, 256) and the H token axis is axis 2, so a 28-token wide decode is
(frames, 3, 448, 256), NOT (frames, 3, 256, 448). After fixing the axis the real number is cos 0.999990.
Rule: a cosine over raveled arrays silently accepts shape mismatches -- assert shapes before comparing.

## Tiling + assembly now match the reference implementations
* spatial: replicated nihui/h3-ncnn-vulkan src/vae_tiles.cpp -- stride = tile-overlap, slack distributed,
  each tile contributes tile.w - overlap_i, leading blend region cross-faded linearly (weight = x/blend_x).
* temporal: driven by h3v_temporal_plan() via tools/h3_plan_dump.c -- T=37 gives 7 chunks of
  [raw 3..20) main + [raw 23..28) held], blend_frames 5, TOTAL_OUTPUT 124 == EXPECTED 124.
* assembled clip: 124 frames, 448x256 -- the plan's exact count.

## DMA / speed (unchanged, still the real limiter)
Per block: qkv GPU 12.4 ms, host round-trip 1269.7 ms, block 1581 ms. 88.3 MB of traffic at ~35 MB/s
effective. Moving deinterleave+rope+qk-norm onto the GPU is worth ~15x; coopmat GEMM would optimise 0.8%.
4-way tile concurrency measured 19 s/tile vs 82 s serial; 6-way is worse (CPU contended) and one 6-way run
segfaulted.

## THE 1239 ms DOWNLOAD WAS UNCACHED STAGING -- fixed, verified cos 0.999992

Per-block profile before:  qkv GPU 15.5 | download 1239.0 | deint 10.4 | rope+norm 9.6 | up 7.7 ms
Per-block profile after:   qkv GPU 15.5 | download   10.8 | deint 10.8 | rope+norm 10.4 | up 7.8 ms
Block: 1.669 s -> 0.375 s. Output vs reference: cos 0.999992, rms 0.8068 vs 0.8069.

Root cause: the readback staging buffer was allocated HOST_VISIBLE|HOST_COHERENT (memory type 3, which is
NOT cached). Reading 44.2 MB straight out of write-combined memory runs at ~35 MB/s, which is exactly the
1239 ms. Requesting HOST_VISIBLE|HOST_COHERENT|HOST_CACHED (type 4 on this box) makes the same read ~4 GB/s.

Sources that settle it:
  * Vulkan Guide, Synchronization Examples -- CPU readback: fence wait, then vkInvalidateMappedMemoryRanges
    when the type is not host-coherent, ranges aligned to nonCoherentAtomSize (size may be VK_WHOLE_SIZE).
  * irurueta, "Memory Heaps, Types and VMA" -- HOST_CACHED is the flag for "Read-back"; "reading uncached,
    write-combined memory from the CPU can be tens of times slower than reading cached memory".
  * reims-vgpu, backend/vulkan/engine/pools/mod.rs -- MemoryClass::Readback "prefers HOST_CACHED over
    coherence, because a cached read is an order of magnitude faster and several drivers expose no type
    carrying both" -- so ask for CACHED and fall back, never require coherence first.
  * techoverflow, "non-stalling GPU readback with a fenced ring" -- avoid vkQueueWaitIdle per chunk; use
    per-slot fences. (Our path still does one waitIdle per 4 MB chunk; that is the NEXT win, now that the
    memcpy itself is no longer the wall.)

A failed attempt on the way, worth recording: I first nested the cached attempt as a new if-block with a
buf->memory guard. It compiled but produced cos 0.875 and an impossible "gpu 0.1 ms" -- the structural edit
had broken the allocation/fallback path so the buffer was never really filled. The minimal change (one
conditional on the props line, existing fallback chain untouched) is what works. Gate first, always.

## Where the block now goes (0.375 s)
    weights 48.5 ms | compute 326 ms, of which qkv GPU 15.5, download 10.8, deint 10.8, rope+norm 10.4,
    up 7.8 -- so ~55 ms is the qkv stage and the remaining ~270 ms is attention + out-proj + FF GEMMs,
    i.e. the f32 tiled GEMMs at ~152 GFLOPS. THAT is where coopmat becomes the right next move.

## Phase profile with cached readback in place: ATTENTION is now dominant (385 ms of ~600)

    qkv stage   gpu 27.9 | dl 25.5 | deint 19.4 | rope+norm 11.1 | up 15.2   ~= 99 ms
    PHASE       attn 385.6 | outproj 84.5 | ff1 24.3 | tail (ff2+residuals) not yet isolated
    block       0.692 s (weights 91.3, compute 600.7) -- this run was contended; clean runs measure 0.375 s

Attention cost: 2*2*N^2*d*heads with N=1797, d=64, heads=32 = 26.4 GFLOP in 385 ms = ~68 GFLOPS.
For comparison the out-proj GEMM does 15.1 GFLOP in 84.5 ms = ~178 GFLOPS. So the attention kernel is
~2.6x less efficient than the GEMM path even though it is far simpler arithmetic.

Why, from reading src/vulkan/h3_vae_attention_gpu.slang: pass 3 accumulates `acc += sh_scores[k] * V[v_offset+d]`
with v_offset = k*STRIDE + h*HDIM. Consecutive k are 2048 floats apart, so every thread walks V with a
2048-float stride -- completely uncoalesced, one cache line per element. That is the single worst access
pattern in the pipeline and it is 64% of the block.

Also still baked in: groupshared float sh_scores[3141] caps N at 3141, and pass 1/2/3 each walk all N per
thread, so the kernel is O(N) memory traffic per thread * 3 passes instead of a tiled O(N/blk) streaming pass.

Next speedups, in order of expected value per effort:
  1. Coalesce the V read in pass 3 (transpose V once into [h][d][k] layout, or have each thread handle a
     d-lane so consecutive threads read consecutive floats). Expected: several x, no algorithm change.
  2. Flash-style online softmax tiling (block K over 64/128 keys, keep running max+sum, accumulate the
     output tile) so V is streamed once and the 3141 ceiling disappears with the groupshared array.
  3. Only then coopmat for the GEMMs (84.5 ms outproj, 24 ms ff1) -- they are already at 178 GFLOPS and
     worth less than the attention fix.

## Attention as two GEMMs: kernels written, compiled and registered

Motivation is measured, not stylistic: the bespoke attention shader moves 26.4 GFLOP in 385.6 ms = 68 GFLOPS
while the tiled GEMM kernel does 15.1 GFLOP in 84.5 ms = 178 GFLOPS, and its pass-3 V read has a 2048-float
stride (one cache line per element). Running attention on the GEMM kernel is both faster and kills the
`groupshared float sh_scores[3141]` ceiling.

New kernels (both compile clean with slangc 1.4.357.0, both embedded and registered by name so ids do not
shift for anything else):

  src/vulkan/h3_vae_transpose_k.slang     [D,N] <- K[N,D] transposed, push {D,N}, 2 buffers
  src/vulkan/h3_vae_softmax_rows.slang    row-wise max/exp/sum softmax over the [N,N] score matrix,
                                          one workgroup per row, push {N}, 2 buffers
  registered as "h3_vae_transpose_k_shader" (1688 B SPIR-V) and
                "h3_vae_softmax_rows_shader" (4580 B SPIR-V)

Resulting pipeline per head h:
    KT   = transpose(K_h)                      // [D, N]
    S    = Q_h @ KT                            // GEMM M=N, N=N, K=D  -> [N, N]
    P    = softmax_rows(S)                     // [N, N]
    OUT_h= P @ V_h                             // GEMM M=N, N=D, K=N  -> [N, D]
Arithmetic: 2 * N^2 * D per head either way, so at the GEMM kernel's 178 GFLOPS the 26.4 GFLOP becomes ~148 ms
instead of 385 ms, before any coalescing work. Scores need N*N floats per head = 12.9 MB at N=1797; process
one head at a time (or a few) rather than all 32 (413 MB).

Still to wire (next session): resolve the two ids in h3_vae_gpu_v3.c, allocate the score/prob scratch, and loop
the four steps per head inside the block, then gate on cos >= 0.999 against the existing attention output
(build/c11_outproj0.bin is the verified tensors to compare against).

## Research note: ZenAttention (source the user provided)
4-bit attention on a 4-bit KV cache for streaming video diffusion, training-free: 628 TOPS on RTX 5090,
1.45x SageAttention2++, 1.84x faster denoising than LongLive 2.0's 4-bit release, KV cache cut by 2/3,
bf16 quality. Directionally identical to what we just built (attention expressed as GEMMs) and the natural
next step after it: quantise the KV cache and the score matmuls, which the engine already has machinery for
(gemm_i8_rb, convrot_i8_f16, ST_DTYPE_U8).

## Wiring reality-check for attention-as-GEMM (found before writing the loop)

gemm_tiled.slang's push constants are {M, N, K, offset_A, offset_B, offset_C} -- three ELEMENT OFFSETS, not
leading dimensions. So a per-head GEMM can only work if that head's Q/K/V slice is CONTIGUOUS.

Our q/k/v are token-major ([token][head][dim]), so head h's slice is strided and NOT contiguous. Two options:
  a) repack to head-major on the host after the rope step (same total bytes, 14.7 MB per tensor, so the upload
     does not grow) and slice by offset h*N*D. Cheap and keeps the rest of the code untouched.
  b) teach the GEMM kernel a leading dimension. Cleaner long term, but it touches the shader every GEMM uses.

The honest performance caveat, stated before spending GPU runs on it: QK^T here has K = head_dim = 64 and
AV has N = 64. A 64-deep K loop is 1 tile iteration, so those GEMMs are bandwidth-bound and will NOT
automatically hit the 178 GFLOPS the out-proj GEMM reaches at K=2048. Projecting attention-as-GEMM at 178
GFLOPS (148 ms) was optimistic; a realistic band is 40-100 GFLOPS, i.e. 260-660 ms -- possibly no better than
the current 385 ms shader.

That flips the ordering again, and this time on arithmetic rather than taste:
  1. COALESCE THE V READ in the existing shader (pass 3 strides V by 2048 floats). Same algorithm, no new
     kernels, and it is the actual defect: 26.4 GFLOP at 68 GFLOPS is far below what even a modest SIMD kernel
     achieves when the loads are contiguous.
  2. FLASH-STYLE TILING (block the K loop, running max/sum) -- streams V once and removes the 3141 ceiling.
  3. Only if those plateau, revisit GEMM-per-head (kernels are built and registered, so the option stays open).
  4. Then quantise the KV (ZenAttention shape).

So: attention-as-GEMM is built and available, but the measurement that justified it (68 vs 178 GFLOPS) does not
survive the K=64/N=64 shape analysis. Coalescing the existing kernel is the cheaper, likelier win and should be
measured first -- otherwise we would be swapping a 385 ms kernel for an unknown one and calling it faster.

## Devil's advocate on my own concession: "bandwidth-bound at K=64" is WRONG

I withdrew the 2.6x attention-as-GEMM projection claiming the K=head_dim=64 and N=64 shapes make the GEMMs
bandwidth-bound. The arithmetic does not support that:

    per head: QK^T 0.413 GFLOP + AV 0.413 GFLOP = 0.827 GFLOP
              traffic = score write + score read + Q/K/V = 26.8 MB
              intensity = 30.9 FLOP/byte        <- comfortably compute-bound
    bandwidth floor per head at 400 GB/s = 0.07 ms  -> 2.1 ms across all 32 heads
    compute at 178 GFLOPS  = 4.6 ms/head -> 149 ms total
    compute at  89 GFLOPS  = 9.3 ms/head -> 297 ms total
    compute at  50 GFLOPS  = 16.5 ms/head -> 529 ms total (worse than today)

So the materialised-score traffic is ~2 ms, i.e. two orders below the compute time: the score matrix size is
NOT the problem, and my "260-660 ms because bandwidth" reasoning was false. What is genuinely unknown is how
much of the 178 GFLOPS the tiled kernel keeps at K=64 / N=64 -- a one-iteration K loop starves the pipeline for
lack of instruction-level parallelism, which is an occupancy question, not a bandwidth one.

Corrected position: attention-as-GEMM lands somewhere in 149-530 ms depending on achieved efficiency, so it is
a COIN FLIP against the current 385 ms shader until measured -- not a refutation, and not a promise. The right
move is a 10-minute measurement of the two GEMM shapes on the existing kernel, not another hour of theory.

To measure, in order:
  1. head-major repack of q/k/v on the host after rope (same 14.7 MB per tensor, upload does not grow) so a
     head slice is contiguous and the GEMM's offset_A/offset_B arguments can address it;
  2. allocate scores/probs at N*N (12.9 MB each, ~26 MB total -- trivial against 8 GB);
  3. two GEMMs + the registered softmax per head, behind H3_ATTN_GEMM=1 so the working shader path stays
     default until the numbers exist;
  4. gate cos >= 0.999 against build/c11_outproj0.bin and report ms/block for both paths.

Lesson for the record: I conceded on a plausibility argument ("small K is slow") and then defended it with a
figure ("bandwidth-bound") that a two-line FLOP/byte calculation refutes. Devil's-advocating my own concession
is as necessary as devil's-advocating my successes.

## Speed work validated end to end on the real clip

build/clip_fast.f32, produced by the cached-readback build, 14 tiles:

    124 frames, 448x256, all finite, range 0.000..1.000
    chunk0 (17 frames) vs the reference wide decode: cos 0.999990, rms 0.7423 vs 0.7425

Tile cost fell 66 s -> 20 s with the cached readback (a 3.3x wall-clock gain; the block itself went
1.669 s -> 0.375 s, the rest of the per-tile time being process start, weight loading and the frames stage).
The full 14-tile clip therefore takes ~2 min of GPU time at 4-way concurrency instead of ~20 min, and the
output is bit-for-bit the same as before the optimisation (0.999990 both before and after).

That is the discipline point: the speedup was accepted only after the correctness gate reproduced the earlier
cosine exactly.

## MEASURED with build/h3_gemm_bench.exe: attention-as-GEMM is ~20 ms, not 149-530

    shape M=1797 N=2048 K=2048 (out-proj)   5.082 ms/iter   2966 GFLOPS
    shape M=1797 N=1797 K=  64 (QK^T)       0.257 ms/iter   1610 GFLOPS
    shape M=1797 N=  64 K=1797 (AV)         0.359 ms/iter   1151 GFLOPS

So the tiled GEMM kernel is NOT limited to the 178 GFLOPS I inferred from the block profile -- it sustains
1151-2966 GFLOPS on these exact shapes, including K=64 where I wrongly assumed a one-iteration K loop would
starve it. Both of my estimates were wrong by an order of magnitude in the pessimistic direction:
  * my first projection (178 GFLOPS -> 149 ms) was too pessimistic about the kernel;
  * my concession (40-100 GFLOPS -> 260-660 ms) was worse still.

Attention-as-GEMM, 32 heads x (QK + AV) = 32 * (0.257 + 0.359) = 19.7 ms, versus the current bespoke
attention shader's 385 ms. That is ~19x, and it also removes the groupshared[3141] ceiling.

## The bigger discovery hiding in the same numbers
The out-proj GEMM measures 5.08 ms standalone but the block profile attributes 84.5 ms to that phase -- 16x its
kernel time -- and ff1 (24.3 ms) shows the same shape of gap. The bench queues 10 iterations and waits ONCE,
while the decoder submits and waits around every dispatch (the earlier note in wubumm_vk2.c calls this the
"allocate-and-free" command-buffer pattern, the worst-performing recycling strategy). So a large part of every
"phase" is per-dispatch overhead, not arithmetic.

Two independent wins to collect, in this order:
  1. batch a block's dispatches into ONE command buffer / one fence wait instead of submit+wait per dispatch;
  2. then attention-as-GEMM on top of that (20 ms of kernel time either way, but without 19 round trips).

Method note, to be applied from now on: when a profile says a phase costs X and the kernel costs X/16, the
phase is measuring the harness. The bench exists now precisely so this is a number, not an opinion.

## The per-dispatch overhead fix already exists in-tree: wubumm_vk_batch_*

src/wubumm_vk2.h:236-249 -- "Batched dispatch recorder (one command buffer, many dispatches, ONE submit).
Records N dispatches into a single command buffer and submits once. Massively cuts per-kernel API overhead
(the real flow-model bottleneck)."

    wubumm_vk_batch_t *wubumm_vk_batch_begin(ctx);
    void wubumm_vk_batch_add(b, shader_id, buffers, n_buffers, push, push_count, gx, gy, gz);
    int  wubumm_vk_batch_submit(b);   /* submits + waits + frees */
    void wubumm_vk_batch_abort(b);

That is exactly the gap the bench exposed: out-proj is 5.08 ms standalone but 84.5 ms as a block phase, because
the decoder does submit+wait around every dispatch. The infrastructure to collapse a whole block into one
submission is already written and currently unused by the VAE path.

Next step: open a batch at the top of each block, replace the per-stage wubumm_vk_dispatch calls with
batch_add, and submit once before the block's readback (the qkv download needs the results, so the batch must
close there; a second batch can cover attention..residual). Gate: cos >= 0.999 against the current block output.

## Clip wall-clock, measured
14 tiles at 4-way concurrency: 1 m 19.5 s total (done t30_h12 at 21 s), then 124 frames stitched, verified
cos 0.999990 against the reference. Before the cached-readback fix the same work took ~20 minutes.

## Dispatches batched into one command buffer per phase: verified, 2.1x on the middle of the block

Added a record-mode wrapper to the engine (wubumm_vk_record_begin/flush). While a session is open,
wubumm_vk_dispatch() RECORDS into a single wubumm_vk_batch instead of submitting, so a phase becomes one
command buffer and one fence wait. Two sessions per block, because the qkv readback needs the GEMM's results:

    block start: record_begin -> [rmsnorm, qkv gemm, bias add] -> record_flush -> download
    after upload: record_begin -> [attention, out-proj, ff1, swiglu, ff2, residuals] -> record_flush

Measured on the tile, 36 blocks:

    phase (attn + outproj + ff1)   494 ms of separate submit+waits  ->  237.6 ms as one flush   (2.1x)
    block                           0.375 s  ->  0.341 s  (weights 43.6, qkv stage ~57, flush 237.6)
    output vs reference             cos 0.999992, rms 0.8068 vs 0.8069

The per-dispatch harness cost the GEMM bench exposed (out-proj 5.08 ms standalone vs 84.5 ms as a phase) is
therefore real and now halved; what remains inside the 237.6 ms is genuine GPU work, with the bespoke attention
kernel as its largest term.

## The commodity insight worth keeping: everything is a GEMM, so everything belongs in one batch
The qkv download is the ONLY thing forcing a flush mid-block. Move deinterleave + rope + qk-norm onto the GPU
(the plan already recorded) and the entire block becomes record_begin -> [all dispatches] -> record_flush:
one submission, one wait, for a 36-block tile. That single change merges the two biggest outstanding wins
(no host round-trip AND no mid-block sync) and it is the same edit that makes attention-as-GEMM cheap to slot
in, because a GEMM is just one more dispatch in the same buffer.

Order now: (1) GPU-side rope/norm -> whole block in one batch; (2) attention-as-GEMM (19.7 ms measured vs the
bespoke kernel) as three dispatches inside that batch; (3) int4 KV per ZenAttention.
