# ConvRot: what ComfyUI's `int8_tensorwise` + `convrot` actually is, and the 48-62x it buys

Both H3 checkpoints I have been staring at carry the same metadata:

    "comfy_quant": {"format":"int8_tensorwise","convrot":true,"convrot_groupsize":256}

and ComfyUI just shipped `minimax_h3_video_vae_int8_convrot.safetensors` with a blog claiming a 2x
faster VAE (24.3 s -> 12.7 s on a 5090, 1344x768, 129 frames; int8 decoder matches the standard
decoder at **67.7 dB PSNR**, 77 % of colour values bit-identical). So `convrot` is not a mystery
flag — it is their quantisation scheme, and it is readable in `comfy_kitchen`.

## 1. The scheme, verbatim from comfy_kitchen

`tensor/int8_utils.py`:

    H  = normalised REGULAR Hadamard of size 256 (kron of H4 four times, /16)
    H4 = [[1,1,1,-1],[1,1,-1,1],[1,-1,1,1],[-1,1,1,1]]      # regular: every row sums to +2
    W_rot = W.reshape(out, K/256, 256) @ H^T
    x_rot = x.reshape(K/256, 256) @ H                        # at runtime
    q, s  = row-wise int8 of W_rot,  s = max|row| / 127

`H` is orthonormal and symmetric, so `dot(q, x_rot) * s == dot(W, x)` exactly up to the rounding —
the rotation never has to be undone for a matmul. What it changes is the *distribution* the row-wise
quantiser sees: outliers are spread over 256 lanes before they can set a row's scale.

Note it is the **regular** construction, not Sylvester. That matters: the all-ones vector is an
eigenvector with eigenvalue 1 for the regular form and maps to a single spike under Sylvester. The
unit test uses exactly that to prove which matrix got built.

## 2. Measured on block 0 of the local f16 checkpoint

Weight space, relative RMS after un-rotating the dequantised rows back into the checkpoint's basis
(`tools/check_h3_convrot_weights.py`, reads the files the exporter actually wrote):

| matrix | plain | convrot | gain |
|---|---|---|---|
| q 7168x5376 | 1.043e-02 | 2.145e-04 | **48.6x** |
| k 7168x5376 | 1.146e-02 | 2.141e-04 | **53.5x** |
| v 7168x5376 | 1.330e-02 | 2.143e-04 | **62.1x** |
| out 5376x7168 | 1.440e-02 | 6.762e-03 | 2.1x |
| ffg 14336x5376 | 1.022e-02 | 6.203e-03 | 1.6x |
| ff1 14336x5376 | 1.022e-02 | 6.312e-03 | 1.6x |
| ff2 5376x14336 | 1.258e-02 | 6.060e-03 | 2.1x |

GEMM space, cosine of `W x` against `W_q x_rot` for random x (`tools/check_h3_convrot_gain.py`):
worst-case cos **0.9998901 -> 0.9999701**, q/k/v at 0.9999999 with relative error 1.05e-2 -> 2.1e-4.
The MLP projections gain less in GEMM terms than in weight terms because a random activation already
averages the residual error out; the weight-space gain is what compounds through 50 blocks of
non-random, correlated activations.

## 3. The metric trap this exposed

The exporter used to report `max_error / amax` as "relative error". That number is **bounded by
0.5/127 = 3.937e-3 for any round-to-nearest quantiser**, so it printed the same 3.937e-03 for plain
and convrot and looked like the rotation did nothing (the earlier `rel=3.937e-03` in every block line
was this artefact, not a result). It is now relative RMS error against the row's RMS signal, in dB —
the only form that can show an improvement.

## 4. C11 implementation (`src/wubumm_h3_convrot.{h,c}`)

Radix-4 butterflies, four levels over each 256-group, scaled by 1/16:

    for s in 1, 4, 16, 64:  for each base, for i < s:  butterfly(x[base+i], x[base+i+s], x[base+2s+i], x[base+3s+i])

`tools/test_h3_convrot.c` checks 12 properties: every entry +-1/16, symmetry, `HH^T = I`, the
butterfly equals the matrix on random input, involution, norm preservation, group independence, bad
lengths rejected, and the regular-Hadamard all-ones eigenvector. `CONVROT UNIT: PASS`.

Cross-checked against numpy: the 256x256 matrix dumped by the C module is **bit-identical** to
`np.kron` of the regular H4, normalised.

## 5. Engine contract

- The exporter writes `<outdir>/convrot` containing `0` or `1`, next to the weights it describes, so
  the flag cannot drift from the data.
- `wubumm_h3_engine.c` reads it at init (`convrot=N` in the load banner) and rotates each GEMM input
  into one shared scratch buffer: qkv share a rotation (same K=H), then out (K=IH), ff1/ffg (K=H),
  ff2 (K=FD).
- All three contraction lengths are multiples of 256 (5376 = 21x256, 7168 = 28x256, 14336 = 56x256),
  which the exporter asserts instead of truncating.

## 6. Still open

- Full 50-block convrot export is running (~2 min/block); plain `h3_q8_weights` stays for A/B.
- No end-to-end parity number yet: the engine's sampler is still wrong relative to the reference
  (linear 14.6 -> 0.01 sigmas, `temb[0] = sigma`, residual-velocity Euler) and its attention path
  allocates `seq x seq` scores per head, so anything past a few thousand tokens is unreachable on CPU.
  Both are separate, larger jobs than the quantiser.
- The int8 *VAE* is a drop-in file on the ComfyUI side; porting that path here needs the decoder's
  conv layout, not just the Hadamard.
