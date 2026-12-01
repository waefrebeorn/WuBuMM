# ConvRot can be folded onto the activations — measured, not assumed

Date: 2026-12-01. Repo: WuBuMM. Weight file: `D:/models/h3/breakingdarules/minimax_h3_mt_video_vae_int8_convrot.safetensors`.

## The claim

H3 / VAE INT8 weights are stored ConvRot-rotated: `W = R(Wq)`, where `R` applies the 256-point butterfly along `k`
to every row. The current dequant path un-rotates the whole weight matrix before a GEMM. Because `R` is self-adjoint
on the `k` axis,

    C = A · R(Wq)ᵀ = R(A) · Wqᵀ

so the rotation can be moved to the **activations**. The activation matrix has M rows (tokens, ~128) and the weight
matrix has N rows (16384 for `ff.w1`, 28672 for the transformer's `fc1`), so the fold removes roughly `N/M` of the
rotation work — and it means the packed INT8 weights can go straight into a fused dequant GEMM with no ConvRot stage.

Per-row scale commutes with the fold because it is a scalar per row: `R(s·Wq) = s·R(Wq)`, and the fused kernel applies
`s` at the store.

## Evidence

`tests/convrot_activation_fold.c` (synthetic, double accumulation, M=24 N=20 K=256):

    fold rel_L2 1.176976e-07  max|d| 1.907349e-06
    C rms 5.589308e+00

`tests/convrot_fold_real.c` (shipped INT8 ConvRot weights, `ff.w1` 16384×2048, 128 rows, M=8, double accumulation):

    real-weight fold: rel_L2 1.266655e-07  max|d| 1.564622e-07  rms(C) 2.686152e-01
    FOLD HOLDS on shipped INT8 ConvRot weights

Both land at float32 rounding noise; `rms(C)` is reported so a tiny relative error cannot hide a tiny result.

Build/run:

    gcc -std=c11 -O2 -mavx2 -Isrc tests/convrot_activation_fold.c src/wubumm_convrot.c -lm -o build/convrot_fold.exe
    ./build/convrot_fold.exe

    gcc -std=c11 -O2 -mavx2 -mf16c -Isrc tests/convrot_fold_real.c src/wubumm_convrot.c src/wubumm_safetensors.c -lm \
        -o build/convrot_fold_real.exe
    ./build/convrot_fold_real.exe <weights.safetensors> <weight_tensor> <scale_tensor> [rows] [act_rows]

Neither test hardcodes the tensor name or geometry: they are arguments, and `K % 256 != 0` is refused rather than
silently truncated.

## GPU composition, end to end (the one that matters for production)

`tools/bench_fold_real.c` runs the candidate path and not just the identity: rotate the activations on the CPU, feed
the *unrotated* packed INT8 plus per-row scales to the fused kernel `wubumm_vk_gemm_i8_rb` (so no weight is ever
un-rotated and no f16 matrix is materialised), then compare to `A · R(Wq)ᵀ` accumulated in double on the CPU.

    real INT8 ConvRot weights: ff.w1  N=128 (of 16384)  K=2048  M=8
    folded GPU path vs A*R(W)^T reference: rel_L2 7.928388e-07  max|d| 1.133828e-06  rms(ref) 2.686152e-01
    GPU FOLD PATH MATCHES

Reproduce: `bash tools/run_fold_real.sh` (exit 77 with a SKIP message when the 40 GB checkpoint is not local, so an
absent file can never read as a pass).

## What this changes

1. **No ConvRot GEMM kernel is needed.** The plan was a second fused kernel that rotated inside the tile. The fold
   removes that kernel from the critical path entirely.
2. **`wubumm_vk_gemm_i8_rb` is now directly usable for ConvRot weights.** It was built and gated but unreachable
   (shader table was full at 64 — fixed in `1cd0671`); its contract is `C = A·(B·scale)ᵀ` with plain packed INT8,
   which is exactly what the folded path produces.
3. **The rotate itself must run on floats.** `wubumm_vk_convrot_i8_f16.slang` is INT8→F16 and cannot serve this;
   at M ≈ 128 tokens the rotate is ~3.7M float ops, so doing it on the CPU is defensible and avoids a third kernel
   until a measurement says otherwise.

## Not yet verified

- The fold in the live decoder/transformer loop (end-to-end latent cos vs the current path). The identity and the GPU
  composition are both proven; the loop still has to be switched and the resulting latents compared.
- Which module should own the activation rotate. `src/h3vk2_wload.c` already has the dequant+rotate helper, but nothing
  in the tree calls it (`h3vk2_wload_create`/`dequant_rows` have zero callers), so the live loops read weights through
  some other path and the rotate has to be re-homed rather than toggled.
- Whether `gemm_i8_rb`'s 64×64 tile is the right shape for the token counts the denoiser actually uses (M=128 is two
  tiles of 64; a 16×64 sketch would waste less). Measure before choosing.
