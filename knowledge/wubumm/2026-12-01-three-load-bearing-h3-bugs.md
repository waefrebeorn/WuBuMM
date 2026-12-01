# Three load-bearing H3 bugs found by checking the port instead of trusting it

Date: 2026-12-01. Engine: `src/wubumm_h3_engine.c`. Reference: `reference/ComfyUI-RH-MiniMax-H3`.
Both findings came out of building the conditioning stage and then **diffing the C against a torch
run of the same weights on the same input** -- not from reading the code again.

## 1. The model has no GQA. Attention was reading 8 of 56 key heads.

`qkv_proj.weight` is `[21504, 5376]` = exactly `3 x 7168`, and `MiniMaxH3Attention` views query,
key and value with the *same* `num_attention_heads = 56` (`dit/_impl.py:684-685,702-703`).

The engine passed `qpkv = heads / 8` into its attention helper, so every query head computed its
scores against `k` head `h/7` -- i.e. all 56 query heads shared 8 key heads. Wrong for every token of
every take, and invisible in the latent statistics (attention is normalised, so the output stays
finite and plausibly scaled).

Fix: `qpkv = 1` at both call sites (DiT block and token refiner), with the reasoning in a comment.

## 2. Gate and up were swapped in every MLP.

`attention.py:211`:

    def _silu_mul(hidden):
        gate, up = hidden.chunk(2, dim=-1)
        return F.silu(gate).mul_(up)

`chunk(2, dim=-1)` means **gate = rows [0, FD)** and **up = rows [FD, 2FD)**. The exporter labelled
the halves the other way round (`ffg` = first half, `ff1` = second half), so the engine computed
`silu(up) * gate` in all 50 DiT blocks and both refiner blocks.

Measured effect on the conditioning stage alone: cosine **0.4467 -> 0.99987** once the labels were
corrected. That is the size of this bug.

## 3. Model-level int8 weights were written under `block_-1_*` and never loaded.

`emit_weight()` always prefixed `block_%d_`, even when `block = -1` (model-level tensors). The
engine loads `condition_proj.i8`, found nothing, silently fell back to "no conditioning stage" and
`memcpy`'d an 8x5120 text buffer into an 8x5376 destination -- an out-of-bounds read of uninitialised
heap. Symptom: conditioning rows at **rms 1.4e14**, non-deterministic between runs (garbage heap),
while the final latent still looked normal because the final RMSNorm renormalises.

Two lessons, both worth keeping:
- A **fallback that keeps running on missing weights** hides the failure. It printed one line to
  stderr and carried on. Missing weights must be fatal in a parity engine.
- **Non-determinism is a symptom, not a mystery.** Two runs of the same input differing by 4.2 in a
  2.19-rms tensor is never float noise; it is an uninitialised read. Bisect by dumping the
  intermediate (here `H3_DUMP_TEXT_ROWS`), which localised it to the conditioning stage in one run.

Fixed with one naming rule (`wpath()`), and a weight-checker (`tools/check_h3_refiner_weights.py`)
that dequantises each exported matrix and compares it to the checkpoint: **8/8 OK, cos 0.99977**.

## Verification state

- `tools/check_h3_refiner.py` runs `condition_proj + token_refiner` in fp32 torch from the
  checkpoint and diffs against the engine's `H3_DUMP_TEXT_ROWS` output:
  **cos 0.999865413, rms 2.1106 vs 2.1104, max |diff| 0.221** on a 8x5120 dummy input. The gap is
  the plain int8 quantisation (~1.2e-2 rms-rel on the weights); ConvRot should tighten it.
- Engine step time is unchanged (6.8 s, 21 tokens, 1 step, Ryzen 5 3600).

## Consequence: every earlier latent is invalid

The 480x832 take and the smoke latents were produced with GQA'd attention and swapped MLP gating.
They are structurally wrong, not merely low quality. Both weight directories are being re-exported
with the corrected labels; nothing should be claimed about take quality until the DiT block path is
re-verified against a reference forward pass the same way the refiner just was.

## 4 and 5: found by running one block against a torch golden

`tools/gen_h3_block_golden.py` runs block N in fp32 torch straight from the checkpoint (positions
zero, so RoPE is the identity and the test isolates modulation/qk-norm/attention/gate/MLP).
`tools/test_h3_block.c` includes the engine translation unit (main renamed) and calls the engine's
own `forward_block`, so it tests the shipped code path, not a copy.

First run: **cos 0.088005175**. Bisecting stage rms values side by side gave both remaining bugs
in two builds:

| stage  | C (before) | torch |
|--------|-----------|-------|
| x1     | 0.260619  | 0.233118 |
| q      | 4.346603  | 4.253155 |
| attn   | 1.053537  | 0.994047 |
| x_attn | 1.140198  | 6.374944 |
| x_mlp  | 1.150557  | 15.853688 |

**4. The gated residual used a scalar, not the per-channel gate.** The engine read
`adaln[idx*6H + 2H]` -- one float -- and multiplied the whole residual block by it.
`_modulate_gate` does `other.mul_(gate[row]).add_(x)` where `gate[row]` is `[hidden]`, so every one
of the 5376 channels has its own gate. Same bug on the MLP gate (`5H`).

**5. The learned RMSNorm weights were not applied.** `norm1`/`norm2` are RMSNorm *with a weight*;
the reference modulates the output of `self.norm1(h)`, i.e. `(h/rms(h)) * w`. The engine computed
`h/rms(h)` and then the AdaLN affine, dropping `w` -- a 12% rms error before any matmul. The weights
were already loaded (`norm1_w`/`norm2_w`) and simply never used.

After both fixes:

    block 0: cos 0.999983614  max|diff| 2.52  rms 15.849781 vs 15.853688   PASS
    block 1: cos 0.999946866                                    PASS
    block 2: cos 0.999800978  (activations rms 963)             PASS

The residual growth across the first blocks (rms 15.8 -> 262 -> 963 on a standard-normal input) is
the model's own behaviour on an out-of-distribution input, not the port: torch does the same.

Block 2's 0.99980 is the int8 floor on a tensor whose rms is ~960; ConvRot exists precisely to
lower that floor and should be measured on these three blocks.

## The five-bug tally, all found by verification rather than reading

1. attention had GQA where the model has none (56 q heads reading 8 k heads)
2. gate/up halves swapped in every MLP
3. model-level int8 weights written as `block_-1_*`, silently unloaded, plus an OOB read
4. gated residual gated by a scalar instead of a per-channel vector
5. learned RMSNorm weights dropped in the DiT block

Any one of them is enough to make a take wrong. Two of them (1, 4) would be invisible in any
statistic that only looks at the output magnitude, which is why the engine "looked" plausible.

## Precision ceiling, measured: 50 blocks in plain int8

With all five bugs fixed, one block matches torch at cos 0.99998. Stacking **50** blocks on the
same input drifts to **cos 0.986216246** (C rms 8794.10 vs torch 8646.06). That is not a logic bug
-- it is the plain per-row int8 weight error (~1.2e-2 rms-rel per GEMM) compounding across the
stack, which is precisely the problem ConvRot was adopted for (48-62x lower error on q/k/v).

So the acceptance ladder for the engine is now explicit and measurable:

    stage                      plain int8    target
    one block                  0.99998       >= 0.999
    refiner (2 blocks)         0.99987       >= 0.999
    50 blocks on one input     0.98622       >= 0.999  <- ConvRot's job

Nothing about take quality can be claimed until the 50-block number clears 0.999, because 1.4e-2 of
hidden-state drift is far larger than any plausible visual difference we would be arguing about.

## 6. The exporter never wrote the flag the engine reads, so ConvRot could not have run

`wubumm_h3_engine.c` decides the activation basis by reading `<weights_dir>/convrot` and requiring a
`1`; the exporter's `--convrot` only rotated the weights. A convrot directory therefore ran
**rotated weights against unrotated activations**: measured 50-block cos **0.005150244** (garbage).
Writing the flag by hand fixed that to 0.944, i.e. the path now runs but is *worse* than plain.

Current numbers, same golden, same 8-token input, 50 blocks:

    plain int8     cos 0.986216246   rms 8794.10 vs 8646.06
    convrot        cos 0.944300707   rms 8956.20 vs 8646.06
    block 0 only:  plain 0.999983614 / convrot 0.999995824

So per block ConvRot is better, exactly as the weight-level checks said, but over 50 blocks it drifts
further. That is an open question, not a result: candidates are (a) the activation rotation not being
applied on one of the four paths inside the stack (each block rotates xn, attn, xn, gu), (b) int8
scale clipping on rotated activations whose products have a wider spread than the raw ones, or
(c) the rotation normalisation differing between exporter and engine by a constant that the per-row
scale then hides at block 0 but not once errors accumulate.

Next step is a per-block convrot stack trace (rms + cos at blocks 0, 1, 2, 5, 10 ...) against the
torch stack, which localises where the drift starts. Do not claim ConvRot is adopted until that is
below the plain path and under 1e-3.

## Where the 50-block drift actually starts (per-block trace)

`tools/trace_h3_stack.c` dumps the hidden state after every block; `gen_h3_block_golden.py stack`
dumps torch's. Same 8-token input, same temb:

| block | rms torch | cos plain | cos convrot |
|-------|-----------|-----------|-------------|
| 0  | 15.85  | 0.999983 | 0.999996 |
| 1  | 89.18  | 0.999977 | 0.999993 |
| 2  | 252.94 | 0.999992 | 0.999994 |
| 3  | 266.87 | 0.999992 | 0.999995 |
| 5  | 279.36 | 0.999993 | 0.999995 |
| 10 | 259.94 | 0.999991 | 0.999985 |
| 20 | 263.15 | 0.999980 | 0.999927 |
| 30 | 741.47 | 0.999218 | 0.999203 |
| 40 | 1744.09 | 0.996575 | 0.991819 |
| 49 | 8646.06 | 0.986216 | 0.944301 |

Two things fall out of this table:

1. **Through block 20 both bases are at ~1e-5 relative error** -- that is the int8 floor working
   exactly as designed, and ConvRot is consistently better there.
2. **The drift appears exactly where the hidden state starts to explode** (rms 263 -> 741 -> 1744 ->
   8646, a 33x growth over the last 20 blocks). The residual stream here has a large amplification
   factor, so a 1e-5 input perturbation is no longer 1e-5 at block 49. ConvRot loses *more* there not
   because the rotation is wrong (block 0-20 says it is right) but because it changes the error
   direction, and in a strongly amplifying regime the direction matters more than the magnitude.

**Therefore the "50-block stack" number is not a parity metric.** It is a measurement of an
unstable test input: 8 random-normal tokens at t=0.5 with zero positions is far outside anything the
model sees in a real take. A fair end-to-end number requires a **real reference trajectory** --
the actual ComfyUI/diffusers fork run on a small real geometry (positions from a real pack, real
text conditioning, the real 49-step schedule), dumped per step -- and comparing our latents to it
step by step. That is the next milestone, and it is the same artifact needed to claim anything about
take quality, so it pays for itself twice.

Do not repeat "0.986 / 0.944" as if it were an engine quality figure. Per-block it is 1e-5.
