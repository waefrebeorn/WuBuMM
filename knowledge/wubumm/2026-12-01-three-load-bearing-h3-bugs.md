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
