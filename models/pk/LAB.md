# Plato's Key lab — H3 text-conditioning adapters

Source: <https://huggingface.co/Alissonerdx/TE-PK-Minimax-H3> (Apache-2.0). Target space: MiniMax-H3 native (Qwen3-VL-32B layer 50 unnormalized, 5120-dim).

Regenerate this file and `manifest.json` with `python build_manifest.py`.

## The math (from `tooling/platos_key_core.py`, verified)

```
y = (x - donor_mean) @ R * scale + target_mean
```

`x` is the donor encoder's hidden state, `R` is [d_donor, 5120]. For `4layer` keys
`x` is the CONCATENATION of the hidden states at `donor_layers` (see the Layers
column), so d_donor = 4 x d_model. `scale` multiplies BEFORE the target mean is
added. Closed-form Ridge; no gradients, no LoRA, no MLP.

## Available keys

| key | donor | layers | d_donor | R dtype | cos mean | p10 | R2 | MB |
|---|---|---|---|---|---|---|---|---|
| `minimax_h3_32b_pk_ridge_4layer_gemma4_31b.safetensors` | 842da3794eaa0b77d5f08bae87a17459d91ff475 | 4 -2,-15,-28,-40 | 21504 | F16 | 95.78% | 89.49% | 0.657793 | 220.3 |
| `minimax_h3_32b_pk_ridge_4layer_gemma4_26b_a4b.safetensors` | google/gemma-4-26B-A4B-it | 4 -2,-8,-14,-20 | 11264 | F16 | 95.24% | 87.90% | 0.616455 | 115.4 |
| `minimax_h3_32b_pk_ridge_4layer_gemma4_e4b.safetensors` | google/gemma-4-E4B-it | 4 -2,-10,-18,-26 | 10240 | F16 | 95.14% | 87.91% | 0.60963 | 104.9 |
| `minimax_h3_32b_pk_ridge_4layer_gemma4_e2b.safetensors` | google/gemma-4-E2B-it | 4 -2,-8,-15,-22 | 6144 | F16 | 94.93% | 87.45% | 0.594546 | 62.9 |
| `minimax_h3_32b_pk_ridge_4layer_inkling2_mini.safetensors` | thinkingmachines/Inkling-2-Mini | 4 -2,-7,-12,-17 | 9216 | F16 | 94.80% | 88.38% | 0.592517 | 94.4 |
| `minimax_h3_32b_pk_ridge_4layer_gemma4_12b.safetensors` | google/gemma-4-12B-it | 4 -2,-6,-12,-18 | 15360 | F16 | 93.42% | 82.82% | 0.481013 | 157.3 |
| `minimax_h3_32b_pk_ridge_qwen3.5_9b.safetensors` | Qwen/Qwen3.5-9B | 1 | 4096 | F32 | 93.05% | 86.71% | 0.990508 | 83.9 |
| `minimax_h3_32b_pk_ridge_qwen3.5_2b.safetensors` | Qwen/Qwen3.5-2B | 1 | 2048 | F32 | 92.57% | 86.49% | 0.991636 | 42.0 |
| `minimax_h3_32b_pk_ridge_qwen3.5_4b.safetensors` | Qwen/Qwen3.5-4B | 1 | 2560 | F32 | 91.82% | 84.68% | 0.990177 | 52.5 |
| `minimax_h3_32b_pk_ridge_qwen3.5_0.8b.safetensors` | Qwen/Qwen3.5-0.8B | 1 | 1024 | F32 | 91.11% | 84.44% | 0.990125 | 21.0 |
| `minimax_h3_32b_pk_ridge_qwen3.8_27b.safetensors` | Qwen/Qwen3.8-27B | 1 | 5120 | F32 | 89.94% | 80.00% | 0.984599 | 104.9 |
| `minimax_h3_32b_pk_qwen3.8_27b.safetensors` | Qwen/Qwen3.8-27B | 1 | 5120 | F32 | 88.12% | 81.98% | 0.033831 | 104.9 |
| `minimax_h3_32b_pk_ridge_gemma4_31b_layer-2.safetensors` | google/gemma-4-31B-it | 1 | 5376 | F32 | 75.83% | 29.27% | 0.857858 | 110.1 |
| `minimax_h3_32b_pk_ridge_gemma4_31b.safetensors` | google/gemma-4-31B-it | 1 | 5376 | F32 | 72.00% | 14.13% | 0.819492 | 110.1 |
| `minimax_h3_32b_pk_ridge_gemma4_12b_layer-2.safetensors` | google/gemma-4-12B-it | 1 | 3840 | F32 | 71.61% | 21.41% | 0.549024 | 78.7 |
| `minimax_h3_32b_pk_ridge_gemma4_12b.safetensors` | google/gemma-4-12B-it | 1 | 3840 | F32 | 71.12% | 19.08% | 0.571157 | 78.7 |
| `minimax_h3_32b_pk_ridge_gemma4_e4b_layer-2.safetensors` | google/gemma-4-E4B-it | 1 | 2560 | F32 | 70.79% | 10.37% | 0.787439 | 52.5 |
| `minimax_h3_32b_pk_ridge_gemma4_e4b.safetensors` | google/gemma-4-E4B-it | 1 | 2560 | F32 | 69.81% | 6.90% | 0.79725 | 52.5 |
| `minimax_h3_32b_pk_ridge_gemma4_e2b_layer-2.safetensors` | google/gemma-4-E2B-it | 1 | 1536 | F32 | 69.46% | 7.47% | 0.762239 | 31.5 |
| `minimax_h3_32b_pk_ridge_gemma4_e2b.safetensors` | google/gemma-4-E2B-it | 1 | 1536 | F32 | 65.19% | -6.32% | 0.67499 | 31.5 |

## Reading the numbers

- **cos mean** is the agreement between the adapted conditioning and the native
  32B encoder on held-out prompts. It is NOT a guarantee about your video.
- **p10** is the 10th percentile: the worst tenth of prompts do noticeably worse.
  A high mean with a low p10 means some prompts will drift.
- **R2** is fit quality; a high mean with low R2 suggests a scale mismatch.
- Single-layer keys (`*_ridge_*`) are same-family (Qwen -> Qwen) and cheap. The
  `4layer` keys concatenate four donor layers to cross architecture families.

## Donor encoders (NOT downloaded here)

The repo also hosts full single-file encoders under `text_encoders/`:
`gemma4_31b_it_{bf16,int8_convrot,w4a8,nvfp4}.safetensors` = 62.6 / 31.9 / 19.1 /
19.1 GB. They are catalogued, not acquired: this box has 72 GB free and 8 GB VRAM.
Any donor can be fetched on demand from the same repo path.

## Tooling in this lab

| file | purpose |
|---|---|
| `tooling/platos_key_core.py` | reference implementation of fit/apply (port THIS to C11) |
| `tooling/calibrate_platos_key.py` | make your own key from any donor/target pair |
| `tooling/nodes.py` | ComfyUI nodes, incl. the exact token/RMSNorm/<bos> parity rules |
| `tests/test_platos_key.py` | the reference unit tests to port alongside the math |

## C11 port notes

- Projection is one GEMM per token: `[T, d_donor] @ [d_donor, 5120]`, F32.
- Subtract `donor_mean` before, multiply by `scale`, add `target_mean` after.
- Gate: C11 vs this Python reference on identical donor hidden states must be
  cos >= 0.999999 (it is a linear map on the same input, so exactness is achievable).
