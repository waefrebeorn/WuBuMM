# Sol3 + the six H3 leads (2026-11-25): what was taken, what was rejected

## The leads

| # | Source | Artifact | Verdict |
|---|---|---|---|
| 1 | @SD_Tutorial | Kijai `minimax_h3_mt_video_vae_int8_convrot` (2.81 GB) + `H3-MT-VAE` | open: our VAE loader has no int8/ConvRot path |
| 2 | @AdinaYakup | `lovartai/MTVEdit-H3` multi-round editing LoRA (+ H3-MT-VAE) | open: needs a multi-round runner |
| 3 | @sep_is_heim | `lightx2v/Minimax-H3-Turbo-Fusion` 4/8-step fused LoRA | open: merge tool ready, ref2va base required |
| 4 | @wildmindai | `Alissonerdx/Qwen3.5-9B-Minimax-H3` conditioning encoder | open: 9B encoder + 4096->5120 projection at tap 20 |
| 5 | @wildmindai | Sol3, arXiv:2611.32562, Apache-2.0 | **ported, verified, parked** (see below) |
| 6 | @ShahzaibAzhar08 x2 | TrendPlay video posts, no text | no payload (media-only via the syndication API) |

## Sol3: ported and measured

Port: `src/wubumm_sol3.c` / `.h` (C11, opaque handle, native `[token][head][dim]`),
reference `tools/sol3_ref.py`, gate `tools/sol3_oracle.c`,
frontier sweep `tools/sol3_frontier.py`. Upstream reference cloned to
`reference/sol3` (Apache-2.0).

Algorithm as implemented (matches the upstream Triton kernels exactly):
pool K/V per 64-token block (KC = bf16-rounded mean K, VS = sum V,
C = log2(n * rms_v)), per-head moments of KC and C, pooled query per block,
then for each (query block, key block) pair: exact if
`proxy > mu + b1*sd` or within one block of the diagonal or in the sink prefix;
pure if `proxy + C < mu + mc + b2*sd2`; otherwise mixed, where tokens with
`a > am + b3*sqrt(av)` are computed exactly and the rest keep the block token.

### Verification ladder

1. **C11 vs upstream Triton operator, same Q/K/V**: `cos 0.9999992` (PASS at the
   0.999 bar). Routing decisions identical on 12,599 of 12,600
   (query-block, key-block) pairs; the one difference is a token-selection
   boundary in one head, 11 vs 10 tokens.
2. **C11 vs the numpy reference**: `cos 0.9999992`, sparsity statistics identical
   (38.3% exact, 24.2% pure, 37.5% mixed, 15.9% of mixed tokens exact).
3. **Quality vs dense fp32 attention** on real block-0 data (T=944, H=56,
   D=128): fails the 0.999 bar at every useful sparsity.

### Fidelity/sparsity frontier (real block, cos vs dense, "work" = share of
token-level dot products kept)

| b1 | b2 | b3 | cos | work |
|---|---|---|---|---|
| 2.0 | 0.0 | 1.0 (upstream default) | 0.9575 | 45% |
| 1.5 | -2.0 | 1.0 | 0.9775 | 56% |
| 1.0 | 0.0 | 0.0 | **0.9905** | **68%** |
| 0.5 | -2.0 | 1.0 | 0.9940 | 73% |
| 0.0 | -2.0 | 1.0 | 0.9967 | 80% |

Best config above 0.99 keeps 68% of the work. At 944 tokens the sequence is only
15 blocks long, so the block-level approximation has little to discard; the
paper's numbers are for 124-frame 1344x768 runs where the block count is orders
of magnitude larger.

**Decision: parked, not shipped.** It cannot meet the 0.999 standard here, and
after the tiled attention kernel landed, attention is no longer the bottleneck
(3557 ms -> 16 ms), so there is nothing for it to win at this resolution.
Revisit when the engine runs long sequences (T >= ~8k), where sparsity is real;
the C11 module is ready and already 1:1 with the reference.

## LoRA tooling (for leads 2 and 3)

`tools/merge_lora.py`: folds `lora_A/lora_B` (diffusers/Comfy-Org) or
`lora_down/lora_up` (kohya/ComfyUI) adapters, with `alpha/rank` scaling, name
dialect mapping (DWD `<->` diffusers), prefix stripping, and dtype-preserving
writes (F16/BF16/F32). Verified on the real
`minimax_h3_fl2v_turbo_4step_v0.1_768p_sla` adapter (1865 MB, fused QKV at
rank 384): 208/208 modules mapped, merge error vs a float64 control
`max|err|/max|w| = 3.7e-08`.

Caveats to carry: that adapter is fl2v while MTVEdit and Turbo-Fusion are
ref2va; identical keys do not make a ref2va adapter valid on an fl2va run. The
engine's own loader (`pi3_apply_lora`) is hard-coded to rank 64 and
`lora_A/lora_B` on `out_proj/fc1/fc2` only, so anything else must be folded
offline with this tool until the runtime loader is generalised.

## License verdict (checked before acquiring anything)

`MiniMaxAI/MiniMax-H3` ships the **MiniMax H3 Community License**. Section 3:
"Applicable Territory" = worldwide **excluding** the Excluded Territories, and
Section 5 defines those as the **European Union, the United Kingdom, the Republic
of Korea and the United States of America**. Section IV.4: "You may not use,
reproduce, modify, distribute, or display the MiniMax H3 Works or any of their
Outputs or results outside the Applicable Territory."

HF metadata for the five leads:

| repo | license tag | status |
|---|---|---|
| `Kijai/MiniMax-H3-experimental` (mt_video_vae_int8_convrot) | none | H3 derivative -> excluded territory |
| `lovartai/MTVEdit-H3` | other (H3 Community License, stated on card) | excluded territory |
| `lovartai/H3-VAE-MT` | other | excluded territory |
| `lightx2v/Minimax-H3-Turbo-Fusion` | other | excluded territory |
| `Alissonerdx/Qwen3.5-9B-Minimax-H3` | **apache-2.0** | not blocked |

Consequence: the VAE, the multi-turn editing LoRA, H3-MT-VAE and the Turbo
Fusion adapter were **not downloaded**. Code/technique study is unaffected;
Sol3 (Apache-2.0) and the Qwen3.5-9B encoder (Apache-2.0) are the only two
artifacts from this batch that can be acquired here. The license text is saved
at `build/h3_license.txt`; this is a recorded legal flag, not an engineering
conclusion.

## FFN is now the block's biggest stage (measured split, 1 block)

| op | ms | GFLOP | TFLOPS |
|---|---|---|---|
| gate + up GEMM (2x 5376->14336) | 146.5 | 290.8 | 1.99 |
| SwiGLU | 0.6 | - | - |
| down GEMM (14336->5376) | 74.1 | 145.4 | 1.96 |
| gated residual | 0.6 | - | - |

The qkv GEMM on the same block runs at ~5.9 TFLOPS with the same shader 33 and
the same M=944, so the FFN shapes are losing ~2x efficiency somewhere in the
dispatch/tiling (unresolved). That is the next real target: 221 ms of the
523 ms block.
