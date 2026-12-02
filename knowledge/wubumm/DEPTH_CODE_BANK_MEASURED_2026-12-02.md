# The depth-code bank is real: 50 distinct AdaLN projections already in the checkpoint

The loop-conditioning loop (LOOPSTUDENT_2) claimed H3's per-block `adaln_proj` could condition a looped
block per iteration without any training. Measured directly against the checkpoint header and tensors:

    blocks.{0..49}.adaln_proj.linear.weight   [96768, 8]   F16   each 1.55 MB
    blocks.{0..49}.adaln_proj.linear.bias     [96768]      F16
    adaln_t_table                             [1025, 8]    F16

Bank, all 50 blocks stacked and flattened: **147.7 MB f32 / 73.9 MB f16**.

Pairwise cosine over the 50 depth codes:

| pair class | mean cos | min | max |
|---|---|---|---|
| any off-diagonal pair | 0.1398 | -0.1956 | 0.4839 |
| adjacent depths (i, i+1) | **0.3226** | 0.1287 | 0.4839 |
| random pair | 0.1377 | - | - |
| nearest neighbour | 0.3351 | 0.1287 | - |

Two facts follow, both load-bearing:

1. **All 50 depths are distinct** - the maximum off-diagonal cosine is 0.484, nowhere near a duplicate. So
   the checkpoint does not contain repeated depths that a merge could collapse, which independently
   corroborates the 0.0 percent block-cache hit rate and the "no weight tying" statement.
2. **Adjacent depths are 2.3x more similar than random** (0.3226 vs 0.1377). The merging research argued
   adjacency is the WORST prior for similarity - that is true for full attention and FFN tensors, and false
   for the modulation tensor, which varies smoothly with depth.

## Why this is the cheapest version of the looping idea

A looped block does not have to guess which depth it is standing in for, and it does not need a trained
per-loop LoRA. It can be handed **the teacher's own depth code for that depth**, from a 74 MB f16 table
that is already in the checkpoint:

- per-loop LoRA (LOOPSTUDENT_2 estimate): 320 MB, and LOOPSTUDENT_5 measured that folding 48 positions on
  one block would need 37 GB, forcing fold-on-switch at 74 GB/step (120-165 ms, 0.3-0.7%)
- per-depth AdaLN code: **74 MB resident, zero traffic, zero training**, and it is exactly what the teacher
  used at that depth

Residual scaling that the loop literature says is mandatory (1/N, Loop-muP) folds into `out_proj` and `fc2`
at load, costing nothing at runtime, and the `gate_msa` / `gate_mlp` slots already exist and are already
bound - `adaln_h3.slang` marks them "unused for now" while the CPU path applies them.

## Consequence, stated as a testable experiment

Loop a small number of REAL blocks (selected, not averaged - averaging is documented to be no better than
pruning) and index the 50-entry depth-code bank by loop position:

- B=4 blocks = 1.54 GB INT8 / 3.08 GB f16, plus 74 MB codes, plus ~1.49 GB non-block tensors = fits 8 GB
- B=6 = 2.31 / 4.62 GB, borderline with activations (LOOPSTUDENT_1 puts 6 blocks at 6.11 GB total)
- B=8 does NOT fit (7.65 GB total by the same arithmetic) - the "up to 8" in the earlier plan was wrong

This is a pure inference experiment: no training, no merge, no distillation. It either reconstructs the
teacher's latent within the gate or it does not, and the answer is one run away.
