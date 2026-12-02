# The 1-second benchmark was outside the model's supported range

From the official model card (huggingface.co/MiniMaxAI/MiniMax-H3/raw/main/README.md):

    Output frame rate   24 FPS
    Output duration     4-15 seconds
    Videos              each clip must be 2-15 seconds long; total duration <= 15 seconds

**So the 22-frame clip this engine has been benchmarking is 0.92 s at 24 FPS - below the model's 4 s minimum.**
Every timing and every latent this session has measured was taken at a duration the model was not trained to
produce. The measurements are still valid as *engine* measurements (same bytes in, same bytes out), but they are
not a valid sample of the model's behaviour, and any claim about output quality at 1 s is meaningless.

## The lattice, and the correct 10-second build

The engine asserts `LATENT_T must be 5k+2`, and frames = 3T + 1:

| T | frames | seconds @24fps | valid |
|---|---|---|---|
| 7 | 22 | 0.92 | **below the 4 s minimum** |
| 32 | 97 | 4.04 | the shortest valid clip |
| 77 | 232 | 9.67 | valid |
| **82** | **247** | **10.29** | **the 10-second target** |

So the build is `build_tiled.bat 82 16 28 _t82`, and 10.29 s is the closest lattice point at or above 10 s.
T=80 is rejected by the assert (5k+2 excludes it), which is why the first attempt failed with
`#error: "LATENT_T must be 5k+2 (2,7,12,17,22,27,32,37,...)"` - a constraint the build enforces, not a bug.

## What the longer clip changes

Tokens scale with T: M = 112*T + 74 audio + 51 text. At T=7 that is 909; at T=82 it is **9,309** - 10.2x the
tokens. So a 10-second clip is ~10x the attention work and ~10x the transient buffer footprint, while the weight
streaming per block is unchanged. That means the balance of the step shifts decisively toward compute, and the
weight-loading optimisation that dominated this session becomes a minority term at 10 s.

That also reframes every optimisation: at 1 s the step was 79% weight loading; at 10 s the same weights are
loaded once per denoise step regardless, so the fixed cost stays ~18 s while the compute term grows 10x. The
10-second clip is therefore both the honest benchmark and the one where the GEMM issue rate (currently 4.06
TFLOP/s against a measured 7.72 on the f16 path) becomes the thing that matters.
