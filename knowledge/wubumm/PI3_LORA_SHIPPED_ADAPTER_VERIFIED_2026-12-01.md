# The LoRA applier against a shipped adapter — verified 2026-12-01

`pi3_apply_lora()` had only ever run against synthetic tensors and the reduced-geometry Sol head. The recipe's own
status line said so: "the C loader applies LoRA deltas with an adapter-derived rank, but has not yet been run against a
shipped adapter." It has now.

## What the shipped adapter actually is

`D:/models/h3_adapters/pi_h3_4step_adapter/diffusion_pytorch_model.safetensors` — 481 MB, **357 F16 tensors**, header
metadata `{"image":{"mode":"grid","type":"DX"},"audio":{"mode":"grid","type":"DX"}}`.

- 350 tensors under `transformer_blocks.*` (50 blocks), plus `norm_out` (3), `proj_out` (2), `audio_proj_out` (2).
- **150 LoRA pairs, rank 64**, suffixes `attn.to_out.0`, `ff.net.0.proj`, `ff.net.2`, plus 51 `adaln_proj.linear` /
  `norm_out.linear` full replacements.
- **No dense block**: every block in this file carries LoRA, so the "block ships full weights, applier must decline"
  branch is unreachable here. It is reported by the reference as `dense_block -1` rather than silently skipped.
- This is *not* the 3.81 GB (INT8) / 2.19 GB (F16) weight set the recipe predicted. It is the adapter only.

## The gate

`src/h3vk2_pi3_parity.c <adapter> <case_dir>`, cases produced by `tools/pi3_lora_ref.py` from the same file.

Nothing in the gate chooses the block, the suffix, the rank, or the expected values: the reference writes the canonical
name, the adapter key it read, the geometry and the full-matrix aggregates into `meta.txt`. Three cases are discovered
from the file itself (first block carrying each suffix), so a different adapter produces different cases.

Two comparisons per case, because either alone can pass for the wrong reason:

1. 64 output rows spread over `[0, out_dim)`, elementwise.
2. `sum`, `sum-of-squares` and `max_abs` over **every** element in float64 — a transposed `B` or a row-indexing bug can
   survive a lucky row, it cannot survive these.

Plus: `pi3_key("blocks.0.attn.out_proj.lora_A.weight")` must resolve to the exact adapter key the reference read, i.e.
the alias table is checked against a real file rather than against itself.

## Result

```
blocks.0.attn.out_proj   rows rel_L2 0.000e+00 cos 1.000000000 max_abs 0.000e+00
blocks.0.attn.out_proj   full  sum rel 1.566e-10  sumsq rel 4.011e-11  max_abs rel 1.114e-11
blocks.0.mlp.fc1         rows rel_L2 0.000e+00 cos 1.000000000 max_abs 0.000e+00
blocks.0.mlp.fc1         full  sum rel 3.138e-11  sumsq rel 2.959e-11  max_abs rel 6.219e-12
blocks.0.mlp.fc2         rows rel_L2 0.000e+00 cos 1.000000000 max_abs 0.000e+00
blocks.0.mlp.fc2         full  sum rel 8.979e-11  sumsq rel 4.779e-10  max_abs rel 2.463e-10
25 checks, 0 failed
```

Sampled rows are **bit-identical** to numpy; the aggregates differ only by float64 summation order.

Mutation: drop the last rank column (`r < rank - 1`) → `rel_L2 9.865e-02`, `cos 0.995134643`, sumsq off by 2.2e-2. The
gate fails loudly, so the numbers above mean something.

## Two build facts this exposed

- `src/wubumm_safetensors.c` used `PrefetchVirtualMemory` and `WIN32_MEMORY_RANGE_ENTRY` and only compiled because the
  release build passes `/D_WIN32_WINNT`. Any other translation unit (this gate, a test, a fresh checkout with plain
  gcc) failed on an undeclared type. The unit now defines `_WIN32_WINNT 0x0602` itself, **before** the project header,
  because that header includes `<windows.h>` and a later redefinition changes nothing.
- The parity gate builds with plain gcc, no rsp file: `gcc -std=c11 -O2 -mavx2 -mf16c -Isrc src/h3vk2_pi3_parity.c
  src/h3vk2_pi3.c src/wubumm_safetensors.c -lm`.

## Inputs gathered 2026-12-01 for the next levers

- **WuBuTiling** (`github.com/waefrebeorn/WuBuTiling`, cloned at `~/code/WuBuTiling` @ `5766798`): GEMM tile-grid
  traversal order as a tuning parameter (row-major vs Z-order quadtree walk), plus a measurement protocol that is worth
  copying wholesale — pin to physical cores after checking topology (unpinned 1024³ spread 63 %, pinned 3 %), interleave
  A/B inside one window, gate before the stopwatch, and never quote a timing from a kernel that has not passed its
  value gate. Its 6×16 kernel "looked 15 % faster and was wrong" — high-half stores aliased the low half.
- **ComfyUI Video Builder** (X post by @lufei1997hb, 2026-12-01): a 2-day cinematic H3 MV; open-sourced builder with
  multi-scene storyboard + character consistency, H3 / LTX 2.3, audio timeline with lipsync, **two-stage generation with
  a 2K upscale pass at 4 steps**, MCP support. Measured: H3 image 8 steps, video 25 steps, upscale 4 steps, output 2K.
  The lesson for WuBuMM is structural, not numeric: the pipeline that ships is base-pass → 4-step 2K refine, with an
  audio timeline that drives lipsync — and the WuBuMM equivalents of those stages do not exist yet.
