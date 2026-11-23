# H3-Tiny block-drop port into WuBuMM — status 2026-11-23

## What changed
- `h3_blockmap.h`: C11 parser `h3_build_block_map()` — physical block skip
  list -> contiguous logical block mapping, with drop[] flags and phys[] map.
- `h3vk2_safetensors_v2.c`: inner block loop now maps each logical block
  through `phys[]` before `load_block_weights()`. Env `H3_DROP_BLOCKS` accepts
  a comma list, e.g. the H3-Tiny reference plan `6,7,8,9,10,11,13,15`.
  `H3_NBLOCKS` now caps the *logical* count, so 1-block debug still works.
- `tools/test_h3_blockmap.c`: fast unit gate. PASS: identity 50, tiny plan 42,
  remaps (logical 6->physical 12, logical 12->physical 20), invalid ignored.

## Verification status (Devil's Advocate)
- ✅ Unit-level: `build/test_h3_blockmap.exe` PASS, rebuilt main tool OK.
- 🔴 Full-pipeline dump parity: attempted but BLOCKED by a pre-existing fault,
  not by this patch. Two identical no-drop seeded runs produced different
  outputs (cos -0.15, maxdiff 116). Log inspection shows AdaLN params wildly
  different between identical invocations (zeros vs ~1 vs huge garbage).
  Therefore block-drop output cannot be compared to a trustworthy baseline
  until that nondeterminism is root-caused. Do NOT claim block-drop parity.
- 🟡 Live log evidence: with `H3_DROP_BLOCKS=6,7,...,15 H3_NBLOCKS=1`, the tool
  printed "Using logical blocks: 0..0 (1 of 42 physical)" and "logical 1 ->
  physical 1"; the parser and mapping are reaching the real loader.

## Next gate
Root-cause the identical-seed nondeterminism in `h3vk2_safetensors_v2.c`
(AdaLN table / weight load / buffer state) using the standardized revolver or
stage dumps, then repeat the 1-block off/on byte comparison before any full
42-block visual run. No H3-Tiny weights were downloaded; only Apache-2.0
research code was used, because the MiniMax H3 model license excludes the USA.
