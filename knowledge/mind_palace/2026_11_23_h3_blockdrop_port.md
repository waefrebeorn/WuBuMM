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
- ✅ ROOT CAUSE of garbage AdaLN / unstable dumps: `blocks.N.adaln_proj.linear.weight`
  and `.bias` are **F16** in the pruned base safetensors (verified from header),
  but `load_block_weights()` read them with `wubumm_st_get_f32_direct()` — raw
  F16 bytes interpreted as F32. Switched both to `wubumm_st_get_f16_as_f32()`.
  After the fix, seeded AdaLN params are sane (0.231, 0.261, -0.902, ...)
  instead of zeros/huge garbage.
- ✅ `tools/check_h3_determinism.sh`: two identical `H3_SEED=42 H3_NBLOCKS=1`
  runs now produce byte-identical dumps (`H3_DETERMINISM: PASS`).
- ✅ 1-block drop gate: `H3_SEED=42 H3_NBLOCKS=1` with and without
  `H3_DROP_BLOCKS=6,7,8,9,10,11,13,15` produces byte-identical dumps
  (`DROP_1BLOCK_BYTE_IDENTICAL`), proving the logical→physical map leaves
  block 0 untouched and the skip list is reaching the real loader.
- 🟡 NOT yet proven: full 42-block trajectory equivalence to the upstream
  H3-Tiny reference; no H3-Tiny weights were downloaded (license excludes USA).

## Next gate
Run the full 42-block native trajectory against the existing real-weight
ComfyUI reference at the same seed/resolution and compare a visual artifact.
No H3-Tiny weights were downloaded; only Apache-2.0 research code was used.
