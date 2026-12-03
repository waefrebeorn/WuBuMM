# Shader provenance ledger (generated from a real regen run)

Every row comes from `build/_regen_run.log`, not from memory. The rule the tool now enforces:
a module may only be recompiled by a recipe that reproduces the committed bytes exactly.
Anything else is drift and is left alone.

Regenerated and adopted: **4**. Drifted and skipped: **34**.

| module | spv | bytes | status | note |
|---|---|---|---|---|
| `clamp` | 1.5 | 1608 | reproducible | byte-identical at 1.5, adopted |
| `final_layer` | 1.5 | 5632 | reproducible | byte-identical at 1.5, adopted |
| `final_layer2` | 1.5 | 4092 | reproducible | byte-identical at 1.5, adopted |
| `readback` | 1.5 | 1340 | reproducible | byte-identical at 1.5, adopted |
| `adaln_modulate` | 1.0 | 4296 | DRIFTED | no recipe reproduces the committed module (source drift) | sources: .slang |
| `gemm_fp16_tc` | 1.3 | 4756 | DRIFTED | no recipe reproduces the committed module (source drift) | sources: .slang |
| `gemm_i8_raw` | 1.0 | 3748 | DRIFTED | no recipe reproduces the committed module (source drift) | sources: .slang |
| `gemm_i8_tiled` | 1.3 | 5688 | DRIFTED | no recipe reproduces the committed module (source drift) | sources: .slang |
| `gemm_tiled_f16` | 1.5 | 8848 | DRIFTED | no recipe reproduces the committed module (source drift) | sources: .slang |
| `gemm_tiled_v10` | 1.5 | 9428 | DRIFTED | no recipe reproduces the committed module (source drift) | sources: .slang |
| `gemm_tiled_v11` | 1.5 | 19368 | DRIFTED | no recipe reproduces the committed module (source drift) | sources: .slang |
| `gemm_tiled_v7` | 1.5 | 8864 | DRIFTED | no recipe reproduces the committed module (source drift) | sources: .slang |
| `gemm_tiled_v8` | 1.5 | 9532 | DRIFTED | no recipe reproduces the committed module (source drift) | sources: .slang |
| `gemm_tiled_v9` | 1.5 | 9348 | DRIFTED | no recipe reproduces the committed module (source drift) | sources: .slang |
| `h3_attention_v3` | 1.3 | 6052 | DRIFTED | no recipe reproduces the committed module (source drift) | sources: .slang |
| `h3_attention_v4` | 1.3 | 6152 | DRIFTED | no recipe reproduces the committed module (source drift) | sources: .slang |
| `h3_attention_v5` | 1.3 | 5988 | DRIFTED | no recipe reproduces the committed module (source drift) | sources: .slang |
| `h3_attention_v6` | 1.3 | 6132 | DRIFTED | no recipe reproduces the committed module (source drift) | sources: .slang |
| `h3_cast_f16` | 1.5 | 1364 | DRIFTED | no recipe reproduces the committed module (source drift) | sources: .slang |
| `h3_qknorm_rope` | 1.3 | 4884 | DRIFTED | no recipe reproduces the committed module (source drift) | sources: .slang |
| `h3_qknorm_rope_v2` | 1.3 | 3772 | DRIFTED | no recipe reproduces the committed module (source drift) | sources: .slang |
| `h3_qknorm_rope_v6` | 1.3 | 3784 | DRIFTED | no recipe reproduces the committed module (source drift) | sources: .slang |
| `h3_rmsnorm3` | 1.5 | 2668 | DRIFTED | no recipe reproduces the committed module (source drift) | sources: .slang |
| `h3_rmsnorm3_v2` | 1.5 | 2668 | DRIFTED | no recipe reproduces the committed module (source drift) | NO SOURCE |
| `h3_scale_residual` | 1.5 | 1644 | DRIFTED | no recipe reproduces the committed module (source drift) | sources: .slang |
| `h3_sla_attention` | 1.5 | 8932 | DRIFTED | no recipe reproduces the committed module (source drift) | sources: .slang |
| `h3_test` | 1.5 | 1044 | DRIFTED | no recipe reproduces the committed module (source drift) | sources: .slang |
| `h3_test2` | 1.5 | 1232 | DRIFTED | no recipe reproduces the committed module (source drift) | sources: .slang |
| `h3_test3` | 1.5 | 1308 | DRIFTED | no recipe reproduces the committed module (source drift) | sources: .slang |
| `h3_vae_attention` | 1.3 | 7336 | DRIFTED | no recipe reproduces the committed module (source drift) | sources: .slang |
| `h3_vae_attention_gpu` | 1.5 | 6224 | DRIFTED | no recipe reproduces the committed module (source drift) | sources: .slang |
| `h3_vae_qkv_post` | 1.5 | 5152 | DRIFTED | no recipe reproduces the committed module (source drift) | sources: .slang |
| `h3_vae_repack` | 1.5 | 2244 | DRIFTED | no recipe reproduces the committed module (source drift) | sources: .slang |
| `h3_vae_softmax_rows` | 1.5 | 4708 | DRIFTED | no recipe reproduces the committed module (source drift) | sources: .slang |
| `h3_vae_transpose_k` | 1.5 | 1688 | DRIFTED | no recipe reproduces the committed module (source drift) | sources: .slang |
| `qwen3_gqa_attention` | 1.5 | 7432 | DRIFTED | no recipe reproduces the committed module (source drift) | sources: .slang |
| `qwen3_rope` | 1.5 | 3144 | DRIFTED | no recipe reproduces the committed module (source drift) | sources: .slang |
| `rmsnorm_generic` | 1.0 | 3872 | DRIFTED | no recipe reproduces the committed module (source drift) | sources: .comp |

## Proof of drift for rmsnorm_generic (worked example)

Compiling the current `src/vulkan/rmsnorm_generic.comp` with `glslangValidator -V --target-env vulkan1.0`
yields 275 instructions / 4176 bytes. The committed module has **253 instructions / 3872 bytes** and its
name table starts at `%16 "rms"` — there is **no `eps`** variable in it at all, while the current source
declares `eps` first. The shader gained a parameter after that module was built.

Consequence: it must NOT be recompiled. Adding an epsilon input changes the arithmetic, so the md5 gates
would move and the change would be rejected — correctly. The committed module is pinned to a source
revision that is no longer in the tree, and that is what 'source drift' means here: not a toolchain quirk,
a stale artifact.

## What to do about the drifted modules

1. Do not 'fix' them by recompiling. The gate will move, and the move is real.
2. If the module must be rebuilt, recover the source revision it came from first, or accept a deliberate,
   measured gate change with both md5s recorded and reviewed.
3. Any new module must ship with its source AND a recipe that reproduces it, or it will land in this table.
