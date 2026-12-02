# The shader headers are not 1:1 with the .spv stems - read before regenerating

Validation reported 5 modules whose SPIR-V version is below the 1.3 that their features require:

    SPV_KHR_vulkan_memory_model extension requires SPIR-V version 1.3 or later      (4 shaders)
    1st operand of Capability: operand GroupNonUniform(61) requires SPIR-V 1.3      (1 shader)

Seven `.spv` files sit at SPIR-V 1.0 (`adaln_modulate, clamp, final_layer, final_layer2, gemm_i8_raw,
readback, rmsnorm_generic`) against 10 at 1.3 and 21 at 1.5, so the fix is a recompile - and because the
**embedded `*_shader.h` is the build input**, the header must be regenerated too, not just the `.spv`.

## Getting slangc to emit 1.5

Two wrong invocations first:

    slangc -target-env vulkan1.2 ...   # error[E00017]: unknown command-line option '-target-env'
    slangc -target spirv -profile spirv_1_5 ...   # error[E57004]: SPIR-V output contains no exported symbols

The working form - the SPIR-V version comes from the **profile**, and Slang needs an explicit entry and stage:

    slangc -target spirv -profile spirv_1_5 -entry main -stage compute -o <out.spv> <in.slang>

Confirmed by reading back the header word: `SPIR-V 1 5`.

## Why the blanket regeneration cannot work

A `.spv` stem does **not** imply a header of the same name. Checking what the engine actually references:

    adaln_modulate  -> header adaln_modulate_shader    engine adaln_modulate_shader     match
    clamp           -> no such header                  engine clamp_shader              MISMATCH
    final_layer     -> no such header                  engine final_layer2_shader       MISMATCH
    final_layer2    -> no such header                  engine final_layer2_shader       MISMATCH
    gemm_i8_raw     -> header gemm_i8_raw_shader       engine gemm_i8_raw_shader        match
    readback        -> no such header                  engine readback_shader           MISMATCH
    rmsnorm_generic -> no such header                  engine rmsnorm_generic_shader    MISMATCH

Four of the seven arrays are defined in a differently-named header (and `final_layer`/`final_layer2` both feed
`final_layer2_shader`). Generating `{stem}_shader.h` for each therefore creates new files whose symbols collide
with the existing definitions, and the build fails.

**The correct approach is to rewrite the existing array in place**: find `static const uint32_t <name>_shader[]`
across `src/vulkan/*.h`, and replace only the body of the array that already exists, never creating a file.

## Safety net that did work

`tools/regen_old_spirv.py` backs up every header it touches, rebuilds, and runs both md5 gates
(`H3_NBLOCKS=1 -> c02f3faf5215050ccc4798251b3d8cd4`, `H3_NBLOCKS=3 -> a2f7fd129f165975995d1b5f907e9b4e`).
On any failure it restores every header and rebuilds. It fired correctly: all 7 recompiled to 1.5, the build
failed on the symbol collision, and the tree came back green with the md5 exact.

Note it restores headers but the `.spv` files stay recompiled - restore those with `git checkout -- src/vulkan/*.spv`
before committing, because the build reads the headers and the two would otherwise silently disagree.
