# Build generators are C11 now, not Python

## Why

A Python generator silently declined to do its job three times in one session. `tools/regen_old_spirv.py`
decided whether `build_tiled.bat` succeeded by grepping stdout for the string "BUILD OK", and never checked
`returncode`. When the capture came back empty it read that as failure and rolled back all seven headers -
"ROLLED BACK all headers (reason code 1)" - while writing a 0-byte build log that nobody could diff. The
compiler was never the thing being tested; a string was.

That is the general failure mode: a generator that reports on itself in a language with no types, no exit
code contract and no compile-time check of what it is actually calling.

## Ported: tools/spv2h.py -> tools/spv2h.c (C11)

The SPIR-V-to-header generator is the one the build actually needs. `tools/spv2h.c` (built by
`tools/build_spv2h.bat` into `build/spv2h.exe`, `/O2 /std:c11 /W3`) reproduces it exactly.

### Parity: 7/7 headers byte-identical

Regenerated from the committed `.spv` files into a copy of each committed header and compared with `cmp`:

    clamp             BYTE-IDENTICAL
    adaln_modulate    BYTE-IDENTICAL
    final_layer       BYTE-IDENTICAL
    final_layer2      BYTE-IDENTICAL
    readback          BYTE-IDENTICAL
    rmsnorm_generic   BYTE-IDENTICAL
    gemm_i8_raw       BYTE-IDENTICAL

`tools/spv2h.py` is deleted. Nothing imported it; only docs referenced it.

## The four format rules that had to be discovered, not assumed

The repo has two header shapes and four invisible conventions. Each one was found by diffing against the
committed file, and each one turns a no-op regeneration into a spurious diff if it is guessed wrong:

1. **Two shapes.** `static const uint32_t <n>_shader[]` (word form) and
   `static const unsigned char <n>_shader_data[]` (byte form). They are not interchangeable; the tool
   rewrites a header in whichever shape it already has, detected by looking for `_shader_data[`.
2. **Byte form is one single line.** All 1600 bytes on one physical line, not wrapped at 16 or 76 columns.
3. **Word form keeps a trailing comma after the final word**; byte form does **not** keep a trailing
   separator after the final byte. Opposite conventions in the same directory.
4. **The provenance comment is preserved, never invented.** `clamp_shader.h` says "from clamp.comp" (the
   source shader, not the .spv), while `final_layer2_shader.h` has **no comment at all**. Emitting a fresh
   comment shifts every subsequent line and diffs the file.

The size literal is a byte count in both shapes, matching what the committed headers do, not `sizeof()`.

## Two bugs this caught in its own author

- The first draft read the existing header's first line **after** `fopen(path, "wb")` had already truncated
  it, so preservation always fell through to the synthesised comment. Caught by the diff, not by review.
- The first draft appended `, ` after the last byte, because "each byte followed by ', '" is what the head of
  the file shows. The tail shows otherwise.

## Next

`tools/regen_old_spirv.py` - the pipeline runner (compile via slangc, rebuild, md5-gate, roll back) - is
still Python and still the one with the `returncode` bug. It is the next port.
