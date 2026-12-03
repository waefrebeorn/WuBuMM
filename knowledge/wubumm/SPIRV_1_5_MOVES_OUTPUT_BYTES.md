# SPIR-V 1.5 builds fine and still cannot be adopted: it moves the output bytes

## What the C11 pipeline established in one run

The five validation messages demanding SPIR-V >= 1.3 were assumed to be fixable by raising the
target. The recompile tool (`tools/regen_spirv.c`) now measures the whole chain instead:

    recompiling 7 module(s) at vulkan1.2
      adaln_modulate ... rmsnorm_generic -> SPIR-V 1.5, header regenerated
      build rc=0 ok                      <- the 1.5 headers DO build
      gate H3_NBLOCKS=1  md5=227971b75cbc70c5a9fa15bf2f737f96
                         want=c02f3faf5215050ccc4798251b3d8cd4  *** MOVED ***
      ROLLED BACK all headers (reason code 2)

Two facts, both new:

1. **SPIR-V 1.5 compiles and links.** The earlier "build ok=False" was never a 1.5 problem; it was
   the Python gate reading an empty stdout capture.
2. **SPIR-V 1.5 changes the numerics.** The gate moved from c02f3faf... to 227971b7..., so the
   change is rejected. This engine is byte-faithful or it is wrong; there is no version to adopt
   that alters a single output byte.

So the validation errors stay for now, and the knowledge is that paying them costs fidelity. Any
future attempt must show c02f3faf... again, which this tool now enforces automatically.

## The rollback hole inherited from Python

The Python rollback restored `*_shader.h` and nothing else. The `.spv` files therefore stayed at
the recompiled version while their headers went back, which is exactly the header/`*.spv` skew that
makes the next run see "no modules below 1.3" and quietly skip work. It was observed live: after
the first rejected run only **6** of 7 modules were listed, because `adaln_modulate.spv` had
already been left at 1.5.

The C11 tool backs up and restores **both** the header and the `.spv`. Verified by a `--dry` run
that recompiles all 7, regenerates all 7 headers, then rolls back: `git status --porcelain
src/vulkan/` reports **0 modified files**.

## Two cmd.exe quoting traps, both found by running it

1. A `_popen` command line that **begins with a quote** has its outer quote pair stripped by
   `cmd /c`, producing "The system cannot find the path specified" - which reads like a missing
   binary. Paths here contain no spaces, so commands are built unquoted, with a startup check that
   fails loudly if any tool path ever gains a space.
2. A leading token containing **forward slashes** is read as "program /switch". `build/spv2h.exe`
   became "run `build` with `/spv2h.exe`" and failed with "'build' is not recognized". Executables
   are now invoked with backslashes; **arguments keep forward slashes** (slangc and spv2h accept
   them, and they are not in command position).

## The Python header writer disagreed with the tree

`regen_old_spirv.py:48` writes 12 bytes per line with a trailing comma and always emits
`// Auto-generated from <source>`. The committed headers do neither: byte form is one line with no
trailing separator, and `final_layer2_shader.h` has **no comment at all**. Every "successful"
Python run would therefore have rewritten 7 headers into a different shape - a silent diff on a
no-op. The C11 tool preserves whatever shape and comment are already there, verified 7/7
byte-identical.

## MD5 is implemented, not substituted

`src/wubu_md5.c` (RFC 1321, C11, no dependencies beyond string/stdio). The gate constants were
recorded against md5 before this module existed; re-hashing the artifacts with SHA-256 would mean
deriving the gates from the things they police. Verified with `tools/md5_selftest.exe`: the RFC
vectors, an exact 64-byte block, an 80-byte tail carry, and a 200 KB multi-chunk file/buffer
agreement - all against coreutils `md5sum` and Python `hashlib`.

One test constant in that selftest was initially wrong (80 x 'a'); the implementation was correct
and both independent references said so. The constant was fixed, not the algorithm.
