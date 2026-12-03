# SPIR-V 1.5 does NOT change the output bytes — the tool did

**Corrected 2026-12-03. This file replaces `SPIRV_1_5_MOVES_OUTPUT_BYTES.md`, which asserted the
opposite and was wrong.** The wrong conclusion is kept below, because the way it was reached is the
lesson.

## What was claimed, and why it was wrong

The claim: recompiling to SPIR-V 1.5 moved the md5 gate from `c02f3faf…` to `227971b7…`, therefore
adopting 1.5 costs numerical fidelity.

The truth: the tool compiled the **wrong source file**. Three modules carry a `.slang` next to a
committed module that was built from GLSL:

| module | sources present | committed module says | tool compiled |
|---|---|---|---|
| `adaln_modulate` | `.slang` | `OpSource GLSL 450` | slangc |
| `gemm_i8_raw` | `.slang` | `OpSource GLSL 450` | slangc |
| `readback` | `.slang` + `.comp` | `OpSource GLSL 450` | slangc |

`slangc` reaches GLSL-sourced SPIR-V through `-emit-spirv-via-glsl` (generate GLSL, run glslang),
which is why a `.slang` module can legitimately declare `OpSource GLSL 450`. Compiling through the
plain direct path — or compiling the other source — produces a **different shader**. A different
shader changes the output bytes, and the change looks exactly like a version regression.

The version was innocent. The bug was ours, introduced in the port, and it was reported as a
property of SPIR-V 1.5.

## Proof: the accepted run

With the tool required to reproduce the committed module byte-for-byte before recompiling:

```
recompiling 4 module(s) -> SPIR-V 1.5: clamp final_layer final_layer2 readback
34 SKIPPED: no recipe reproduces the committed module (source drift)
build rc=0
gate H3_NBLOCKS=1  md5=c02f3faf5215050ccc4798251b3d8cd4  want=c02f3faf…  OK
gate H3_NBLOCKS=3  md5=a2f7fd129f165975995d1b5f907e9b4e  want=a2f7fd12…  OK
ACCEPTED: SPIR-V recompiled, both md5 gates held
```

Both gates hold with those modules at SPIR-V 1.5. The 1.5 form differs from 1.0 only in ways that
cannot touch numerics: the legacy `BufferBlock`/`Uniform` storage class becomes
`Block`/`StorageBuffer`, and `OpEntryPoint` gains an interface list. Same memory, same arithmetic,
same bytes out.

## Rules this produced

1. **Never infer a module's source from the directory listing.** Determine the recipe by
   reproducing the committed module byte-for-byte. If no recipe reproduces it, skip it and say
   "source drift".
2. **Never substitute one source for another.** A `.slang` next to a `.comp` is not permission to
   compile the `.slang`.
3. **Back up and restore both** the `.spv` and its header. Restoring only headers leaves skew, and
   the next run then fails every reproduction check (observed: `clamp.spv` left at 1.5 against a 1.0
   commit, after which all 38 modules "failed to reproduce").
4. **Recover from interrupted runs** by restoring leftover `.bak` files before probing, because
   backups taken from an already-dirty tree propagate skew instead of removing it.
5. **Distrust a negative result that has an easy explanation.** "The version broke it" was a
   conclusion reachable without checking anything. One `spirv-dis` call showed the truth.

## Still open

34 modules could not be reproduced from any source in the tree and were skipped. That is real source
drift — the committed modules no longer match anything their `.comp`/`.slang` produces — and it is
what has to be fixed next before those modules can be recompiled or audited.

## The rollback hole inherited from Python (fixed)

The Python rollback restored `*_shader.h` and nothing else, so `.spv` files stayed at the recompiled
version while their headers went back — the header/`.spv` skew that makes the next run skip work
(observed live: only 6 of 7 modules listed because `adaln_modulate.spv` had been left at 1.5).

The C11 tool backs up and restores **both**, plus crash recovery for leftover `.bak`. Verified by a
`--dry` run that recompiles and regenerates all 7 then rolls back: `git status --porcelain
src/vulkan/` reports **0 modified files**.

## Two cmd.exe quoting traps, both found by running it

1. A `_popen` command line that **begins with a quote** has its outer quote pair stripped by
   `cmd /c`, producing "The system cannot find the path specified" — which reads like a missing
   binary. Paths here contain no spaces, so commands are built unquoted, with a startup check that
   fails loudly if any tool path ever gains a space.
2. A leading token containing **forward slashes** is read as "program /switch". `build/spv2h.exe`
   became "run `build` with `/spv2h.exe`" and failed with "'build' is not recognized". Executables
   are invoked with backslashes; **arguments keep forward slashes** (slangc and spv2h accept them,
   and they are not in command position).

## The Python header writer disagreed with the tree

`regen_old_spirv.py:48` writes 12 bytes per line with a trailing comma and always emits
`// Auto-generated from <source>`. The committed headers do neither: byte form is one line with no
trailing separator, and `final_layer2_shader.h` has **no comment at all**. Every "successful"
Python run would have rewritten 7 headers into a different shape — a silent diff on a no-op. The
C11 tool preserves whatever shape and comment already exist, verified 7/7 byte-identical.

## MD5 is implemented, not substituted

`src/wubu_md5.c` (RFC 1321, C11, no dependencies beyond string/stdio). The gate constants were
recorded against md5 before this module existed; re-hashing the artifacts with SHA-256 would mean
deriving the gates from the things they police. Verified with `tools/md5_selftest.exe`: the RFC
vectors, an exact 64-byte block, an 80-byte tail carry, and a 200 KB multi-chunk file/buffer
agreement — all against coreutils `md5sum` and Python `hashlib`.

One test constant in that selftest was initially wrong (80 × 'a'); the implementation was correct
and both independent references said so. The constant was fixed, not the algorithm.
