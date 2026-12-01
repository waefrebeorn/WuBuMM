# Fused INT8 vs the live f16 coopmat GEMM — measured on the 2080 SUPER

Date: 2026-12-01. Tools: `tools/bench_i8_vs_f16.c`, `tools/probe_int8_dot.c`.

## What was being decided

The live path (`h3vk2_safetensors_v2.c`) dequantises INT8 weights, rotates them, widens to f16 and calls
`wubumm_vk_gemm_coopmat_v6`. The proposed alternative keeps packed INT8 resident, folds ConvRot onto the activations
(see `CONVROT_ACTIVATION_FOLD_2026-12-01.md`) and calls the fused `gemm_i8_rb`. The question was whether that is
faster, and by how much, before wiring anything.

## Numbers (M=128, N=2048, K=2048, real VAE `ff.w1` INT8 ConvRot weights)

| path | rel_L2 vs `A·R(Wq)ᵀ` in double | latency | throughput |
|---|---|---|---|
| fused INT8 (`gemm_i8_rb`) | 8.14e-07 | 2.681 ms | 400 GFLOP/s |
| f16 coopmat (`gemm_coopmat_v6`) | 4.29e-04 | 0.314 ms | 3424 GFLOP/s |

cos(INT8, f16) = 0.999999959. Weight bytes held: INT8 4.2 MB, f16 8.4 MB, f32 16.8 MB.

**The f16 coopmat path is 8.5× faster, and the scalar INT8 path is the more accurate one.** INT8 loses on compute
because `gemm_i8_rb` does scalar int8→f32 multiplies; there is no packed dot in it.

## Hardware capability probe (`tools/probe_int8_dot.c`)

    [0] NVIDIA GeForce RTX 2080 SUPER
      VK_KHR_shader_integer_dot_product : YES
      4x8bit packed signed -> 32-bit acc: ACCELERATED
      VK_KHR_cooperative_matrix         : YES
      coopmat int8 shapes: M=16 N=16 K=32 C=sint32 sat=0
                          M=16 N=8  K=32 C=sint32 sat=0

So DP4A *and* int8 cooperative matrices exist on this card. Int8 can win here — but only through one of those, not
through a scalar kernel. `slangc` emits the instruction cleanly (verified: `OpSDot %int ... PackedVectorFormat4x8Bit`
with `DotProduct`/`DotProductInput4x8BitPacked` capabilities from `dot4add_i8packed`).

## Consequences

- **Do not wire `gemm_i8_rb` into the denoiser for speed.** It is an accuracy tool, not a fast path.
- The int8 win needs DP4A or int8 coopmat. DP4A requires quantising the *activations* to int8 as well (per-row scale),
  which is a precision trade the f16 path does not pay — and the f16 path is already 4e-4. Int8 coopmat with sint32
  accumulation would be exact *and* faster, but the tree has no int8-coopmat source: `src/vulkan/gemm_coopmat_i8_shader.h`
  is an orphaned blob (3 bindings, `CooperativeMatrixKHR` on `char` 16×16, push block) with no `.slang`/`.comp` source
  and no registration, so its buffer contract would have to be reverse-engineered from SPIR-V.
- Before rewriting anything: find out whether the f16 arm is compute- or bandwidth-bound at the token counts the
  denoiser actually uses. 3424 GFLOP/s is ~8% of this card's f16 tensor peak, so a better *f16* kernel may be the
  larger and precision-free win. An M sweep is running for that.

## A bug this bench had, and the lesson

The first run reported rel_L2 **1.376** for *both* arms while they agreed with each other at cos 0.99999996. The
reference loop dotted `A` with the raw INT8 weights, not with the rotated matrix both arms actually compute. A
rotated product compared against an unrotated one looks catastrophically wrong precisely when the code is right.

Rule: when two independent implementations disagree with a reference but agree with each other, suspect the reference
first — and always report a cross-arm cos, because it is invariant to a wrong reference.

## Correction: the "9x shape cliff" was a bench bug, but it exposed a real engine bug

Earlier in this session `tools/bench_cmat_shapes.c` appeared to show the live f16 cooperative-matrix kernel running 9x
slower on N-major shapes, making fc1 look like it ran at 3% of peak. **That was wrong, and it was wrong because of my
own allocation choice in the bench**: it created the output buffer with `host_visible=1`, and
`wubumm_vk_buf_create`'s fallback chain drops to plain host-visible (system RAM) once the ~256 MB BAR window is full.
The 176 MB vs 235 MB output sizes straddled that window, so the "cliff" was really BAR exhaustion, not shape.

With device-local buffers the same four shapes are consistent and healthy:

| M | N | K | ms | GFLOP/s | % of 43 TFLOP/s peak |
|---|---|---|---|---|---|
| 8192 | 14336 | 5376 | 78.9 | 16005 | 37.2% |
| 14336 | 8192 | 5376 | 76.6 | 16490 | 38.3% |
| 2048 | 28672 | 5376 | 39.5 | 15987 | 37.2% |
| 2048 | 5376 | 14336 | 21.1 | 14966 | 34.8% |

So the production kernel does 15-16.5 TFLOP/s at H3's real feed-forward shapes, 35-38% of peak, with v10 auto-selected
everywhere (forcing `no9/10` is 2x slower, `v9` ~1.25x slower). There is no N-major pathology.

## The real bug this uncovered: `wubumm_gpu_gemm` always asked for BAR

The same trap was live in the engine. `wubumm_gpu_gemm` allocated A, B and C with `host_visible=1` unconditionally, so
any F32 GEMM whose operands exceeded the BAR window read and wrote them over PCIe. Fixed by allocating device-local
above 32 MB (upload/download already stage correctly). Measured with `tools/bench_gpu_gemm_bar.c`, same binary,
`WUBUMM_GEMM_BAR_FORCE=1` to restore the old behaviour:

| case | device-local (fix) | always-BAR (old) | speedup | max rel err |
|---|---|---|---|---|
| 512x512x512 | 47.2 ms | 49.1 ms | 1.0x | 5.347e-05 both |
| 4096x4096x512 (C=64 MB) | 114.0 ms | 1998.2 ms | **17.5x** | 2.995e-05 both |
| 8192x8192x1024 (C=256 MB) | 672.2 ms | 1979.7 ms | **2.9x** | 1.400e-05 both |

Results are bit-identical (same max rel err to the digit); only placement changed.

Lesson worth keeping: `wubumm_vk_buf_create(ctx, size, 1)` is only "host visible" until the BAR window fills, after which
it silently becomes system RAM. Any large buffer that is read per-iteration by the GPU must be created with flag 0.

## Same trap in the flow-model weights

`src/wubumm_flowmodel_gpu.c`'s `UP_BF16_F32` macro uploaded every weight with `host_visible=1`: six `d x d` f32
matrices per layer, so for d=3072 that is ~37 MB each and the BAR window is exhausted after a handful of them — the rest
became system RAM and every flow-model GEMM read its weights over PCIe. Changed to device-local (upload already stages).

Why it matters more here than in `wubumm_gpu_gemm`: those buffers are *persistent* weights read on every denoise step,
so the penalty is paid per step per layer rather than once per call.

## int8 cooperative matrix: advertised by the driver, unusable on this card

Built the missing source (`src/vulkan/gemm_coopmat_i8.comp`) — the in-tree `gemm_coopmat_i8_shader.h` was an orphan blob
with no source, which is why nobody could fix or tune it. The device publishes the tuple we need:

    M16 N16 K32  A=3(s8) B=3(s8) C=5(s32) R=5(s32)  sat=0  scope=3(subgroup)

and glslang emits the expected ops (`OpCooperativeMatrixMulAddKHR ... MatrixASignedComponentsKHR|B|C|Result`).

The answers are garbage anyway:

- Deterministic identity test (K=32, `W[n][k] = (k==n)`, `A[m][k] = m*100 + k`, so `C` must equal `A`'s first 16
  columns): **254 of 256 elements wrong**, and C is constant along each row — one arbitrary element of the row is
  replicated across all 16 columns.
- Control test with `W` all ones (so every column of C must be the row's k-sum): rows *are* constant, which says the
  muladd really is summing over k — but row 0 comes back 0 and row 1 comes back 2672 instead of 3696. The A side is
  being read from the wrong place, and no layout I tried explains it.
- Scaling up is worse than wrong: at 256x256x512 (4 workgroups) `wubumm_vk_dispatch` returns -2, which is
  `VK_ERROR_DEVICE_LOST`. The 2080 SUPER drops the device. A wrong answer is a bug; a device loss from an
  in-spec, advertised op is a driver fault.

So on Turing under this driver the KHR int8 cooperative-matrix path is not usable. The f16 coopmat path on the same
device and the same wrapper does 14 966–16 490 GFLOP/s, so the cooperative-matrix plumbing is not at fault.

What is left of int8 as a speed path is DP4A (`dot4add_i8packed`, reported ACCELERATED by
`VK_KHR_shader_integer_dot_product`): it is a plain integer instruction, well-defined, and it costs activation
quantisation. The scalar fused kernel measures 480–490 GFLOP/s against 9275 for f16 coopmat, so DP4A would have to beat
that by ~19x on its own — which is exactly what the "packed" part is for, and the only thing worth measuring next.

The kernel, probe, and bench stay in the tree as a red gate (`bench_i8cm` FAILS today and nothing auto-selects the
kernel), so if a driver update fixes it the numbers will show up instead of being rediscovered.

## Writing our own f16 cooperative-matrix kernel: source compiles, driver faults on it

Both shipping coopmat kernels (f16 v5..v10, int8 blob) are embedded SPIR-V with no source, so the 16 TFLOP/s path
cannot be tuned. Authoring the source is possible — `src/vulkan/gemm_f16cm.comp` (128x128 tile, 16 subgroups, 16x16x16
f16 with f32 accumulators) compiles with this SDK's glslang in one pass once the float16/subgroup-basic extensions are
declared.

It does not survive execution, at any size: `wubumm_vk_gemm_f16cm` returns -2 (VK_ERROR_DEVICE_LOST) for
128x128x16 (one workgroup, one muladd) as well as for 128x128x128. 512 threads per workgroup is not the cause — the
working v10 blob declares `LocalSize 512 1 1` too.

The one structural difference that SPIR-V disassembly shows:

    v10 blob :  OpCooperativeMatrixLoadKHR ... MakePointerVisible|NonPrivatePointer
    ours     :  OpCooperativeMatrixLoadKHR ... None

Same for stores in our kernel (v10 also stores with None). glslang 1.4.357 emits the bare memory operand for
`coopMatLoad(coopmat, buffer, stride, offset, layout)` even with GL_KHR_memory_scope_semantics enabled, and GLSL has no
direct way to ask for the availability/visibility pair. That is the next thing to try (inline SPIR-V, or a newer
glslang), and until then the source-built f16 kernel is a bench-only artifact: `bench_f16cm` FAILS with rc -2 and no
production path calls it.

GPU is healthy after the faulted dispatches (721 MiB / 8192 MiB, 51 C, driver 617.42); the device is recreated per run.

### Isolating the f16 fault: it is the store instruction, and only that

Six variants of the same 16x16x16 f16 kernel, each changing one thing, all on 128x128x128 unless noted:

| variant | result |
|---|---|
| loads + muladd, `coopMatStore` deleted (writes a constant instead) | **rc 0** — runs |
| store to global, runtime stride `pc.N` | rc -2 (device lost) |
| store to global, compile-time stride | rc -2 |
| store to shared, compile-time stride 16, then plain global writes | rc -2 |
| store to shared with v10's operand convention (`Stride=0`, offset in the `Column` operand) | rc -2 |
| single subgroup (local size 32), one tile, one store, nothing else | rc -2 |
| `coherent` loads (which reproduces v10's exact `MakePointerVisible\|NonPrivatePointer`) | rc -2 |

So it is not the thread count (512 is fine when there is no store, and 32 also faults), not the stride being runtime,
not the destination (shared or global both fault), and not memory coherency. The *only* instruction that changes rc from
0 to -2 is `OpCooperativeMatrixStoreKHR` as glslang 1.4.357 emits it.

The working v10 blob differs only in operand shape: its pointer comes from an `OpAccessChain` (%391-style) with
`Stride=%int_0` and `Column = pc.N`, whereas the same GLSL call compiled here emits a different pointer form. Next
candidates, in order of cost: a newer glslang, slangc's cooperative-matrix path, or hand-emitting the store through
`GL_EXT_spirv_intrinsics` to reproduce v10's operand shape exactly.

Nothing here changes the shipping path: `wubumm_vk_gemm_f16cm` is bench-only, the blob kernels are untouched, and the
tree is green (24 modules) with the working tree clean at 53aaff9.
- recompiled for `--target-env vulkan1.3` (SPIR-V 1.6) and `spirv-val --target-env vulkan1.3`: **module validates clean,
  rc 0**, and still returns -2 on dispatch. So the store is not a spec violation and not a SPIR-V-version issue either;
  it is how this driver executes that instruction as glslang emits it.
- the stock v10 and the int8 blob both fail `spirv-val` at the header (1.0 modules using SPV_KHR_vulkan_memory_model),
  so they were produced by a toolchain whose emission differs from this SDK's glslang in exactly the operand shape above.
