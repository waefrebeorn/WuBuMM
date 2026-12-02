# Verified: the f16 tensor-core FFN allocates 1,176 MB, reports ON, and dispatches zero kernels

This settles both earlier claims. Trace evidence, T=32, `H3_NBLOCKS=1 H3_DISPATCH_TRACE=1`:

    startup:  VK: tensor-core GEMM (f32_to_f16=57, khr=58, nv=73)
              H3: f16 tensor-core FFN ON (pad_rows=3648, f16 weights in VRAM, 441 MB)
              H3: GPU widen ON (F16 scratch 735 MB)

    dispatch trace, distinct shader ids actually dispatched:
              8 (x4)  9 (x4)  21 (x1)  33 (x9)  48 (x2)  50 (x2)  59 (x6)  82 (x7)

    greps of "^DISP (57|58|73)": 0

**Shaders 57, 58 and 73 are dispatched zero times.** Every matrix multiply goes to shader 33,
`gemm_tiled_shader`, the F32 tiled GEMM, nine times per block.

## Which GEMM is which, by grid

Pipeline convention is `gemm_tiled` = `(ceil(N/64), ceil(M/64))`; M=3,635 pads to 57 rows.

| grid | N | GEMM |
|---|---|---|
| `84x57` x3 | 5,376 | qkv, and the fc2 output projection |
| `112x57` x3 | 7,168 | fc1 up-projection, and out_proj |
| `224x57` x2 | 14,336 | fc1 gate, and fc2 |

So the FFN is **not** on the tensor cores - it is on shader 33 like everything else. "f16 weights in VRAM" means
the weights were converted; it does not mean a tensor-core kernel consumed them.

## The precise bug

The feature:
1. prints `f16 tensor-core FFN ON`,
2. pads rows to 3,648,
3. converts and uploads **441 MB** of f16 weights,
4. allocates **735 MB** of F16 widen scratch,
5. registers the coop-matrix kernels (57/58/73),
6. and then **dispatches none of them**.

**1,176 MB of VRAM and a success banner for zero executed work.** That is worse than being off: it displaces
resident data (which is exactly what starves the F32 GEMM at larger M) while claiming to accelerate it.

## Honest status of my last three claims

- `e2fabb0`: "the tensor-core GEMM never executes" - **substantively correct**, now proven by dispatch count 0.
- `18923d3`: "the f16 FFN is ON, e2fabb0 was false" - **wrong**. I read the banner as proof of execution. A banner
  is a declaration of intent, not evidence of dispatch.
- The lesson from `18923d3` still holds in the other direction: absence of a profiler row was not proof of absence.
  **The proof is the dispatch count, in both directions.** Print the trace, count the ids.

## Next

Find why 57/58/73 never dispatch inside the `H3_VK_F16` branch (`h3vk2_safetensors_v2.c:1668-1770`): the branch
selects a kernel and then the GEMM call site still hard-codes shader 33. Making the call site honour the selection
is the difference between a fast path that exists and one that runs - and it is the same edit that lets the verified
f16 dequant feed it.
