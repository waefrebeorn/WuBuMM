# Next step: dispatch convrot_i8_f16 (written, compiled, registered, NOT wired)

State: `src/vulkan/convrot_i8_f16.slang` exists, compiles, is registered append-only (64 shaders),
and its arithmetic is proven against the CPU oracle (`ROT_SELFTEST: PASS`, max_rel 9.58e-04 vs f16
eps ~5e-4). Nothing dispatches it. The CPU dequant+rotate still runs, so the 21 GB int8 checkpoint
remains slower than the 40 GB f16 one.

## Exact wiring

1. Wrapper in `src/wubumm_vk2.c`, resolved by NAME not index:

    int wubumm_vk_convrot_i8_f16(wubumm_vk_ctx_t *ctx, wubumm_vk_buf_t *i8_packed,
                                 wubumm_vk_buf_t *scale, wubumm_vk_buf_t *out_f16,
                                 uint32_t src_byte_offset, uint32_t dst_elem_offset,
                                 uint32_t row_stride_bytes, uint32_t rows, uint32_t k) {
        int id = wubumm_vk_shader_id(ctx, "convrot_i8_f16_shader");
        if (id < 0) return -1;
        uint32_t p[4] = { src_byte_offset, dst_elem_offset, row_stride_bytes, rows };
        wubumm_vk_buf_t *bufs[3] = { i8_packed, scale, out_f16 };
        return wubumm_vk_dispatch(ctx, id, bufs, 3, p, 4, k / 256u, rows, 1u);
    }

   `k` must be a multiple of 256 (ConvRot groups); reject otherwise rather than rounding.

2. Call it in `src/h3vk2_blockw.c` in the `gpu_dequant` branch, in place of
   `h3vk2_wload_dequant_rows(...)` for qkv / out / fc1 / fc2 (lines ~86, 141, 167, 194 today).

3. Decide rotation by the FLAG, not by the marker's existence:
   `wubumm_st_comfy_quant_flag(st, "<module>", "<option>")`. A checkpoint was measured earlier that
   carries `comfy_quant` tensors around *unrotated* int8 weights; un-rotating those drove a layer to
   cos 0.0615. Wrong un-rotation is catastrophic, missing un-rotation is a no-op on that checkpoint.

## Gate (must both hold before it counts)

* cos >= 0.999 on the 1-step latent vs `build/bench_f16.bin` (seed 42, T=37, same text)
* `PHASE blocks` < 2177 ms (the measured f16 baseline)

## Also queued, in payoff order

1. TE stage (~136 s per distinct prompt) -- check whether its device residency is the cost before
   assuming a port is needed.
2. Refiner GEMMs to GPU (~15 s total: 10 CPU GEMM sites in src/wubumm_h3_text.c). Real but modest.
3. LoRA merge to GPU -- load time only.

## Located: it is a drop-in at the DEQUANT dispatch, not at the wload sites

The wrapper takes (i8_packed, scale, out_f16) and writes f16 at dst_elem_offset — the same three
buffers and the same destination as the existing `dequant_i8_f16` dispatch inside
`prepare_block_weights()` (src/h3vk2_safetensors_v2.c, the `for (int qi = 0; qi < 3; qi++)` loop that
builds `dp[] = { qi*IH*H, 0, IH*H, H }`).

So the wiring is one branch at that loop, not four edits in h3vk2_blockw.c:

    if (rotated)  wubumm_vk_convrot_i8_f16(vk, i8_qkv, sc_qkv, f16_dst, dp[0], dp[1], H, 3*IH, H);
    else          <existing dequant_i8_f16 dispatch>

Two preconditions to check before that branch exists:
1. `f16_dst` is the f16 weight buffer the GEMM already consumes (the same one dequant_i8_f16 targets),
   so no extra allocation is needed — verify, do not assume.
2. `rows` for qkv is 3*IH and the row stride in BYTES is H (k is an element count, the stride is bytes;
   conflating them is the classic way this kernel would silently transpose a matrix).

Then the gate: cos >= 0.999 vs build/bench_f16.bin (seed 42, T=37) and PHASE blocks < 2177 ms.

## GATE ATTEMPT 1 FAILED: stalls at block 1 (a hang, not a slow path)

`H3_CONVROT_GPU=1` on the int8 checkpoint reaches `PHASE weights 20602.6 ms`, then
`Block 1/50: loading...` and never advances. No latent produced.

Prime suspect, in `convrot_i8_f16.slang` itself:
    if (row >= pc.rows) return;
    ... barrier() ...
An early return before a barrier is divergent control flow: returned threads never arrive, the rest
wait forever. Today's dispatch dims make it unreachable by luck, not by construction. Fix: drop the
guard, or wrap the body so every thread still reaches every barrier.

Second check if that is not it: confirm the branch is actually taken (a silently-false `gpu_dequant`
takes the CPU path and looks identical from the outside).

Rule: do not spend another take on this path until the gate passes.

## LANGUAGE FIX: the int8 path is BROKEN, not slow

The owner is right and the record needed correcting. "Slow" implies a working path with poor
throughput. What we actually have:

1. **It never produced a latent.** Two attempts, including `H3_CONVROT_GPU=1`, reached block 1 and
   never advanced — no output file at all. A run that emits nothing has no speed to report.
2. **The verified record measures it numerically wrong**: the i8 checkpoint was measured at
   **cos 0.59** (skill `h3-transformer-verified-2026-11`), i.e. broken arithmetic, not a
   performance-vs-quality tradeoff.
3. The one concrete cause found: the dequant shader is "no rotation" and the ConvRot inverse never
   ran on the path, so the weights the GEMM consumed were not the weights the model trained with.

So the honest labels are:
   f16 checkpoint   WORKS (latent verified, 2177.3 ms/1 step)
   i8 checkpoint    BROKEN (no output; cos 0.59 when it did run)
   convrot_i8_f16   UNPROVEN (wired behind H3_CONVROT_GPU=1, so far hangs; barrier bug fixed,
                    gate not yet passed)

Do not describe the int8 path as "slow" again, and do not ship anything that selects it by default
until cos >= 0.999 and a latent exists.

## GATE ATTEMPT 2 FAILED (after the barrier fix): same stall, so the barrier was necessary but not sufficient

Evidence: `H3_CONVROT_GPU=1` on the int8 checkpoint still stops at
`Block 1/50: loading...` -> `LOADSPLIT block 1 read=203.4ms` -> the two `VK-UPLOAD-STG` lines, then
nothing. No latent file. Identical to attempt 1, which means the hang is NOT (only) the divergent
barrier.

Next three checks, in this order (cheapest first, each is one run):
1. Confirm the branch is taken -- print at the dispatch site. If `gpu_dequant` is false the CPU path
   runs and looks identical, and we would be debugging the wrong code.
2. Check the dispatch for a validation error: `VK_LAYER_KHRONOS_validation` with
   `VK_INSTANCE_LAYERS`, or simply whether `wubumm_vk_dispatch` returns non-zero. My wrapper returns
   -1 on a bad k or an unregistered shader and the call site currently IGNORES the return value --
   that is a real defect regardless of the hang and should be fixed first.
3. Shared-memory size: the shader declares `shared float g[256]` = 1 KB per workgroup, fine; but the
   dispatch is (k/256, rows, 1) = (21, 7168, 1) for qkv -- 150k workgroups per matrix, each doing 4
   barrier stages. If the driver is serialising rather than hanging this will simply be slow; measure
   with a single small matrix first (e.g. one 256x256) instead of the full block.

Rule: a fix that does not change the symptom is not evidence of a cause. Report attempt 2 as failed,
do not call it progress.

## ATTEMPT 3: instrumentation added, and it localises the hang to the dispatch itself

`H3_CONVROT_GPU=1 H3_CONVROT_TRACE=1`, 120 s budget: **no `CONVROT` line at all**. The trace prints
after the five calls return, so the first `wubumm_vk_convrot_i8_f16` never returns. The hang is inside
the dispatch, not in the surrounding block code -- and the call sites now surface rc instead of
ignoring it, which was a real defect on its own.

Also spotted by reading while instrumenting, before any further run: the shader writes
`out16[...] = packHalf2x16(...)` treating the binding as a **uint** array, but the bound buffer is the
f16 weight buffer whose element size is 2 bytes. Indexing a uint array into a half array overwrites two
halves per store and leaves the odd elements untouched -- wrong weights even if the hang is fixed.
Fix: declare `uint16_t`-sized stores (or bind as uint and write packed pairs with index i>>1 and the
correct half selected).

Next run must therefore come AFTER that store-width fix; otherwise a pass would only prove the hang
is gone, not that the weights are right.

## ATTEMPT 4: store width fixed, symptom unchanged -> the hang is not the store

Store now packs two halves per 4-byte word from even lanes only (`out16[elem>>1] = packHalf2x16(vec2(g[lane], g[lane+1]))`),
so a pass can no longer be a store-width artifact. With `H3_CONVROT_GPU=1 H3_CONVROT_TRACE=1`, 150 s:
still **no CONVROT trace line**, i.e. the first dispatch still never returns.

Next hypothesis, and it is now testable in seconds rather than minutes: the dispatch is
(k/256, rows, 1) = (21, 7168, 1) = ~150k workgroups x 256 threads x 4 barrier stages for qkv alone,
five such dispatches per block. Either the driver is serialising (slow, not hung) or a barrier group is
deadlocking. Either way the next run should dispatch ONE small matrix (e.g. 256x256 = 1 workgroup) and
print rc + elapsed. If 1 workgroup returns, the kernel is correct-but-slow and the fix is granularity;
if it hangs, the deadlock is in the shader body and the const ST[4] array indexing is the next suspect.

Rule: after two fixes that do not change a symptom, stop fixing and start bisecting the input size.

## BREAKTHROUGH + WHERE THE STALL ACTUALLY IS (2026-11-30)

`DEQ block 0: path=INT8 gpu_dequant=1 qkv_i8=0000021B62BF7040 convrot_env=1`

The U8 dtype fix restored the int8 path: `qkv_i8` is non-NULL and the int8 branch is taken for the
first time. That is the real repair; everything before it was debugging code that never executed.

But `H3_CONVROT_GPU=1` (even with `H3_CONVROT_PROBE=1`, which prints inside the wrapper BEFORE any
dispatch) emits **no CONVROT line**. The wrapper is never entered, so the stall is UPSTREAM of the
convrot dispatch -- at the weight upload / submit stage (the `VK-UPLOAD-STG: ... 80 MB / 142 MB` lines
are the last output). The five `SHADER_DEQUANT_I8` sites (lines 512-536) sit after that upload, so the
convrot branch cannot be the cause of this stall and cannot have been tested yet.

Next instrument, one run: print before and after each submit in the block-0 weight upload
(`VK-UPLOAD begin/end block 0`, sizes, and elapsed), plus `convrot_gpu` itself at the DEQ line (not
just the env). Then the stall localises to a specific upload group.

Rule reinforced: print the value of the decision variable, not the env that feeds it. `convrot_env=1`
told us the env was set, not that the branch was reachable.

## THE INT8 STALL IS IN THE *PLAIN* DEQUANT PATH, NOT IN CONVROT

Run without `H3_CONVROT_GPU` at all (so `dequant_i8_f16`, not my kernel):

    PHASE weights  20505.4 ms
    Block 1/50: loading...
    LOADSPLIT block 1 read=205.2ms
    VK-UPLOAD-STG: ... 80 MB
    VK-UPLOAD-STG: ... 142 MB
    <silence>

So the int8 path hangs on the pre-existing dequant, independent of convrot. First block costs 20.5 s of
`PHASE weights` versus 944 ms on f16 -- 21x -- before it stops.

### And I introduced a bug worth catching now
`wubumm_st_get_i8_as_f32` refuses anything that is not `ST_DTYPE_I8` (`return -2`), but my U8 patch routed
`ST_DTYPE_U8` straight into it:

    case ST_DTYPE_I8:
    case ST_DTYPE_U8:               <-- added by me
        rc = wubumm_st_get_i8_as_f32(...);   /* returns -2 for U8 */

Every U8 tensor requested as f32 now fails with -2 instead of being handled.

### The decision that must NOT be guessed
Comfy stores quantised weights as U8. Two conventions are possible and they differ by a constant offset
per weight:
  (a) signed reinterpretation: value = (int8_t)byte
  (b) unsigned centring: value = (int)byte - 128
Choosing wrong is exactly the cos-0.59 failure already measured once in this project. Determine it from
the reference implementation (WanGP `minimax_h3_handler.py` / Comfy `comfy/ldm/minimax`) --
`h3_neg1`/`zero_point` handling -- and then write the answer into the code comment with the file and
line it came from.

Order: (1) find the convention in the reference, (2) fix `wubumm_st_get_i8_as_f32` for U8 with that
convention, (3) re-run and expect `UPLOAD block` ~367 MB, (4) only then judge convrot.

## CORRECTED AGAIN, BY THE FILE ITSELF: the weights were ALWAYS I8

Header dump of `minimax_h3_pi2step_i8.safetensors`:

    BF16  220   blocks.0.attn.k_norm.weight
    F16   102   blocks.0.adaln_proj.linear.weight      [96768, 8]
    F32   360   adaln_t_table / *.weight_scale
    I8    200   blocks.0.attn.out_proj.weight          [5376, 7168]      <-- THE WEIGHTS
    U8    200   blocks.0.attn.out_proj.comfy_quant      [72]             <-- 72-byte markers

So every quantised weight is I8 and `h3vk2_wload_is_i8` was already correct for them. My "U8 is the weight
dtype" story was WRONG. The real effect of adding U8 to `parse_dtype` was different and bigger: an unknown
dtype string in the header made the reader fail to produce tensors at all, so `qkv_i8` was NULL and the
whole file silently took the dense path. Adding U8 fixed the PARSE, not the weight recognition -- which is
why the int8 branch appeared immediately afterwards.

Also settled: `comfy_quant` is NOT JSON. It is a 72-byte binary blob per matrix (18 f32 / 36 f16 worth),
and it is the marker that earlier led to the cos-0.0615 un-rotation disaster when its existence was used
as "this matrix is rotated". Its contents must be decoded before it is trusted for the rotation decision.

### Still true, still first in the queue
1. `wubumm_st_get_i8_as_f32` returns -2 for U8 (my routing patch). U8 tensors are metadata, not weights:
   the fix is to stop asking for them as f32 at all, not to invent a numeric convention.
2. The int8 stall (PHASE weights 20.5 s, then silence) is in the plain dequant path.
3. Decode the 72-byte `comfy_quant` blob and document its layout with the byte offsets used.

## IT IS A SEGFAULT (exit 139), NOT A HANG -- correction to every earlier note in this file

    /usr/bin/bash: line 10: 32709 Segmentation fault
    exit=139
    LOADSPLIT block 1 read=210.2ms
    VK-UPLOAD-STG: ... 80 MB
    VK-UPLOAD-STG: ... 142 MB

The process dies immediately after the two block-1 staging allocations. GPU sits at 846 MiB / 5 % (idle
baseline) because the process is gone, and no output file is written.

This invalidates the "hang"/"stall" language used throughout this file: every one of those runs was a
crash whose stderr was being filtered through `grep`, so the segfault line (printed by the SHELL, not the
program) was invisible. Rule: never diagnose a stall from a filtered log -- check the exit code first.

### Next diagnostic, exact
Bisect inside the block-1 weight preparation. The four `snprintf(... weight_scale)` sites in
`src/h3vk2_blockw.c` (lines 73, 138, 164, 191) each read a scale tensor and then dequantise:
print `bi`, the tensor name, the returned pointer and the element count BEFORE each call and after it,
then rerun. One run names the matrix. Prime suspect: a tensor the reader now returns differently since
U8 became a known dtype (the file's 200 U8 tensors are `*.comfy_quant` markers, 72 bytes each, and any
code that iterates block tensors without checking dtype will walk them as weights).
