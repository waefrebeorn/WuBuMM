# Verified in the SPIR-V: my GEMM kernels keep the accumulator in Function memory, not registers

## The disassembly

    %acc = OpVariable %_ptr_Function__arr__arr_float_int_4_int_8 Function

`Function` storage class is **local memory**. The 32 (v10) and 64 (v7/v8/v9) accumulators are not register-resident;
every FMA in the inner loop round-trips through scratch. 13 `OpVariable %_ptr_Function` entries in total.

This is a hard, verifiable fact about the generated code, and it explains something that otherwise made no sense:
adding 8x8 register blocking should have converted 2.0 FMA per shared load into 4.0, and if the accumulators are in
local memory then the FMA count was never the limiter - the local-memory traffic was.

## `[unroll]` does not fix it

Seven `[unroll]` annotations were added to the accumulation, load and store loops, the file was recompiled, and
**slangc emitted byte-identical SPIR-V** (9,428 bytes, 2,357 words) with `%acc` still in `Function`. The hint is
ignored for this pattern.

## What this does and does not establish

- **Established:** the blocking experiment was measuring the wrong thing, because the accumulators were never in
  registers. Any future claim that "8x8 should give 4.0 FMA/load" has to be preceded by proof that `%acc` left
  `Function` storage.
- **Established:** the SIGSEGV correlates with 32 and 64 Function-storage accumulators and not with 16 (shader 33),
  across float/half A-B, 64/128 tiles, 64/128/256 threads. But correlation with the storage class is not proof of
  causation, and I am not going to assert it.
- **Not established:** that fixing register residency also fixes the crash. Two separate questions.

## Next, in order

1. **Get the accumulators into registers.** Slang will not unroll on request here, so the reliable route is to stop
   using an indexed array: declare `float acc00, acc01, ... ` explicitly, or generate the inner loop with
   `#define`/code generation so every index is a literal. Verify with `spirv-dis | grep -c OpVariable %_ptr_Function`
   - the count must drop and `%acc` must disappear.
2. **Then** measure. Only once the accumulators are registers does 8x8 vs 4x4 mean anything.
3. **Then** chase the SIGSEGV, if it still exists. Validation layers on this path to get a VUID is the instrument, not
   another log line.

## Status

Default path byte-identical at `a2f7fd129f165975995d1b5f907e9b4e` on every run. All five candidate kernels (v7, v8,
v9, v10 and the reference f16 kernel) are opt-in via `H3_GEMM_KERNEL` / `H3_GEMM_TILE` / `H3_GEMM_F32IN`, so none of
this work can affect a default run. The `wubumm_vk_buf_download` bounds check stays.
