# Retraction: `Function` storage class is NOT local memory. My "accumulators live in local memory" claim was false.

## What I claimed

In `ACCUMULATORS_LIVE_IN_LOCAL_MEMORY_NOT_REGISTERS.md` I asserted, as a "hard, verifiable fact about the generated
code", that

    %acc = OpVariable %_ptr_Function__arr__arr_float_int_4_int_8 Function

meant the accumulators were in **local memory**, that every FMA round-tripped through scratch, and that this explained
why 8x8 blocking did not help.

## Why it is false

I regenerated the kernel with **no array at all** - 32 distinct scalar accumulators with literal indices, fully
unrolled by code generation, so there is no array for the compiler to place anywhere. The result:

    %acc00 = OpVariable %_ptr_Function_float Function
    %acc01 = OpVariable %_ptr_Function_float Function
    ... 38 Function-storage variables in total

**Function is the storage class SPIR-V uses for every function-local variable.** It is the register namespace: locals
declared in a function, which the driver assigns to registers and spills only if it must. Scalars, arrays, loop
counters - all of them appear this way in <em>every</em> SPIR-V shader. `Private` is module-scope private state,
`Workgroup` is shared memory; `Function` is ordinary locals.

Counting `OpVariable %_ptr_Function` therefore measures **nothing** about register allocation. I read a storage-class
name and invented a hardware meaning for it.

## The consequence

The whole premise of the last commit - "the blocking experiment was measuring the wrong thing because the
accumulators were never in registers" - is unsupported. The v10 measurement stands exactly as it was before that
claim: adding blocking did not help, cause unknown.

Whether registers are being spilled is **not decidable from SPIR-V at all**. It requires a vendor toolchain
(`nvdisasm` on the cubin, or NSight Compute reporting local-memory traffic) - not a grep.

## Rule

**A storage class is not an allocation.** Naming a SPIR-V concept is not evidence about what the silicon does with
it. If a claim is about registers, cache or memory traffic, it needs a profiler or a disassembly of the machine code,
not a keyword match in the intermediate representation.

This is the fifth correction of the session, and like the others it happened because a name was taken for a
measurement.
