# Which slot mode the weights need: pure payload, not container mode

Reference: github.com/waefrebeorn/wubu-f16-bits (local: `C:/Users/eman5/code/wubu-f16-bits`).
It exposes **container mode** for exact wide values - `wubu_slot_put_u64` writes a u64 into **4** f16 cells,
`wubu_slot_put_u128` a u128 into **8**, exact inverses over the whole domain - and rule 1 of the skill is
explicit: a slot sequence is how f32 is carried, and **only** when f32 is genuinely being carried.

## The weights do not need it

The dequantised weight is `int8_value * scale`. int8 carries 8 significand bits; f16 carries 11. So a *pure*
f16 cell does round the product - it is not an exact container. That is fine here, and for a specific reason:

**The f16 tensor-core GEMM rounds these weights to f16 anyway.** Today the pipeline stores f32 (1,540 MB) and the
tensor-core kernel converts to f16 at the input. Moving the rounding to dequant time stores 770 MB and rounds the
same value once instead of carrying 32 bits the GEMM will discard. Same single rounding, same inputs to the MAC,
half the bytes. Container mode (2 cells = 4 bytes) would restore exactness and restore the full 1,540 MB - which
buys nothing, because the consumer is f16.

Where container mode *would* be right: if a consumer needed the dequantised weight at f32 precision - e.g. an
f32 GEMM path, or an exact CPU oracle check. The CPU oracle (`wubumm_convrot_group256`) should keep reading the
int8 + scale pair and computing in f64/f32, not read our f16 store. That separation is the point of rule 1:
precision is the contract, packing is the speed contract, and neither rescues the other.

## Consequences, stated as contracts

- **Storage contract**: weights live in f16 slots, 2 bytes/element, 770 MB per block instead of 1,540.
- **Precision contract**: those cells hold f16 precision, and every claim about them must say so - they are *not*
  "f32 weights". The old f32 store was itself only f16-precision-in-f32-storage once the f16 GEMM consumed it, so
  no precision is lost by this change; a false claim about precision is.
- **Gate**: `cos >= 0.999` against the f32-storage path, with the delta documented. If it fails, the suspect is
  the wrapper/rounding order, not the idea.
- **Split of the two rules**: hi/lo slots stay available for any path that must carry true f32 (e.g. a residual
  stream or an exact reference), and pure f16 slots are for everything the tensor cores consume.

## Status of the code

`wubumm_vk_convrot_i8_f16` now accepts `scale_row_offset` and `rot` and carries the same three overrun checks as
the f32 kernel (`58193f5`), and the build is clean (`_chk.exe`, 1,181,184 bytes, 0 errors). The shader needed no
change - it already had the row term, the scale row base and the gated butterfly. What remains is pointing the
seven dequant sites at it with f16 buffers and binding the f16 GEMM for qkv/out.
