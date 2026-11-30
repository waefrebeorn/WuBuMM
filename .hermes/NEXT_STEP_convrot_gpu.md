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
