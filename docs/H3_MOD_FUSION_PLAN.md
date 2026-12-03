# H3 AdaLN modulation fusion — execution plan

Status: **designed, not started.** Every number below was measured tonight on the RTX 2080 SUPER
(8 GB, TU104) at T=11,984 tokens, H=5,376, FD=14,336, 56 heads x 128.

## The cost being removed

Per block the engine calls `h3_bcast_gpu` six times (`h3vk2_safetensors_v2.c`):

| site | dst | source | what it materialises |
|---|---|---|---|
| :3104 | `gpu_s_msa`  | `params[1*H + tag*H]` + 1.0 | scale_msa |
| :3115 | `gpu_sc_msa` | `params[0*H + tag*H]` + 0.0 | shift_msa |
| :3133 | `gpu_g_msa`  | `params[2*H + tag*H]` | gate_msa |
| :3097 | `gpu_s_mlp`  | `params[4*H ...]` | scale_mlp |
| :3099 | `gpu_sc_mlp` | `params[3*H ...]` | shift_mlp |
| :3106 | `gpu_g_mlp`  | `params[5*H ...]` | gate_mlp |

Each destination is `[total_tokens x H]` f32 = **245.7 MB**. Six of them = **1.47 GB**, and on this
card they do not fit: they are allocated `DEVICE_LOCAL` and fall back, appearing in the log as
`VK-BUF: size=257703936 type=3` (type 3 = HOST_VISIBLE|HOST_COHERENT, system RAM).

Consumers:

| site | dispatch | reads |
|---|---|---|
| :3239 | `{gpu_x, gpu_s_msa, gpu_x}` (shader 8, elementwise_mul) | x *= scale |
| :3242 | `{gpu_x, gpu_sc_msa, gpu_x}` (shader 9, elementwise_add) | x += shift |
| :3823 | `{gpu_g_msa, gpu_o, gpu_temp}` (shader 8) | gate * attn |
| mlp twins | same shape, `*_mlp` | same |

Measured cost of the whole group: **bcast 6 x 19.9 ms = 119 ms**, `elementwise_mul` 4 x 20.0 = 80 ms,
`elementwise_add` 4 x 11.0 = 44 ms — **243 ms/block**, all at 14 GB/s (PCIe 3.0 x16 line rate), which is
the signature of type-3 memory.

## The change

Each source is **three rows** (text / audio / video), not a per-token tensor. Only `H` values are
distinct; the rest is a repeat. So do not materialise, index:

    which = t < text_len ? 1 : (t < mid_end ? 2 : 0)
    mod[t*H + i]  ==  rows[which*H + i]

Implementation, in the order that keeps every step verifiable:

1. **New shaders, do not edit the existing ones.** `tools/vulkan/elementwise_mul.slang` carries a
   one-uint push constant (`num_elements`) and is dispatched from many sites with `p, 6`. Adding
   fields to that struct would make every existing caller read garbage for the new field. Add
   `elementwise_mul_rows.slang` / `elementwise_add_rows.slang` with:

       struct Params { uint num_elements, hdim, text_len, mid_end; };   // 4 uints = 16 B

   body: `b = B[(which*hdim) + i]` with `t = idx/hdim`, `i = idx - t*hdim`, `which` as above.

2. **Compile + embed**: `glslc -O --target-env=vulkan1.1 -o <name>.spv <name>.slang`, then emit
   `<name>_shader.h` as `static const uint32_t <name>_shader[]` **plus**
   `static const size_t <name>_shader_size = sizeof(<name>_shader);` — the size symbol is required
   (`src/wubumm_vk2.c` referenced it and the first build without it failed C2065).

3. **Register** next to `src/wubumm_vk2.c:3509` (`register_shader(ctx, elementwise_mul_shader,
   elementwise_mul_shader_size, 3, 4)` uses 3 storage buffers; pick the next free shader id and add
   it to the id->name table used by the `VKPROF` printout).

   **Shader ids are POSITIONAL, not declared.** `register_shader` at `src/wubumm_vk2.c:3006` does
   `int id = ctx->num_shaders++;` and returns it — the last two arguments are `num_buffers` and
   `push_size`, NOT a chosen id. Every `#define SHADER_*` in `h3vk2_safetensors_v2.c` (e.g.
   `SHADER_ELEMWISE_MUL 8`, `SHADER_ELEMWISE_ADD 9`, and 33/74/86 further down) is a hardcoded
   ordinal that is only correct because of the current registration order. Inserting a shader in the
   middle of the list renumbers everything after it and silently breaks every later dispatch — the
   kind of failure that produces a plausible-looking wrong tensor rather than a crash.
   Therefore: **append at the end of the list**, and expose the returned id through a global
   (`int wubumm_vk_mul_rows_id = -1;` set at registration, `extern` in the host) instead of
   hardcoding a new number.

   Also note the push-constant size is already 4 uints at the existing elementwise sites
   (`p[] = {total*H, 0, 0, 0}` dispatched with size 4), so the row-mode params fit the same 16 bytes —
   no dispatch-shape change is needed, only different values.

4. **Stage the six 3-row tables once per block** into one small device-local buffer
   (`g_mod_rows`, 6 * 3 * H floats = 387 KB), from `params`, using the same `off` and `add` values the
   six `h3_bcast_gpu` calls use today. Then **delete the six `h3_bcast_gpu` calls**.

5. **Repoint the four elementwise sites** at `g_mod_rows` with the new shaders and
   `p = {num_elements, H, text_len, mid_end}`. Pass each table with a buffer offset
   (`buf.offset = m * 3 * H * 4`), the same `fg_par` copy-with-offset idiom already used at :3895.

## Expected

| item | now | after |
|---|---|---|
| bcast dispatches | 6 x 19.9 ms | 0 |
| elementwise reads | 4 x 245 MB over PCIe | 387 KB resident |
| VRAM freed | 1.47 GB | - |
| block compute | 1,242 ms | **~1,000 ms** |

## Verification protocol (non-negotiable)

* Store a **2-block** reference tensor first: `H3_NBLOCKS=2`, currently `a34_2b.bin`, cos 1.0 against
  `a27_2b.bin`.
* Any residency or indexing change must be compared on **>= 2 blocks**. A one-block gate cannot see a
  cross-block race — that is exactly how the one-slot hive passed at cos 1.0 and then failed at
  cos 0.119 (see skill `wubu-h3-turing-speed-v2`).
* Determinism control: run the same config twice; if run1 vs run2 is not cos 1.0, the comparison
  against anything else is meaningless.
* Watch `VK-BUF: size=257703936 type=3` disappear — that is the direct evidence the tensors moved into
  VRAM, independent of the timings.
