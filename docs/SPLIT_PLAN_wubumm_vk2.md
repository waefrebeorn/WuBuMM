# SPLIT PLAN — `src/wubumm_vk2.c` (3,613 lines, 107 top-level functions)

Measured 2026-11-29 with a function-extractor over the file (grep of `^(static )?type name(...) {`).
The file is the Vulkan substrate for everything else, so it gets split **bottom-up**: leaf subsystems
first (no dependents inside the file), then the device constructor last, because that is the function
that wires every other module together.

| # | module | lines (today) | functions | notes |
|---|---|---|---|---|
| 1 | `wubumm_vk_buf` | 29–341 | `up_now_ms`, `debug_cb`, `create_shader_mod`, `find_mem_type`, `set_staging_sharing`, `wubumm_vk_buf_create`, `_create_exported`, `_export_win32` | pure buffer/memory-type work. `VkDevice`/`VkPhysicalDevice` arrive as parameters; no context needed |
| 2 | `wubumm_vk_hostimp` | 342–355, 963–1099 | dispatch counters, `hostimp_alignment/set_alignment/count/get`, `probe_hostimp` | self-contained probe; the counters are static and are the module's own state |
| 3 | `wubumm_vk_upload` | 377–553, 1100–1344, 1919–2413 | `upload_stg_alloc`, `upload_reserve`, `upload_begin`, `stg_copy_*`, `up_pipe_on`, `up_wait_slot`, `up_flush`, `upload_add[_off]`, `upload_end`, `buf_upload`, `buf_upload_nowait`, `upload_batch*`, `batch2_*`, `buf_flush/download/copy/destroy` | biggest single cut (~1,200 lines). The triple upload API (`upload_batch`, `upload_batch2`, `upload_add`) is exactly the kind of duplication this plan exists to end — unify to one after extraction |
| 4 | `wubumm_vk_r2x` | 554–962 | `r2x_reserve`, `r2x_set_parity`, `r2x_lock_acq/unlock_acq`, `r2x_stage_begin/add/end/ready`, `r2x_submit_chunk[_sig]`, `r2x_submit_barrier`, `r2x_chunk_ok`, `r2x_chunked`, `r2x_set/get_slot`, `r2x_wait`, `r2x_replay` | cohesive resident-to-resident staging + replay subsystem, ~400 lines, already a module in all but name |
| 5 | `wubumm_vk_tae` | 1345–1626 | `conv2d_tae`, `_tiled`, `_tiled8`, `_tiled8w`, `_tiled8x4`, `tae_op`, `tae_conv`, `tae_ops` | TAE decoder conv ops; six near-identical conv entry points to collapse into one with a tiling parameter |
| 6 | `wubumm_vk_gemm` | 1627–1960 | `buf_zero`, `rot_x_f16`, `dequant_i8_f16`, `bcast_rows`, `f32_to_f16`, `gemm_coopmat`, `_smem`, `_warp4`, `_v5`, `_v6`, `_nv`, `rmsnorm`, `widen_f16` | shader-parameter wrappers; the six coopmat variants are candidates for one dispatcher keyed on a variant enum |
| 7 | `wubumm_vk_shaders` | 2414–2492 | `register_shader` + the embedded SPIR-V blob table | move the blobs to their own .c so the compiler stops re-parsing ~2,300 lines of byte arrays for every target that includes this |
| 8 | `wubumm_vk_arena` | 3398–3456 | `arena_create`, `arena_suballoc`, `arena_slice_free`, `arena_reset`, `arena_destroy` | **smallest and safest: do this one first** |
| 9 | `wubumm_vk_batch` | 3457–3613 | `batch_begin/add/submit/abort` | command-buffer recording |
| 10 | `wubumm_vk_device` | 2494–3397 | `wubumm_vk2_create`, `wubumm_vk2_destroy`, `probe_thread`, `probe_copy_async`, `vk_time_*`, `dispatch`, `device_name`, `wait`, `queue_wait`, `reset_pool*` | **last**: it is the assembler for modules 1–9 |

Order of work = the table, top to bottom except 8 first (prove the pattern on 59 self-contained lines),
then 1, 2, 3, 4, 9, 5, 6, 7, 10.

Rules carried from the `h3vk2_safetensors_v2.c` splits:

- the module owns its state inside an **opaque struct**; anything the caller needs is an accessor
- headers include only what they use — `wubumm_vk2.h` is already the public surface, so leaf modules
  should include `<stdint.h>`/`<stddef.h>` + `vulkan/vulkan.h` and *not* the big header
- every step ends with a real link of `build_h3vk2_v2.bat` **and** one of the experimental targets
  (`build_h3vk2_st.bat`, `build_h3vk2_video_only.bat`, `build_h3vk2_cond.bat`), because all four link
  this file and three of them had been silently stale for months
- if the compiler reports an undeclared identifier that used to be a file-scope macro, that identifier
  was model/engine geometry and belongs in the module's parameter struct, not in a new macro
