/*
 * wubumm_vk2.h — WuBuMM engine: Vulkan multi-pipeline compute engine.
 */
#ifndef WUBUMM_VK2_H
#define WUBUMM_VK2_H

#ifdef __cplusplus
extern "C" {
#endif

#include <stdint.h>
#include <stddef.h>
#ifndef VK_USE_PLATFORM_WIN32_KHR
#define VK_USE_PLATFORM_WIN32_KHR
#endif
#include <vulkan/vulkan.h>

typedef struct wubumm_vk_ctx wubumm_vk_ctx_t;
typedef struct wubumm_vk_buf wubumm_vk_buf_t;

/* Full buffer struct (shared so callers can sub-allocate via offset). */
struct wubumm_vk_buf {
    VkBuffer buffer;
    VkDeviceMemory memory;
    size_t size;
    /* Size of the PARENT allocation this buffer is a view of. `size` is a length that begins at
     * `offset`, so bounds must be checked against offset + size within `alloc`, never against `size`
     * alone - which silently zeroed copies for any view whose slot base pushed its offset past its
     * own length. Set once at creation and inherited unchanged by every struct-copy view. */
    size_t alloc;
    void *mapped;
    size_t offset;   /* sub-allocation offset within an arena (0 for standalone) */
    size_t arena_cursor;  /* valid only on the arena root: running sub-alloc offset */
    int is_arena;
    void *cuda_ptr;  /* imported device pointer when buffer is CUDA-exported */
};

wubumm_vk_ctx_t *wubumm_vk2_create(void);
void wubumm_vk2_destroy(wubumm_vk_ctx_t *ctx);
const char *wubumm_vk_device_name(wubumm_vk_ctx_t *ctx);
void wubumm_vk_wait(wubumm_vk_ctx_t *ctx);
void wubumm_vk_queue_wait(wubumm_vk_ctx_t *ctx);

/* Buffers */
wubumm_vk_buf_t *wubumm_vk_buf_create(wubumm_vk_ctx_t *ctx, size_t size, int host_visible);
void wubumm_vk_buf_upload(wubumm_vk_ctx_t *ctx, wubumm_vk_buf_t *buf, const void *data, size_t size);
void wubumm_vk_reset_pool(wubumm_vk_ctx_t *ctx);
void wubumm_vk_reset_pool_no_wait(wubumm_vk_ctx_t *ctx);
void wubumm_vk_wait_uploads(wubumm_vk_ctx_t *ctx);
void wubumm_vk_upload_begin(wubumm_vk_ctx_t *ctx);
/* Allocate the staging buffer up-front so it never has to grow (and destroy a
 * buffer that a recording command buffer already references) mid-batch. */
void wubumm_vk_upload_reserve(wubumm_vk_ctx_t *ctx, size_t need);
/* Actual staging capacity, so callers stop guessing a byte budget. Returns the reserved capacity when one exists,
 * otherwise the allocated staging size; 0 before any reserve. */
size_t wubumm_vk_upload_capacity(void);
/* Where an upload's bytes land in staging, so a producer can fill that region itself and the pipe
 * can skip its memcpy (see the staging handoff hook). Read-only. */
size_t wubumm_vk_upload_used(void);
void  *wubumm_vk_upload_base(void);
/* Resolve the readback/copy shader by identity instead of a numeric id: ids are assigned in registration order, so
 * inserting any shader shifts every later one. Four call sites dispatched a literal 42 here and landed on
 * h3_sla_attention_shader (7 buffers) instead of readback (2 buffers) once ids drifted. */
int wubumm_vk_shader_readback(void);
void wubumm_vk_upload_add(wubumm_vk_ctx_t *ctx, wubumm_vk_buf_t *buf, const void *data, size_t size);
/* Upload into a specific byte offset of `buf` (several regions of one buffer). */
void wubumm_vk_upload_add_off(wubumm_vk_ctx_t *ctx, wubumm_vk_buf_t *buf,
                              size_t dst_off, const void *data, size_t size);
/* Tensor cores via VK_KHR_cooperative_matrix (see tools/probe_coopmat.c). */
int  wubumm_vk_has_coopmat(void);
int  wubumm_vk_buf_zero(wubumm_vk_ctx_t *ctx, wubumm_vk_buf_t *buf, size_t bytes);

/* TAE-H3 2D conv (3x3, zero padding, no dilation) on NCHW float planes.
 * wgt must be pre-packed as [tap][co] with tap = (i*k + ky)*k + kx.
 * bias must still be a valid (>= 4 byte) buffer when has_bias == 0; it is not read.
 * Returns 0 on success. */
int  wubumm_vk_conv2d_tae(wubumm_vk_ctx_t *ctx, wubumm_vk_buf_t *out,
                          wubumm_vk_buf_t *in, wubumm_vk_buf_t *wgt, wubumm_vk_buf_t *bias,
                          uint32_t ci, uint32_t co, uint32_t k, uint32_t h, uint32_t w,
                          uint32_t has_bias);

/* Same conv, shared-memory tiled (16x16 spatial tile, 4 output channels per workgroup).
 * Requires k == 3 and co % 4 == 0; returns -2 when the caller must use the plain kernel. */
int  wubumm_vk_conv2d_tae_tiled(wubumm_vk_ctx_t *ctx, wubumm_vk_buf_t *out,
                                wubumm_vk_buf_t *in, wubumm_vk_buf_t *wgt, wubumm_vk_buf_t *bias,
                                uint32_t ci, uint32_t co, uint32_t k, uint32_t h, uint32_t w,
                                uint32_t has_bias);

/* 8-in / 8-out channel variant: 2*ci/8 barriers instead of 2*ci, 8 FMAs per shared load.
 * Requires k == 3, ci % 8 == 0, co % 8 == 0; returns -2 otherwise. */
int  wubumm_vk_conv2d_tae_tiled8(wubumm_vk_ctx_t *ctx, wubumm_vk_buf_t *out,
                                 wubumm_vk_buf_t *in, wubumm_vk_buf_t *wgt, wubumm_vk_buf_t *bias,
                                 uint32_t ci, uint32_t co, uint32_t k, uint32_t h, uint32_t w,
                                 uint32_t has_bias);

/* TAE elementwise/resample: 0 relu, 1 clamp(tanh x/3*3), 2 upsample2 nearest, 3 add,
 * 4 add+relu. b is unread for modes 0-2. Mirrors src/tae_decode.c exactly. */
int  wubumm_vk_tae_op(wubumm_vk_ctx_t *ctx, wubumm_vk_buf_t *out, wubumm_vk_buf_t *a,
                      wubumm_vk_buf_t *b, uint32_t mode, uint32_t n,
                      uint32_t c, uint32_t h, uint32_t w);
/* GPU AdaLN row replication: replaces the CPU h3_fill_bcast (18.5 MB host fill + upload per
 * call, 6 calls per block). rows is a 3*hidden buffer of {video, text, audio}. */
int  wubumm_vk_rot_x_f16(wubumm_vk_ctx_t *ctx, wubumm_vk_buf_t *src_f32, wubumm_vk_buf_t *dst_f16,
                         uint32_t rows, uint32_t cols);
int  wubumm_vk_dequant_i8_f16(wubumm_vk_ctx_t *ctx, wubumm_vk_buf_t *src_i8,
                              wubumm_vk_buf_t *scales, wubumm_vk_buf_t *dst_f16,
                              uint32_t count, uint32_t cols);
int  wubumm_vk_bcast_rows(wubumm_vk_ctx_t *ctx, wubumm_vk_buf_t *rows, wubumm_vk_buf_t *dst,
                          uint32_t hidden, uint32_t total_tokens, uint32_t text_len,
                          uint32_t mid_end);
int  wubumm_vk_f32_to_f16(wubumm_vk_ctx_t *ctx, wubumm_vk_buf_t *dst_f16,
                          wubumm_vk_buf_t *src_f32, uint32_t n);
int  wubumm_vk_gemm_coopmat(wubumm_vk_ctx_t *ctx, wubumm_vk_buf_t *c_f32,
                            wubumm_vk_buf_t *a_f16, wubumm_vk_buf_t *w_f16,
                            uint32_t M, uint32_t N, uint32_t K, int zero_c);
int  wubumm_vk_gemm_coopmat_nv(wubumm_vk_ctx_t *ctx, wubumm_vk_buf_t *c_f32,
                               wubumm_vk_buf_t *a_f16, wubumm_vk_buf_t *w_f16,
                               uint32_t M, uint32_t N, uint32_t K, int zero_c);
int  wubumm_vk_gemm_coopmat_smem(wubumm_vk_ctx_t *ctx, wubumm_vk_buf_t *c_f32,
                                 wubumm_vk_buf_t *a_f16, wubumm_vk_buf_t *w_f16,
                                 uint32_t M, uint32_t N, uint32_t K, int zero_c);
int  wubumm_vk_gemm_coopmat_warp4(wubumm_vk_ctx_t *ctx, wubumm_vk_buf_t *c_f32,
                                  wubumm_vk_buf_t *a_f16, wubumm_vk_buf_t *w_f16,
                                  uint32_t M, uint32_t N, uint32_t K, int zero_c);
int  wubumm_vk_gemm_coopmat_v5(wubumm_vk_ctx_t *ctx, wubumm_vk_buf_t *c_f32,
                               wubumm_vk_buf_t *a_f16, wubumm_vk_buf_t *w_f16,
                               uint32_t M, uint32_t N, uint32_t K, int zero_c);
void wubumm_vk_gemm_force(int v);   /* 0 auto, 1 force v6, 2 force v9 (bench only) */
/* int8 cooperative-matrix GEMM (source: src/vulkan/gemm_coopmat_i8.comp). A and W are int8 [M][K] / [N][K]
 * row-major, C is f32 [M][N]. Returns -1 for shapes it cannot tile (M%128, N%128, K%32). */
/* prints every cooperative-matrix (M,N,K,types) tuple the device publishes */
void wubumm_vk_dump_coopmat_props(wubumm_vk_ctx_t *ctx);
/* Reverse of wubumm_vk_shader_name: resolve a registered shader by name so a call site can select
 * a kernel by identity instead of by a positional id that drifts as shaders are added.
 * Returns -1 if no shader has that name. */
int  wubumm_vk_shader_id_by_name(wubumm_vk_ctx_t *ctx, const char *name);
/* Forward direction. This was defined in wubumm_vk2.c and declared ONLY there, so every other
 * translation unit that called it compiled an implicit-int prototype, truncated the returned
 * pointer to 32 bits and then dereferenced the sign-extended result as a string. That is the
 * SIGSEGV at the f16 out_proj site (ASAN: access-violation reading 0xffffffffa38897e0 inside
 * _stdio_common_vfprintf_s, i.e. fprintf's %s). Returns "-" for an unknown id, never NULL. */
const char *wubumm_vk_shader_name(int id);
/* diagnostic: single-tile int8 GEMM writing int32, for isolating muladd from tiling */
/* source-built f16 cooperative-matrix GEMM (src/vulkan/gemm_f16cm.comp), f32 output */
int  wubumm_vk_gemm_f16cm(wubumm_vk_ctx_t *ctx, wubumm_vk_buf_t *c_f32,
                          wubumm_vk_buf_t *a_f16, wubumm_vk_buf_t *w_f16,
                          uint32_t M, uint32_t N, uint32_t K);
int  wubumm_vk_gemm_coopmat_i8_probe(wubumm_vk_ctx_t *ctx, wubumm_vk_buf_t *c_i32,
                                     wubumm_vk_buf_t *a_i8, wubumm_vk_buf_t *w_i8,
                                     uint32_t M, uint32_t N, uint32_t K);
int  wubumm_vk_i8gemm_selftest(wubumm_vk_ctx_t *ctx);
int  wubumm_vk_quant_act_i8(wubumm_vk_ctx_t *ctx, wubumm_vk_buf_t *q_i8, wubumm_vk_buf_t *s_f32,
                              wubumm_vk_buf_t *x_f16, uint32_t M, uint32_t K);
int  wubumm_vk_gemm_coopmat_i8(wubumm_vk_ctx_t *ctx, wubumm_vk_buf_t *c_f32,
                               wubumm_vk_buf_t *a_i8, wubumm_vk_buf_t *w_i8,
                               uint32_t M, uint32_t N, uint32_t K);
/* per-row x per-column scale epilogue applied in place to an int8 GEMM result */
/* diagnostic: int8 SSBO read at a large grid (no coopmat, no int8 arithmetic) */
int  wubumm_vk_i8ssbo_probe(wubumm_vk_ctx_t *ctx, wubumm_vk_buf_t *out_i32,
                            wubumm_vk_buf_t *a_i8, uint32_t n);
int  wubumm_vk_gemm_scale_rowcol(wubumm_vk_ctx_t *ctx, wubumm_vk_buf_t *c_f32,
                                 wubumm_vk_buf_t *sr_f32, wubumm_vk_buf_t *sc_f32,
                                 uint32_t M, uint32_t N);
int  wubumm_vk_gemm_coopmat_v6(wubumm_vk_ctx_t *ctx, wubumm_vk_buf_t *c_f32,
                               wubumm_vk_buf_t *a_f16, wubumm_vk_buf_t *w_f16,
                               uint32_t M, uint32_t N, uint32_t K);
/* v9 is selected through wubumm_vk_gemm_coopmat_v6 with H3_CMAT_V9=1; there is no
 * separate entry point because the callers and the precision contract are identical. */

/* int8/int4 weight-only cooperative-matrix GEMMs. A is f16 in every one of them; the weight
 * buffer differs only in packing (int4 = 8 nibbles per uint32, low nibble = even column).
 * These had no prototypes until now, so callers were relying on an implicit declaration -
 * exactly the kind of thing that silently changes meaning when a parameter is added. */
int  wubumm_vk_gemm_cmat_i8raw(wubumm_vk_ctx_t *ctx, wubumm_vk_buf_t *c_f32,
                               wubumm_vk_buf_t *a_f16, wubumm_vk_buf_t *w_i8,
                               wubumm_vk_buf_t *scale, uint32_t M, uint32_t N, uint32_t K,
                               uint32_t scale_row_offset);
int  wubumm_vk_gemm_cmat_i4raw(wubumm_vk_ctx_t *ctx, wubumm_vk_buf_t *c_f32,
                               wubumm_vk_buf_t *a_f16, wubumm_vk_buf_t *w_i4,
                               wubumm_vk_buf_t *scale, uint32_t M, uint32_t N, uint32_t K,
                               uint32_t scale_row_offset);
/* group-wise int4: scale is [N, NG], NG = K/G, G%32==0. G=64 measured best (4.5 bits/weight). */
int  wubumm_vk_gemm_cmat_i4g(wubumm_vk_ctx_t *ctx, wubumm_vk_buf_t *c_f32,
                             wubumm_vk_buf_t *a_f16, wubumm_vk_buf_t *w_i4,
                             wubumm_vk_buf_t *scale, uint32_t M, uint32_t N, uint32_t K,
                             uint32_t scale_row_offset, uint32_t G);
void wubumm_vk_upload_end(wubumm_vk_ctx_t *ctx);
void wubumm_vk_buf_upload_nowait(wubumm_vk_ctx_t *ctx, wubumm_vk_buf_t *buf, const void *data, size_t size);
void wubumm_vk_upload_batch2_begin(wubumm_vk_ctx_t *ctx);
void wubumm_vk_upload_batch2_add(wubumm_vk_ctx_t *ctx, wubumm_vk_buf_t *buf, const void *data, size_t size);
void wubumm_vk_upload_batch2_flush(wubumm_vk_ctx_t *ctx);
void wubumm_vk_buf_download(wubumm_vk_ctx_t *ctx, wubumm_vk_buf_t *buf, void *data, size_t size);
void wubumm_vk_buf_copy(wubumm_vk_ctx_t *ctx, wubumm_vk_buf_t *dst, wubumm_vk_buf_t *src, size_t size);
void wubumm_vk_buf_destroy(wubumm_vk_ctx_t *ctx, wubumm_vk_buf_t *buf);

/* Create a device-local buffer whose memory is exportable to CUDA (Win32). */
wubumm_vk_buf_t *wubumm_vk_buf_create_exported(wubumm_vk_ctx_t *ctx, size_t size);
/* Export an already-created exported buffer as a Win32 NT handle. */
void *wubumm_vk_buf_export_win32(wubumm_vk_ctx_t *ctx, wubumm_vk_buf_t *buf);

/* Upload batching: record multiple buffer copies into one command buffer, submit once.
 * Use: wubumm_vk_upload_batch_begin(ctx) -> Nx wubumm_vk_upload_batch_add() -> wubumm_vk_upload_batch_flush() */
void wubumm_vk_upload_batch_begin(wubumm_vk_ctx_t *ctx);
void wubumm_vk_upload_batch_add(wubumm_vk_ctx_t *ctx, wubumm_vk_buf_t *buf, const void *data, size_t size);
void wubumm_vk_upload_batch_flush(wubumm_vk_ctx_t *ctx);

/* F16 -> F32 widen on the GPU. Upload F16 weights (half the bytes) and widen
 * into the F32 GEMM buffer instead of converting on the CPU. */
int wubumm_vk_widen_f16(wubumm_vk_ctx_t *ctx, wubumm_vk_buf_t *src_f16,
                        wubumm_vk_buf_t *dst_f32, uint32_t n_elems,
                        uint32_t src_elem_off, uint32_t dst_elem_off);

/* Generic dispatch */
/* Dispatch accounting + per-dispatch phase timings (ms, cumulative since last reset). */
void wubumm_vk_probe_copy_async(wubumm_vk_ctx_t *ctx, size_t bytes);
/* R2X: stage block weights on the prefetch thread, replay them as pure DMA. */
extern int wubumm_vk_r2x_mode;   /* 0 immediate, 1 stage, 2 replay */
/* Host-memory import: DMA straight out of a CPU mapping (the page-cached checkpoint). */
extern int wubumm_vk_hostimp_on;
void wubumm_vk_hostimp_set_alignment(uint64_t a);
uint64_t wubumm_vk_hostimp_alignment(void);
int  wubumm_vk_hostimp_count(void);
int  wubumm_vk_probe_hostimp(wubumm_vk_ctx_t *ctx, size_t bytes);
const wubumm_vk_buf_t *wubumm_vk_hostimp_get(wubumm_vk_ctx_t *ctx, const void *ptr,
                                             size_t size, size_t *head_out);
int  wubumm_vk_r2x_reserve(wubumm_vk_ctx_t *ctx, size_t bytes);
void wubumm_vk_r2x_set_parity(int parity);
void wubumm_vk_r2x_stage_begin(int parity);
int  wubumm_vk_r2x_stage_add(wubumm_vk_buf_t *dst, size_t dst_off, const void *data, size_t size);
void wubumm_vk_r2x_stage_end(int parity);
int  wubumm_vk_r2x_stage_ready(int parity);
int  wubumm_vk_r2x_replay(wubumm_vk_ctx_t *ctx, int parity);
/* Which slot the write side filled for a parity - the read side must use this, not its own guess. */
void wubumm_vk_r2x_set_slot(int slot);
int  wubumm_vk_r2x_get_slot(int parity);
int  wubumm_vk_r2x_wait(int parity);
int  wubumm_vk_r2x_chunked(int parity);
/* Set by the caller before a block: the hive byte range that block may read. */
#if defined(_MSC_VER)
extern __declspec(thread) size_t wubumm_audit_lo, wubumm_audit_hi;
extern __declspec(thread) int    wubumm_audit_on;
#else
extern _Thread_local size_t wubumm_audit_lo, wubumm_audit_hi;
extern _Thread_local int    wubumm_audit_on;
#endif
int  wubumm_vk_dispatch_count(void);
void wubumm_vk_dispatch_count_reset(void);
double wubumm_vk_dp_desc(void);
double wubumm_vk_dp_rec(void);
double wubumm_vk_dp_sub(void);
double wubumm_vk_dp_wait(void);
double wubumm_vk_dp_clean(void);
/* Device-side per-shader ledger (H3_VK_TIME=1). Printed automatically at exit. */
void   wubumm_vk_prof_report(void);
void wubumm_vk_dp_reset(void);

/* How many storage buffers a registered shader's descriptor set declares. Callers hard-code
 * shader ids taken from the registration order in wubumm_vk2.c; that order has silently
 * drifted before (id 36 became the 7-buffer SLA attention, so every int8 GEMM dispatch was
 * rejected and the block ran on stale buffers). Verify the id you are about to use. */
uint32_t wubumm_vk_shader_buffers(wubumm_vk_ctx_t *ctx, int shader_id);

/* 1 = a dispatch whose buffer count does not match the registered descriptor set aborts the
 * process instead of returning -1 into callers that ignore it. Turn on in any engine that writes
 * an artifact, so a drifted shader id can never ship a silently-uncomputed result. */
void wubumm_vk_set_strict(int on);

/* Resolve a shader by the name of its SPIR-V variable at registration ("gemm_i8_tiled_shader",
 * "h3_rmsnorm3_shader", ...). -1 if not registered. Use this instead of a numeric id: the ids are
 * a positional index into the registration block and drift whenever a shader is added. */
int wubumm_vk_shader_id(wubumm_vk_ctx_t *ctx, const char *name);

/* Fused INT8 dequant + register-blocked GEMM: C[M,N] = A[M,K] * (B[N,K]*scale[N])^T with B packed
 * 4 int8 per uint32. Resolves gemm_i8_rb by name. Returns 0 on success, <0 on error. */
int wubumm_vk_gemm_i8_rb(wubumm_vk_ctx_t *ctx, wubumm_vk_buf_t *a_f32, wubumm_vk_buf_t *b_packed,
                         wubumm_vk_buf_t *scale, wubumm_vk_buf_t *c_f32,
                         uint32_t M, uint32_t N, uint32_t K);

/* Fused INT8 dequant + ConvRot inverse on the GPU: packed int8 * per-row scale, then the exact
 * wubumm_convrot_group256 transform (4-point butterfly, strides {64,16,4,1}, 0.5 per stage).
 * Resolves convrot_i8_f16 by name. k must be a multiple of 256; returns -1 otherwise. */
int wubumm_vk_convrot_i8_f16(wubumm_vk_ctx_t *ctx, wubumm_vk_buf_t *i8_packed,
                             wubumm_vk_buf_t *scale, wubumm_vk_buf_t *out_f16,
                             uint32_t src_byte_offset, uint32_t dst_elem_offset,
                             uint32_t row_stride_bytes, uint32_t rows, uint32_t k,
                             uint32_t scale_row_offset, uint32_t rot);
int wubumm_vk_convrot_i8_f32(wubumm_vk_ctx_t *ctx, wubumm_vk_buf_t *i8_packed,
                             wubumm_vk_buf_t *scale, wubumm_vk_buf_t *out_f32,
                             uint32_t src_byte_offset, uint32_t dst_elem_offset,
                             uint32_t row_stride_bytes, uint32_t rows, uint32_t k,
                             uint32_t scale_row_offset, uint32_t rot);
int wubumm_vk_dispatch(wubumm_vk_ctx_t *ctx, int shader_id,
                       wubumm_vk_buf_t **buffers, int n_buffers,
                       const uint32_t *push_constants, uint32_t push_count,
                       uint32_t gx, uint32_t gy, uint32_t gz);

/* ---- Persistent arena pool (zero vkAllocateMemory per sub-allocation) ---- */
/* Create a reusable device-local arena. wubumm_vk_arena_suballoc() hands out
 * offset ranges within it; get_arena_buf() wraps one as a wubumm_vk_buf_t.
 * No Vulkan allocation happens after create — only offset bookkeeping. */
wubumm_vk_buf_t *wubumm_vk_arena_create(wubumm_vk_ctx_t *ctx, size_t size, int host_visible);
wubumm_vk_buf_t *wubumm_vk_arena_suballoc(wubumm_vk_ctx_t *ctx, wubumm_vk_buf_t *arena,
                                          size_t size, size_t align);
void wubumm_vk_arena_slice_free(wubumm_vk_ctx_t *ctx, wubumm_vk_buf_t *slice);
void wubumm_vk_arena_reset(wubumm_vk_buf_t *arena);
void wubumm_vk_arena_destroy(wubumm_vk_ctx_t *ctx, wubumm_vk_buf_t *arena);

/* ---- Batched dispatch recorder (one command buffer, many dispatches, ONE submit) ----
 * Records N dispatches into a single command buffer and submits once.
 * Massively cuts per-kernel API overhead (the real flow-model bottleneck). */
typedef struct wubumm_vk_batch wubumm_vk_batch_t;
wubumm_vk_batch_t *wubumm_vk_batch_begin(wubumm_vk_ctx_t *ctx);
void wubumm_vk_batch_add(wubumm_vk_batch_t *b, int shader_id,
                         wubumm_vk_buf_t **buffers, int n_buffers,
                         const uint32_t *push_constants, uint32_t push_count,
                         uint32_t gx, uint32_t gy, uint32_t gz);
int wubumm_vk_batch_submit(wubumm_vk_batch_t *b);  /* submits + waits + frees */

/* Record-mode wrapper: while a record session is open, wubumm_vk_dispatch() RECORDS instead of submitting,
 * so a whole block becomes one command buffer with ONE fence wait. This targets the measured gap between a
 * kernel's standalone time (out-proj 5.08 ms) and its in-block phase time (84.5 ms). Flush before anything
 * that needs results on the host (downloads, readbacks). */
void wubumm_vk_record_begin(wubumm_vk_ctx_t *ctx);
void wubumm_vk_batch_suspend(int off);  /* thread-local: force immediate dispatch on this thread */
void wubumm_vk_record_flush(wubumm_vk_ctx_t *ctx);
void wubumm_vk_batch_abort(wubumm_vk_batch_t *b);  /* frees without submit */

/* `act` = 1 asks for a fused ReLU. `act_done` is set to 1 only if the kernel actually applied
 * it (tiled8w is the only one that can); when 0, the caller must run its own ReLU. Guessing
 * here would silently drop the activation on any shape that falls back to another kernel.
 *
 * TAE kernels with batch support. When `b` is non-NULL the dispatch is RECORDED into that
 * batch (the recorder inserts a barrier after each dispatch, so consecutive passes over the
 * same buffers stay correct) and nothing is submitted. When `b` is NULL they run immediately.
 *
 * Kernel selection lives here rather than in the caller so that the batched and unbatched
 * paths can never drift apart in which shader they pick. */
int wubumm_vk_tae_conv(wubumm_vk_batch_t *b, wubumm_vk_ctx_t *ctx, wubumm_vk_buf_t *out,
                       wubumm_vk_buf_t *in, wubumm_vk_buf_t *wgt, wubumm_vk_buf_t *bias,
                       uint32_t ci, uint32_t co, uint32_t k, uint32_t h, uint32_t w,
                       uint32_t has_bias, uint32_t act, int *act_done);
int wubumm_vk_tae_ops(wubumm_vk_batch_t *b, wubumm_vk_ctx_t *ctx,
                      wubumm_vk_buf_t *out, wubumm_vk_buf_t *a, wubumm_vk_buf_t *bb,
                      uint32_t mode, uint32_t n, uint32_t c, uint32_t h, uint32_t w);

/* Shader IDs */
#define VK_SHADER_GEMM 0
#define VK_SHADER_GEMV 1
#define VK_SHADER_CONV1D 2
#define VK_SHADER_CONV_TRANSPOSE1D 3
#define VK_SHADER_RMSNORM 4
#define VK_SHADER_SOFTMAX 5
#define VK_SHADER_SNAKE 6
#define VK_SHADER_SILU 7
#define VK_SHADER_ELEMENTWISE_MUL 8
#define VK_SHADER_ELEMENTWISE_ADD 9
#define VK_SHADER_LAYERNORM 10
#define VK_SHADER_BF16_READ 11
#define VK_SHADER_ROTARY 12
#define VK_SHADER_ADD_BIAS 13
#define VK_SHADER_ATTENTION 14
#define VK_SHADER_GEMM_BF16 15
#define VK_SHADER_ADALN 16
#define VK_SHADER_SWIGLU 17
#define VK_SHADER_H3_ATTENTION 18
#define VK_SHADER_H3_SILU_MUL 19
#define VK_SHADER_H3_RESIDUAL 20

#ifdef __cplusplus
}
#endif

#endif
