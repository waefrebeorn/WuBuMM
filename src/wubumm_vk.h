/*
 * wubumm_vk.h — WuBuMM engine: Vulkan compute context for GPU-accelerated GEMM.
 *
 * Self-contained C11 + Vulkan. Provides:
 *   - Vulkan instance/device/queue setup (compute-only queue)
 *   - Buffer management (device-local + host-visible)
 *   - Tiled GEMM compute pipeline (FP32, 16x16 tile, shared memory)
 *   - Gemv (matrix-vector) compute pipeline for inference hot path
 *   - Command buffer dispatch + synchronization
 *
 * RTX 2080 Super (Turing sm_75): FP16 tensor cores, 8GB VRAM, compute capability 7.5.
 * We use FP32 shaders for correctness; FP16 can be added later for 2x throughput.
 *
 * Pure C Vulkan API (no C++ headers), Slang shaders compiled to SPIR-V at build time.
 */
#ifndef WUBUMM_VK_H
#define WUBUMM_VK_H

#ifdef __cplusplus
extern "C" {
#endif

#include <stdint.h>

typedef struct wubumm_vk_ctx wubumm_vk_ctx_t;
typedef struct wubumm_vk_buf wubumm_vk_buf_t;

/* Create a Vulkan compute context. Returns NULL on failure. */
wubumm_vk_ctx_t *wubumm_vk_create(void);

/* Destroy context and all associated resources. */
void wubumm_vk_destroy(wubumm_vk_ctx_t *ctx);

/* Create a buffer. size in bytes. usage: 0=storage, 1=uniform. */
wubumm_vk_buf_t *wubumm_vk_buf_create(wubumm_vk_ctx_t *ctx, size_t size, int host_visible);

/* Upload data to buffer. */
void wubumm_vk_buf_upload(wubumm_vk_ctx_t *ctx, wubumm_vk_buf_t *buf, const void *data, size_t size);

/* Download data from buffer. */
void wubumm_vk_buf_download(wubumm_vk_ctx_t *ctx, wubumm_vk_buf_t *buf, void *data, size_t size);

/* Destroy buffer. */
void wubumm_vk_buf_destroy(wubumm_vk_ctx_t *ctx, wubumm_vk_buf_t *buf);

/* Wait for all GPU work to complete. */
void wubumm_vk_wait(wubumm_vk_ctx_t *ctx);

/*
 * Tiled GEMM: C[M,K] = A[M,N] * B[N,K] (all row-major).
 * Dispatches a compute shader with 16x16 work groups.
 * M, N, K are dimensions. All matrices float32.
 */
int wubumm_vk_gemm(wubumm_vk_ctx_t *ctx,
                   wubumm_vk_buf_t *a_buf,  /* [M,N] */
                   wubumm_vk_buf_t *b_buf,  /* [N,K] */
                   wubumm_vk_buf_t *c_buf,  /* [M,K] */
                   int M, int N, int K);

/*
 * Matrix-vector multiply: y[M] = W[M,K] * x[K].
 * Uses the GEMM path with K=1 or a dedicated fast path.
 */
int wubumm_vk_gemv(wubumm_vk_ctx_t *ctx,
                   wubumm_vk_buf_t *w_buf,  /* [M,K] */
                   wubumm_vk_buf_t *x_buf,  /* [K] */
                   wubumm_vk_buf_t *y_buf,  /* [M] */
                   int M, int K);

/* Get human-readable device name. */
const char *wubumm_vk_device_name(wubumm_vk_ctx_t *ctx);

#ifdef __cplusplus
}
#endif

#endif /* WUBUMM_VK_H */
