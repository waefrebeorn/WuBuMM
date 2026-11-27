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

#include <vulkan/vulkan.h>

#ifdef __cplusplus
extern "C" {
#endif

#include <stdint.h>

typedef struct wubumm_vk_ctx wubumm_vk_ctx_t;
typedef struct wubumm_vk_buf wubumm_vk_buf_t;

/* Full struct definitions (for direct access in performance-critical code) */
struct wubumm_vk_buf {
    VkBuffer buffer;
    VkDeviceMemory memory;
    size_t size;
    void *mapped;  /* non-NULL if host-visible */
};

struct wubumm_vk_ctx {
    VkInstance instance;
    VkPhysicalDevice physical;
    VkDevice device;
    VkQueue queue;
    uint32_t queue_family;
    VkCommandPool cmd_pool;
    VkDescriptorPool desc_pool;
    VkPipelineLayout gemm_layout;
    VkPipeline gemm_pipeline;
    VkPipelineLayout gemv_layout;
    VkPipeline gemv_pipeline;
    VkPipeline dequant_pipeline;
    VkDescriptorSetLayout set_layout;
    char device_name[256];
};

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

/* Dequantize INT8 → FP32 on GPU: data_fp32[i] = (float)data_i8[i] * scales[i/cols] */
int wubumm_vk_dequant(wubumm_vk_ctx_t *ctx,
                       wubumm_vk_buf_t *data_i8, wubumm_vk_buf_t *scales,
                       wubumm_vk_buf_t *data_fp32,
                       int rows, int cols);

/* Fast upload using persistent staging buffer (no malloc/free per call). */
void wubumm_vk_buf_upload_fast(wubumm_vk_ctx_t *ctx, wubumm_vk_buf_t *stg,
                                wubumm_vk_buf_t *dst, const void *data, size_t size);

/* Wait for a fence and destroy it. */
void wubumm_vk_wait_fence(wubumm_vk_ctx_t *ctx, VkFence fence);

/* Batch upload multiple CPU buffers to GPU in a single submit.
 * srcs[i] → dsts[i] for i in [0,n). stg must be >= max(sizes). */
void wubumm_vk_batch_upload(wubumm_vk_ctx_t *ctx, wubumm_vk_buf_t *stg,
                             const void **srcs, wubumm_vk_buf_t **dsts, size_t *sizes, int n);

/* Batch dequantize: run N INT8→FP32 dequantizes in a single submit.
 * i8_bufs[i], scale_bufs[i] → fp32_bufs[i] for rows[i]×cols[i]. */
void wubumm_vk_batch_dequant(wubumm_vk_ctx_t *ctx,
                              wubumm_vk_buf_t **i8_bufs, wubumm_vk_buf_t **scale_bufs,
                              wubumm_vk_buf_t **fp32_bufs, int *rows, int *cols, int n);

/* Batched GEMM: execute multiple GEMMs in a single command buffer submission.
 * This eliminates per-GEMM sync overhead — critical for H3's 350 GEMMs/step. */
typedef struct {
    wubumm_vk_buf_t *a, *b, *c;
    int M, N, K;
} wubumm_vk_gemm_op_t;

int wubumm_vk_gemm_batch(wubumm_vk_ctx_t *ctx, const wubumm_vk_gemm_op_t *ops, int n_ops);


/* Async variants: submit without wait, return VkFence for synchronization.
 * Wait with vkWaitForFences(1, &fence, VK_TRUE, UINT64_MAX), then vkDestroyFence. */

VkFence wubumm_vk_batch_upload_async(wubumm_vk_ctx_t *ctx, wubumm_vk_buf_t *stg,
                                      const void **srcs, wubumm_vk_buf_t **dsts,
                                      size_t *sizes, int n);

VkFence wubumm_vk_batch_dequant_async(wubumm_vk_ctx_t *ctx,
        wubumm_vk_buf_t **i8_bufs, wubumm_vk_buf_t **scale_bufs,
        wubumm_vk_buf_t **fp32_bufs, int *rows, int *cols, int n);

VkFence wubumm_vk_gemm_batch_async(wubumm_vk_ctx_t *ctx, const wubumm_vk_gemm_op_t *ops, int n_ops);

#ifdef __cplusplus
}
#endif

#endif /* WUBUMM_VK_H */
