/*
 * wubumm_matmul_gpu.c — GPU-accelerated matmul dispatch.
 *
 * When a GPU context is active, wubumm_gemv_f32 dispatches to Vulkan.
 * Otherwise falls back to CPU AVX2.
 *
 * Usage: call wubumm_gpu_init() once to enable GPU, wubumm_gpu_shutdown() to cleanup.
 */
#include "wubumm_matmul.h"
#include "wubumm_gpu.h"
#include <stdlib.h>
#include <string.h>

static wubumm_gpu_t *g_gpu = NULL;

void wubumm_gpu_init(void) {
    if (!g_gpu) {
        g_gpu = wubumm_gpu_create();
    }
}

void wubumm_gpu_shutdown(void) {
    if (g_gpu) {
        wubumm_gpu_destroy(g_gpu);
        g_gpu = NULL;
    }
}

int wubumm_gpu_is_active(void) {
    return g_gpu && wubumm_gpu_available(g_gpu);
}

/* Override wubumm_gemv_f32 to dispatch to GPU for large matrices */
void wubumm_gemv_f32_gpu(const float *W, const float *x, float *y, long M, long K) {
    if (g_gpu && wubumm_gpu_available(g_gpu) && M >= 64 && K >= 64) {
        if (wubumm_gpu_gemv(g_gpu, W, x, y, (int)M, (int)K) == 0)
            return;
    }
    /* Fallback to CPU */
    wubumm_gemv_f32(W, x, y, M, K);
}

/* GPU-accelerated batch GEMV: y[rows,D] = X[rows,D] * W[D,D]^T (for attention) */
void wubumm_gemv_batch_f32_gpu(const float *W, const float *X, float *Y, long rows, long D) {
    if (g_gpu && wubumm_gpu_available(g_gpu) && rows >= 16 && D >= 64) {
        /* Treat as GEMM: Y[rows,D] = X[rows,D] * W[D,D] (where W is transposed) */
        /* For now, fall back to CPU for batch gemv */
    }
    /* CPU fallback: process each row */
    for (long r = 0; r < rows; r++) {
        wubumm_gemv_f32(W, X + r * D, Y + r * D, D, D);
    }
}
