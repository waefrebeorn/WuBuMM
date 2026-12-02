/*
 * wubumm_gemm_gpu.c — device-resident INT8 weight matrices and the f16 tensor-core GEMM that uses
 * them. See wubumm_gemm_gpu.h for the contract and the measured numbers behind the design.
 *
 * The width of the win, restated because it drives every choice in this file: the CPU dequantises
 * and rotates a 385 MB block in 113 ms and then multiplies at 200-382 GFLOP/s; the device widens
 * the same block in one pass and multiplies at 3.4-9.3 TFLOP/s. So both halves of the linear layer
 * move, not just the multiply.
 *
 * Buffer discipline: the three big device buffers (f16 weights, f16 activation, f32 output) live in
 * the handle and grow to the largest token count asked for. A 4-step take re-uses them 4 x 50
 * blocks deep, so the per-call allocation the old code did is gone; the only host traffic is the
 * activation in and the result out, which the caller is already producing.
 */
#define _POSIX_C_SOURCE 200809L
#include "wubumm_gemm_gpu.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define GEMM_GPU_M_TILE 128u   /* the cooperative-matrix row tile; M is padded up to this */

struct wubumm_gemm_w {
    wubumm_vk_ctx_t *vk;
    uint32_t rows;      /* N */
    uint32_t cols;      /* K */
    uint32_t mpad;      /* padded token capacity currently allocated */

    wubumm_vk_buf_t *w_f16;     /* [rows][cols] f16, per-row scale already folded in */
    wubumm_vk_buf_t *a_f32;     /* [mpad][cols] f32, host-visible staging for the activation */
    wubumm_vk_buf_t *a_f16;     /* [mpad][cols] f16, device-side widened activation */
    wubumm_vk_buf_t *c_f32;     /* [mpad][rows] f32, GEMM output */
    float *stage;               /* [mpad][cols] host scratch: never upload from a buffer's own mapping */

    double last_ms;
    double last_gflops;
};

static double gemm_gpu_now_ms(void) {
    struct timespec ts;
#ifdef _MSC_VER
    timespec_get(&ts, TIME_UTC);
#else
    clock_gettime(CLOCK_MONOTONIC, &ts);
#endif
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}

uint32_t wubumm_gemm_gpu_padded_m(uint32_t n_tokens) {
    if (n_tokens == 0) return GEMM_GPU_M_TILE;
    return (n_tokens + GEMM_GPU_M_TILE - 1u) / GEMM_GPU_M_TILE * GEMM_GPU_M_TILE;
}

/* Grow the activation/output buffers to hold `mpad` tokens. Called when the token count changes,
 * which in a take means once per geometry, not once per block. */
static int gemm_gpu_reserve(wubumm_gemm_w_t *w, uint32_t mpad) {
    if (mpad <= w->mpad) return 0;

    if (w->a_f32) { wubumm_vk_buf_destroy(w->vk, w->a_f32); w->a_f32 = NULL; }
    if (w->a_f16) { wubumm_vk_buf_destroy(w->vk, w->a_f16); w->a_f16 = NULL; }
    if (w->c_f32) { wubumm_vk_buf_destroy(w->vk, w->c_f32); w->c_f32 = NULL; }
    free(w->stage); w->stage = NULL;

    const size_t a_elems = (size_t)mpad * w->cols;
    const size_t c_elems = (size_t)mpad * w->rows;
    w->a_f32 = wubumm_vk_buf_create(w->vk, a_elems * sizeof(float), 1);
    w->a_f16 = wubumm_vk_buf_create(w->vk, a_elems * sizeof(uint16_t), 0);
    w->c_f32 = wubumm_vk_buf_create(w->vk, c_elems * sizeof(float), 0);
    w->stage = (float *)calloc(a_elems, sizeof(float));
    if (!w->a_f32 || !w->a_f16 || !w->c_f32 || !w->stage) {
        fprintf(stderr, "GEMM-GPU: buffer allocation failed for mpad=%u rows=%u cols=%u\n",
                mpad, w->rows, w->cols);
        return -1;
    }
    w->mpad = mpad;
    return 0;
}

wubumm_gemm_w_t *wubumm_gemm_w_create(wubumm_vk_ctx_t *vk, const int8_t *w_i8, const float *w_scale,
                                      uint32_t rows, uint32_t cols) {
    if (!vk || !w_i8 || !w_scale || rows == 0 || cols == 0) return NULL;
    if (rows % 16u || cols % 16u) {
        /* Documented so the failure is a sentence and not a device-lost crash downstream. */
        fprintf(stderr, "GEMM-GPU: weight %ux%u is not a multiple of the 16x16 tensor tile\n", rows, cols);
        return NULL;
    }

    wubumm_gemm_w_t *w = (wubumm_gemm_w_t *)calloc(1, sizeof(*w));
    if (!w) return NULL;
    w->vk = vk;
    w->rows = rows;
    w->cols = cols;

    const size_t n = (size_t)rows * cols;
    wubumm_vk_buf_t *src = wubumm_vk_buf_create(vk, n, 0);
    wubumm_vk_buf_t *sc = wubumm_vk_buf_create(vk, (size_t)rows * sizeof(float), 0);
    w->w_f16 = wubumm_vk_buf_create(vk, n * sizeof(uint16_t), 0);
    if (!src || !sc || !w->w_f16) {
        fprintf(stderr, "GEMM-GPU: weight buffer allocation failed (%zu int8 elems)\n", n);
        if (src) wubumm_vk_buf_destroy(vk, src);
        if (sc) wubumm_vk_buf_destroy(vk, sc);
        if (w->w_f16) wubumm_vk_buf_destroy(vk, w->w_f16);
        free(w);
        return NULL;
    }

    wubumm_vk_buf_upload(vk, src, w_i8, n);
    wubumm_vk_buf_upload(vk, sc, w_scale, (size_t)rows * sizeof(float));
    wubumm_vk_wait(vk);

    /* Row-scaled INT8 -> F16 on the device: the scale lands in the mirror, so the GEMM needs no
     * epilogue and the multiply sees exactly the checkpoint's numbers. */
    const int rc = wubumm_vk_dequant_i8_f16(vk, src, sc, w->w_f16, (uint32_t)n, cols);
    wubumm_vk_wait(vk);
    wubumm_vk_buf_destroy(vk, src);
    wubumm_vk_buf_destroy(vk, sc);

    if (rc != 0) {
        fprintf(stderr, "GEMM-GPU: dequant_i8_f16 failed rc=%d (%ux%u)\n", rc, rows, cols);
        wubumm_vk_buf_destroy(vk, w->w_f16);
        free(w);
        return NULL;
    }
    return w;
}

void wubumm_gemm_w_free(wubumm_gemm_w_t *w) {
    if (!w) return;
    if (w->w_f16) wubumm_vk_buf_destroy(w->vk, w->w_f16);
    if (w->a_f32) wubumm_vk_buf_destroy(w->vk, w->a_f32);
    if (w->a_f16) wubumm_vk_buf_destroy(w->vk, w->a_f16);
    if (w->c_f32) wubumm_vk_buf_destroy(w->vk, w->c_f32);
    free(w->stage);
    free(w);
}

int wubumm_gemm_gpu_widen_a(wubumm_gemm_w_t *w, wubumm_vk_buf_t *dst_f16, const float *a_f32,
                           uint32_t n_tokens) {
    if (!w || !dst_f16 || !a_f32 || n_tokens == 0) return -1;
    if (gemm_gpu_reserve(w, wubumm_gemm_gpu_padded_m(n_tokens)) != 0) return -1;

    /* Zero the pad rows so nothing from the previous call leaks into the tile. */
    const size_t row_bytes = (size_t)w->cols * sizeof(float);
    memset(w->stage, 0, (size_t)w->mpad * row_bytes);
    memcpy(w->stage, a_f32, (size_t)n_tokens * row_bytes);

    wubumm_vk_buf_upload(w->vk, w->a_f32, w->stage, (size_t)w->mpad * row_bytes);
    const int rc = wubumm_vk_f32_to_f16(w->vk, w->a_f16, w->a_f32, w->mpad * w->cols);
    wubumm_vk_buf_copy(w->vk, dst_f16, w->a_f16, (size_t)n_tokens * w->cols * sizeof(uint16_t));
    wubumm_vk_wait(w->vk);
    return rc;
}

int wubumm_gemm_gpu_run_dev(wubumm_gemm_w_t *w, wubumm_vk_buf_t *a_f16_dev,
                            wubumm_vk_buf_t *c_f32_dev, uint32_t n_tokens) {
    if (!w || !a_f16_dev || !c_f32_dev || n_tokens == 0) return -1;
    const uint32_t mpad = wubumm_gemm_gpu_padded_m(n_tokens);
    const double t0 = gemm_gpu_now_ms();
    const int rc = wubumm_vk_gemm_coopmat_v6(w->vk, c_f32_dev, a_f16_dev, w->w_f16, mpad, w->rows, w->cols);
    wubumm_vk_wait(w->vk);
    const double ms = gemm_gpu_now_ms() - t0;
    w->last_ms = ms;
    w->last_gflops = ms > 0 ? (2.0 * (double)mpad * (double)w->rows * (double)w->cols / (ms * 1e6)) : 0.0;
    return rc;
}

int wubumm_gemm_gpu_run(wubumm_gemm_w_t *w, const float *a_f32, float *c_f32, uint32_t n_tokens) {
    if (!w || !a_f32 || !c_f32 || n_tokens == 0) return -1;
    if (gemm_gpu_reserve(w, wubumm_gemm_gpu_padded_m(n_tokens)) != 0) return -1;

    /* Stage, widen and multiply. The staging copy is the only place the host touches the
     * activation; everything after it is device work. */
    const size_t row_bytes = (size_t)w->cols * sizeof(float);
    memset(w->stage, 0, (size_t)w->mpad * row_bytes);
    memcpy(w->stage, a_f32, (size_t)n_tokens * row_bytes);
    wubumm_vk_buf_upload(w->vk, w->a_f32, w->stage, (size_t)w->mpad * row_bytes);
    if (wubumm_vk_f32_to_f16(w->vk, w->a_f16, w->a_f32, w->mpad * w->cols) != 0) return -2;

    const double t0 = gemm_gpu_now_ms();
    const int rc = wubumm_vk_gemm_coopmat_v6(w->vk, w->c_f32, w->a_f16, w->w_f16, w->mpad, w->rows, w->cols);
    wubumm_vk_wait(w->vk);
    const double ms = gemm_gpu_now_ms() - t0;
    w->last_ms = ms;
    w->last_gflops = ms > 0 ? (2.0 * (double)w->mpad * (double)w->rows * (double)w->cols / (ms * 1e6)) : 0.0;
    if (rc != 0) return rc;

    wubumm_vk_buf_download(w->vk, w->c_f32, c_f32, (size_t)n_tokens * (size_t)w->rows * sizeof(float));
    wubumm_vk_wait(w->vk);
    return 0;
}

double wubumm_gemm_gpu_last_ms(const wubumm_gemm_w_t *w) { return w ? w->last_ms : 0.0; }
double wubumm_gemm_gpu_last_gflops(const wubumm_gemm_w_t *w) { return w ? w->last_gflops : 0.0; }
