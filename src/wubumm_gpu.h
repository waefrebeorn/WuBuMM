/*
 * wubumm_gpu.h — WuBuMM GPU dispatch layer.
 *
 * Transparent GPU acceleration for all compute-hot functions.
 * Falls back to CPU if no GPU is available.
 */
#ifndef WUBUMM_GPU_H
#define WUBUMM_GPU_H

#ifdef __cplusplus
extern "C" {
#endif

#include <stdint.h>

/* Opaque Vulkan buffer handle (defined in wubumm_vk2.h). */
typedef struct wubumm_vk_buf wubumm_vk_buf_t;

typedef struct wubumm_gpu wubumm_gpu_t;

wubumm_gpu_t *wubumm_gpu_create(void);
void wubumm_gpu_destroy(wubumm_gpu_t *g);
int wubumm_gpu_available(wubumm_gpu_t *g);
struct wubumm_vk_ctx *wubumm_gpu_get_vk(wubumm_gpu_t *g);  /* access raw VK context for direct dispatch */
/* Access the persistent activation arena (device-local) for sub-allocation. */
wubumm_vk_buf_t *wubumm_gpu_act_arena(wubumm_gpu_t *g);
double wubumm_gpu_time(wubumm_gpu_t *g);  /* high-res timer for profiling */

/* GEMM: C[M,K] = A[M,N] * B[N,K] (row-major) */
int wubumm_gpu_gemm(wubumm_gpu_t *g, const float *A, const float *B, float *C,
                    int M, int N, int K);

/* GEMM with BF16 weights: C[M,N] = A[M,K] (F32) * B[N,K] (BF16) */
int wubumm_gpu_gemm_bf16(wubumm_gpu_t *g, const float *A, const uint16_t *B_bf16, float *C, int M, int K, int N);
int wubumm_gpu_gemm_dev(wubumm_gpu_t *g, wubumm_vk_buf_t *a_dev, wubumm_vk_buf_t *b_dev,
                        wubumm_vk_buf_t *c_dev, int M, int N, int K);

/* GEMV: y[M] = W[M,K] * x[K] (row-major weights) */
int wubumm_gpu_gemv(wubumm_gpu_t *g, const float *W, const float *x, float *y,
                    int M, int K);

/* RMSNorm: Y[rows,D] = X[rows,D] * Weight[D] / RMS(X[rows,D]) */
int wubumm_gpu_rmsnorm(wubumm_gpu_t *g, const float *X, const float *Weight, float *Y,
                       int rows, int D, float eps);

/* Softmax: Y[rows,L] = softmax(X[rows,L]) */
int wubumm_gpu_softmax(wubumm_gpu_t *g, const float *X, float *Y, int rows, int L);

/* Conv1D: Y[out_ch,T] = conv1d(X[in_ch,T], W[out_ch,in_ch,k], B[out_ch]) */
int wubumm_gpu_conv1d(wubumm_gpu_t *g, const float *X, const float *W, const float *B,
                      float *Y, int out_ch, int in_ch, int T, int k_size, int pad);

/* Element-wise multiply: Y[n] = A[n] * B[n] */
int wubumm_gpu_mul(wubumm_gpu_t *g, const float *A, const float *B, float *Y, int n);

/* Element-wise add: Y[n] = A[n] + B[n] (residual) */
int wubumm_gpu_add(wubumm_gpu_t *g, const float *A, const float *B, float *Y, int n);

/* LayerNorm: Y[rows,D] = (X-mean)/std * Weight + Bias (matches CPU layernorm) */
int wubumm_gpu_layernorm(wubumm_gpu_t *g, const float *X, const float *Weight, const float *Bias,
                         float *Y, int rows, int D, float eps);

/* SiLU activation: Y[n] = X[n] * sigmoid(X[n]) */
int wubumm_gpu_silu(wubumm_gpu_t *g, const float *X, float *Y, int n);

/* Snake activation: Y[n] = X[n] + (1/alpha) * sin(alpha*X[n])^2 */
int wubumm_gpu_snake(wubumm_gpu_t *g, const float *X, float alpha, float *Y, int n);

/* Attention: O = softmax(Q @ K^T / sqrt(d_k)) @ V */
/* Q, K, V, O are all [len, heads*head_dim] row-major */
int wubumm_gpu_attention(wubumm_gpu_t *g, const float *Q, const float *K, const float *V,
                         float *O, int len, int heads, int head_dim);

#ifdef __cplusplus
}
#endif

#endif
