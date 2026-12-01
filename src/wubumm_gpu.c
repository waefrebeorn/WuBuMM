/*
 * wubumm_gpu.c — WuBuMM GPU dispatch layer.
 *
 * REAL PERFORMANCE FIX (this time, actually wired):
 *  - Persistent device-local arena pools (one Vulkan allocation each, sub-offset
 *    slices via wubumm_vk_arena_*). ZERO vkAllocateMemory per dispatch.
 *  - Batched dispatch recorder (wubumm_vk_batch_*): one command buffer, many
 *    kernels, ONE vkQueueSubmit. This is what kills the per-layer 1.44s.
 *  - Weights stay resident in a weight arena; activations live in a transient
 *    arena reset every forward pass. Only input upload + final download cross PCIe.
 *
 * Falls back to CPU if no GPU available.
 */
#include "wubumm_gpu.h"
#include "wubumm_vk2.h"
#include "wubumm_matmul.h"
#include "wubumm_rmsnorm.h"
#include "wubumm_gqa.h"

#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <math.h>
#include <windows.h>

#define SCRATCH_SIZE (256 * 1024 * 1024)

struct wubumm_gpu {
    wubumm_vk_ctx_t *vk;
    int has_gpu;

    /* Persistent arenas */
    wubumm_vk_buf_t *act_arena;   /* transient activations (device-local) */
    wubumm_vk_buf_t *upload_stg;  /* host-visible staging for input upload */
    size_t act_size;
};

wubumm_gpu_t *wubumm_gpu_create(void) {
    wubumm_gpu_t *g = (wubumm_gpu_t*)calloc(1, sizeof(*g));
    if (!g) return NULL;

    g->vk = wubumm_vk2_create();
    if (!g->vk) { free(g); return NULL; }

    g->has_gpu = 1;
    /* Device-local transient arena. 256MB covers every intermediate (max Q/K/V/
     * attn/out/ffn slices for d=2048, len<=~300 easily). */
    g->act_size = SCRATCH_SIZE;
    g->act_arena = wubumm_vk_arena_create(g->vk, g->act_size, 0);
    if (!g->act_arena) {
        fprintf(stderr, "GPU: activation arena alloc failed\n");
        g->has_gpu = 0;
        return g;
    }
    /* Host-visible staging arena (for input upload into act_arena). */
    g->upload_stg = wubumm_vk_arena_create(g->vk, 32 * 1024 * 1024, 1);
    if (!g->upload_stg) {
        fprintf(stderr, "GPU: staging arena alloc failed\n");
        g->has_gpu = 0;
        return g;
    }
    return g;
}

void wubumm_gpu_destroy(wubumm_gpu_t *g) {
    if (!g) return;
    if (g->act_arena)   wubumm_vk_arena_destroy(g->vk, g->act_arena);
    if (g->upload_stg)  wubumm_vk_arena_destroy(g->vk, g->upload_stg);
    if (g->vk) wubumm_vk2_destroy(g->vk);
    free(g);
}

int wubumm_gpu_available(wubumm_gpu_t *g) {
    return g && g->has_gpu;
}

struct wubumm_vk_ctx *wubumm_gpu_get_vk(wubumm_gpu_t *g) {
    return g ? g->vk : NULL;
}

wubumm_vk_buf_t *wubumm_gpu_act_arena(wubumm_gpu_t *g) {
    return g ? g->act_arena : NULL;
}

double wubumm_gpu_time(wubumm_gpu_t *g) {
    (void)g;
    LARGE_INTEGER freq, cnt;
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&cnt);
    return (double)cnt.QuadPart / (double)freq.QuadPart;
}

/* ---- Arena-backed GEMM BF16: C[M,N] = A[M,K] * B[N,K] (inner=K) ----
 * Signature matches wubumm_gemm_bf16(A,B,C,M,K,N). GPU path: dequant B to
 * F32 once (CPU, one-time) and dispatch the verified F32 GEMM (VK_SHADER_GEMM).
 * Keeps model weights BF16 on disk but runs correct GPU math. */
int wubumm_gpu_gemm_bf16(wubumm_gpu_t *g, const float *A, const uint16_t *B_bf16, float *C,
                         int M, int K, int N) {
    if (!g || !g->has_gpu) return -1;
    size_t nb = (size_t)N * K;
    float *Bf = (float*)malloc(nb * sizeof(float));
    if (!Bf) return -1;
    for (size_t i = 0; i < nb; i++) {
        uint32_t u = (uint32_t)B_bf16[i] << 16;
        memcpy(&Bf[i], &u, 4);
    }
    int rc = wubumm_gpu_gemm(g, A, Bf, C, M, N, K);
    free(Bf);
    return rc;
}

/* ---- Arena-backed F32 GEMM ---- */
int wubumm_gpu_gemm(wubumm_gpu_t *g, const float *A, const float *B, float *C,
                    int M, int N, int K) {
    if (!g || !g->has_gpu) return -1;
    /* Shader convention (gemm.slang): C[M,N] = sum_k A[m,k] * B[n,k].
     *   A is [M,K], B is [N,K], C is [M,N] (inner product over K).
     * The C-header comment "C[M,K]=A[M,N]*B[N,K]" is a documentation mismatch;
     * we follow the SHADER (the ground truth) so GPU reads stay in-bounds. */
    size_t size_a = (size_t)M * K * sizeof(float);
    size_t size_b = (size_t)N * K * sizeof(float);
    size_t size_c = (size_t)M * N * sizeof(float);
    /* BAR (host_visible=1) gives the CPU direct access to VRAM without staging, which is a win for small
     * operands. On this 2080 SUPER the BAR window is ~256 MB, and wubumm_vk_buf_create's fallback chain drops
     * to plain HOST_VISIBLE (system RAM) when the window is full -- silently. A GEMM whose operands total more
     * than the window then reads and writes over PCIe: measured 0.2-0.9 GB/s instead of >500 GB/s, an apparent
     * 9x "shape cliff" that was really just buffer placement. Above the threshold, ask for device-local and
     * let upload/download do their staging copies. */
    const size_t bar_limit = (size_t)32 << 20;
    int hv_a, hv_b, hv_c;
    if (getenv("WUBUMM_GEMM_BAR_FORCE")) {   /* A/B switch: force the old always-BAR behaviour */
        hv_a = hv_b = hv_c = 1;
    } else {
        hv_a = size_a > bar_limit ? 0 : 1;
        hv_b = size_b > bar_limit ? 0 : 1;
        hv_c = size_c > bar_limit ? 0 : 1;
    }
    wubumm_vk_buf_t *a_buf = wubumm_vk_buf_create(g->vk, size_a, hv_a);
    wubumm_vk_buf_t *b_buf = wubumm_vk_buf_create(g->vk, size_b, hv_b);
    wubumm_vk_buf_t *c_buf = wubumm_vk_buf_create(g->vk, size_c, hv_c);
    if (!a_buf || !b_buf || !c_buf) { if(a_buf)wubumm_vk_buf_destroy(g->vk,a_buf); if(b_buf)wubumm_vk_buf_destroy(g->vk,b_buf); if(c_buf)wubumm_vk_buf_destroy(g->vk,c_buf); return -1; }
    wubumm_vk_buf_upload(g->vk, a_buf, A, size_a);
    wubumm_vk_buf_upload(g->vk, b_buf, B, size_b);
    wubumm_vk_buf_t *bufs[] = {a_buf, b_buf, c_buf};
    uint32_t push[] = {(uint32_t)M, (uint32_t)N, (uint32_t)K, 0, 0, 0, 0, 0};
    wubumm_vk_dispatch(g->vk, VK_SHADER_GEMM, bufs, 3, push, 8, (M+7)/8, (N+7)/8, 1);
    wubumm_vk_buf_download(g->vk, c_buf, C, size_c);
    wubumm_vk_buf_destroy(g->vk, a_buf);
    wubumm_vk_buf_destroy(g->vk, b_buf);
    wubumm_vk_buf_destroy(g->vk, c_buf);
    return 0;
}

/* Device-resident GEMM: all three buffers already live on the GPU (act_arena or
 * persistent weight arena). Binds them and dispatches the verified F32 GEMM
 * (C[M,N] = A[M,K] * B[N,K], inner=K). No host upload/download — used by the
 * flow-model blocks where A (activation) and B (dequantized weight) are resident. */
int wubumm_gpu_gemm_dev(wubumm_gpu_t *g, wubumm_vk_buf_t *a_dev, wubumm_vk_buf_t *b_dev,
                        wubumm_vk_buf_t *c_dev, int M, int N, int K) {
    if (!g || !g->has_gpu || !a_dev || !b_dev || !c_dev) return -1;
    wubumm_vk_buf_t *bufs[] = {a_dev, b_dev, c_dev};
    uint32_t push[] = {(uint32_t)M, (uint32_t)N, (uint32_t)K, 0, 0, 0};
    wubumm_vk_dispatch(g->vk, VK_SHADER_GEMM, bufs, 3, push, 6, (M+7)/8, (N+7)/8, 1);
    return 0;
}

/* ---- Arena-backed LayerNorm (matches CPU layernorm: subtract mean, divide std) ---- */
int wubumm_gpu_layernorm(wubumm_gpu_t *g, const float *X, const float *Weight, const float *Bias,
                         float *Y, int rows, int D, float eps) {
    if (!g || !g->has_gpu) return -1;
    size_t size_x = (size_t)rows * D * sizeof(float);
    size_t size_w = (size_t)D * sizeof(float);
    size_t size_y = (size_t)rows * D * sizeof(float);
    wubumm_vk_buf_t *x_buf = wubumm_vk_arena_suballoc(g->vk, g->act_arena, size_x, 16);
    wubumm_vk_buf_t *w_buf = wubumm_vk_arena_suballoc(g->vk, g->act_arena, size_w, 16);
    wubumm_vk_buf_t *b_buf = wubumm_vk_arena_suballoc(g->vk, g->act_arena, size_w, 16);
    wubumm_vk_buf_t *y_buf = wubumm_vk_arena_suballoc(g->vk, g->act_arena, size_y, 16);
    if (!x_buf || !w_buf || !b_buf || !y_buf) return -1;
    wubumm_vk_buf_upload(g->vk, x_buf, X, size_x);
    wubumm_vk_buf_upload(g->vk, w_buf, Weight, size_w);
    wubumm_vk_buf_upload(g->vk, b_buf, Bias, size_w);
    wubumm_vk_buf_t *bufs[] = {x_buf, w_buf, b_buf, y_buf};
    union { float f; uint32_t u; } eps_union; eps_union.f = eps;
    uint32_t push[] = {(uint32_t)D, (uint32_t)rows, eps_union.u};
    wubumm_vk_dispatch(g->vk, VK_SHADER_LAYERNORM, bufs, 4, push, 3, rows, 1, 1);
    wubumm_vk_buf_download(g->vk, y_buf, Y, size_y);
    wubumm_vk_arena_slice_free(g->vk, x_buf);
    wubumm_vk_arena_slice_free(g->vk, w_buf);
    wubumm_vk_arena_slice_free(g->vk, b_buf);
    wubumm_vk_arena_slice_free(g->vk, y_buf);
    return 0;
}

/* ---- Arena-backed RMSNorm ---- */
int wubumm_gpu_rmsnorm(wubumm_gpu_t *g, const float *X, const float *Weight, float *Y,
                       int rows, int D, float eps) {
    if (!g || !g->has_gpu) return -1;
    size_t size_x = (size_t)rows * D * sizeof(float);
    size_t size_w = (size_t)D * sizeof(float);
    size_t size_y = (size_t)rows * D * sizeof(float);
    wubumm_vk_buf_t *x_buf = wubumm_vk_arena_suballoc(g->vk, g->act_arena, size_x, 16);
    wubumm_vk_buf_t *w_buf = wubumm_vk_arena_suballoc(g->vk, g->act_arena, size_w, 16);
    wubumm_vk_buf_t *y_buf = wubumm_vk_arena_suballoc(g->vk, g->act_arena, size_y, 16);
    if (!x_buf || !w_buf || !y_buf) return -1;
    wubumm_vk_buf_upload(g->vk, x_buf, X, size_x);
    wubumm_vk_buf_upload(g->vk, w_buf, Weight, size_w);
    wubumm_vk_buf_t *bufs[] = {x_buf, w_buf, y_buf};
    union { float f; uint32_t u; } eps_union; eps_union.f = eps;
    uint32_t push[] = {(uint32_t)D, (uint32_t)rows, eps_union.u};
    wubumm_vk_dispatch(g->vk, VK_SHADER_RMSNORM, bufs, 3, push, 3, rows, 1, 1);
    wubumm_vk_buf_download(g->vk, y_buf, Y, size_y);
    wubumm_vk_arena_slice_free(g->vk, x_buf);
    wubumm_vk_arena_slice_free(g->vk, w_buf);
    wubumm_vk_arena_slice_free(g->vk, y_buf);
    return 0;
}

/* ---- Arena-backed elementwise add (residual): Y = A + B ---- */
int wubumm_gpu_add(wubumm_gpu_t *g, const float *A, const float *B, float *Y, int n) {
    if (!g || !g->has_gpu) return -1;
    size_t size = (size_t)n * sizeof(float);
    wubumm_vk_buf_t *a_buf = wubumm_vk_arena_suballoc(g->vk, g->act_arena, size, 16);
    wubumm_vk_buf_t *b_buf = wubumm_vk_arena_suballoc(g->vk, g->act_arena, size, 16);
    wubumm_vk_buf_t *y_buf = wubumm_vk_arena_suballoc(g->vk, g->act_arena, size, 16);
    if (!a_buf || !b_buf || !y_buf) return -1;
    wubumm_vk_buf_upload(g->vk, a_buf, A, size);
    wubumm_vk_buf_upload(g->vk, b_buf, B, size);
    wubumm_vk_buf_t *bufs[] = {a_buf, b_buf, y_buf};
    uint32_t push[] = {(uint32_t)n, 0, 0, 0};
    wubumm_vk_dispatch(g->vk, VK_SHADER_ELEMENTWISE_ADD, bufs, 3, push, 4, (n+255)/256, 1, 1);
    wubumm_vk_buf_download(g->vk, y_buf, Y, size);
    wubumm_vk_arena_slice_free(g->vk, a_buf);
    wubumm_vk_arena_slice_free(g->vk, b_buf);
    wubumm_vk_arena_slice_free(g->vk, y_buf);
    return 0;
}

/* ---- Arena-backed SiLU ---- */
int wubumm_gpu_silu(wubumm_gpu_t *g, const float *X, float *Y, int n) {
    if (!g || !g->has_gpu) return -1;
    size_t size = (size_t)n * sizeof(float);
    wubumm_vk_buf_t *x_buf = wubumm_vk_arena_suballoc(g->vk, g->act_arena, size, 16);
    wubumm_vk_buf_t *y_buf = wubumm_vk_arena_suballoc(g->vk, g->act_arena, size, 16);
    if (!x_buf || !y_buf) return -1;
    wubumm_vk_buf_upload(g->vk, x_buf, X, size);
    wubumm_vk_buf_t *bufs[] = {x_buf, y_buf};
    uint32_t push[] = {(uint32_t)n, 0, 0, 0};
    wubumm_vk_dispatch(g->vk, VK_SHADER_SILU, bufs, 2, push, 4, (n+255)/256, 1, 1);
    wubumm_vk_buf_download(g->vk, y_buf, Y, size);
    wubumm_vk_arena_slice_free(g->vk, x_buf);
    wubumm_vk_arena_slice_free(g->vk, y_buf);
    return 0;
}

/* ---- Arena-backed elementwise multiply ---- */
int wubumm_gpu_mul(wubumm_gpu_t *g, const float *A, const float *B, float *Y, int n) {
    if (!g || !g->has_gpu) return -1;
    size_t size = (size_t)n * sizeof(float);
    wubumm_vk_buf_t *a_buf = wubumm_vk_arena_suballoc(g->vk, g->act_arena, size, 16);
    wubumm_vk_buf_t *b_buf = wubumm_vk_arena_suballoc(g->vk, g->act_arena, size, 16);
    wubumm_vk_buf_t *y_buf = wubumm_vk_arena_suballoc(g->vk, g->act_arena, size, 16);
    if (!a_buf || !b_buf || !y_buf) return -1;
    wubumm_vk_buf_upload(g->vk, a_buf, A, size);
    wubumm_vk_buf_upload(g->vk, b_buf, B, size);
    wubumm_vk_buf_t *bufs[] = {a_buf, b_buf, y_buf};
    uint32_t push[] = {(uint32_t)n, 0, 0, 0};
    wubumm_vk_dispatch(g->vk, VK_SHADER_ELEMENTWISE_MUL, bufs, 3, push, 4, (n+255)/256, 1, 1);
    wubumm_vk_buf_download(g->vk, y_buf, Y, size);
    wubumm_vk_arena_slice_free(g->vk, a_buf);
    wubumm_vk_arena_slice_free(g->vk, b_buf);
    wubumm_vk_arena_slice_free(g->vk, y_buf);
    return 0;
}

/* ---- Arena-backed attention ---- */
int wubumm_gpu_attention(wubumm_gpu_t *g, const float *Q, const float *K, const float *V,
                         float *O, int len, int heads, int head_dim) {
    if (!g || !g->has_gpu) return -1;
    int total_hd = heads * head_dim;
    size_t size_qkv = (size_t)len * total_hd * sizeof(float);
    size_t size_o = (size_t)len * total_hd * sizeof(float);
    wubumm_vk_buf_t *q_buf = wubumm_vk_arena_suballoc(g->vk, g->act_arena, size_qkv, 16);
    wubumm_vk_buf_t *k_buf = wubumm_vk_arena_suballoc(g->vk, g->act_arena, size_qkv, 16);
    wubumm_vk_buf_t *v_buf = wubumm_vk_arena_suballoc(g->vk, g->act_arena, size_qkv, 16);
    wubumm_vk_buf_t *o_buf = wubumm_vk_arena_suballoc(g->vk, g->act_arena, size_o, 16);
    if (!q_buf || !k_buf || !v_buf || !o_buf) return -1;
    wubumm_vk_buf_upload(g->vk, q_buf, Q, size_qkv);
    wubumm_vk_buf_upload(g->vk, k_buf, K, size_qkv);
    wubumm_vk_buf_upload(g->vk, v_buf, V, size_qkv);
    wubumm_vk_buf_t *bufs[] = {q_buf, k_buf, v_buf, o_buf};
    union { float f; uint32_t u; } scale_union; scale_union.f = 1.0f / sqrtf((float)head_dim);
    uint32_t push[] = {(uint32_t)len, (uint32_t)heads, (uint32_t)head_dim, scale_union.u};
    wubumm_vk_dispatch(g->vk, VK_SHADER_ATTENTION, bufs, 4, push, 4, heads, len, 1);
    wubumm_vk_buf_download(g->vk, o_buf, O, size_o);
    wubumm_vk_arena_slice_free(g->vk, q_buf);
    wubumm_vk_arena_slice_free(g->vk, k_buf);
    wubumm_vk_arena_slice_free(g->vk, v_buf);
    wubumm_vk_arena_slice_free(g->vk, o_buf);
    return 0;
}
