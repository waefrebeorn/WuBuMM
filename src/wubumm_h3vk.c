/* wubumm_h3vk.c — WuBuMM H3 DiT on Vulkan GPU.
 *
 * Strategy: batch SEQ tokens into matrices, use GPU GEMM for all
 * projection layers. Only attention and AdaLN stay on CPU (small).
 *
 * Per block:
 *   1. AdaLN projection (CPU, small: 96788 × 8 matmul)
 *   2. AdaLN apply (CPU, per-token: RMSNorm + scale/shift)
 *   3. QKV projection: q = x @ W_q^T  (GPU GEMM: [SEQ,H] @ [H,IH])
 *   4. Output projection: out = attn_out @ W_o^T  (GPU GEMM)
 *   5. FFN: gate = x @ W_gate^T, up = x @ W_up^T  (GPU GEMM × 2)
 *   6. SiLU + elementwise (GPU or CPU)
 *   7. Down projection: ff = h @ W_down^T  (GPU GEMM)
 *
 * Weight layout: transposed for GEMM (W_t = W^T)
 *   W_q: [IH, H] → W_q_t: [H, IH] for q = x @ W_q_t
 *
 * Actually: q[seq, IH] = x[seq, H] @ W_q[H, IH]  (where W_q is [IH, H] stored row-major)
 * GEMM: C[M,K] = A[M,N] @ B[N,K]
 *   A = x [SEQ, H]  → M=SEQ, N=H
 *   B = W_q [H, IH] → but W_q is stored as [IH, H], so B = W_q^T
 *   C = q [SEQ, IH] → K=IH
 *
 * Solution: pre-transpose weights OR use the GEMM shader's built-in transpose.
 * The test_vk_gemm.c shows: C = A * B^T (B stored row-major [N,K])
 * So: C[M,K] = A[M,N] @ B^T[K,N] → C[M,K] = sum_n A[M,N] * B[K,N]
 *
 * For q = x @ W^T where W is [IH, H]:
 *   q[seq, ih] = sum_h x[seq, h] * W[ih, h]
 *   This matches C[M,K] = A[M,N] @ B[K,N] where:
 *     A = x [SEQ, H] (M=SEQ, N=H)
 *     B = W_q [IH, H] (K=IH, N=H)
 *     C = q [SEQ, IH]
 *
 * So we DON'T need to transpose! Just pass W_q directly as B.
 */
#include "wubumm_vk.h"
#include "wubumm_h3vk.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <float.h>

#define HIDDEN 5376
#define HEADS 56
#define HEAD_DIM 128
#define INNER (HEADS * HEAD_DIM)  /* 7168 */
#define FFN_DIM 14336
#define NUM_LAYERS 50
#define NUM_REFINER 2
#define TE_DIM 8  /* pruned */
#define MODALITY_TAGS 3
#define SEQ 4

/* Weight buffers (GPU-resident, one block at a time) */
typedef struct {
    wubumm_vk_buf_t *w_q, *w_k, *w_v, *w_out;       /* [IH, H] each */
    wubumm_vk_buf_t *w_ff1, *w_ffg, *w_ff2;          /* [FD, H], [FD, H], [H, FD] */
    wubumm_vk_buf_t *s_q, *s_k, *s_v, *s_out;        /* per-row scales [rows] */
    wubumm_vk_buf_t *s_ff1, *s_ffg, *s_ff2;
    wubumm_vk_buf_t *ada_w, *ada_b;                  /* [6*MOD*H, TE], [6*MOD*H] */
    wubumm_vk_buf_t *nq_w, *nk_w, *norm1_w, *norm2_w; /* [HD] or [H] */
} block_gpu_weights_t;

/* Activation buffers (GPU-resident) */
typedef struct {
    wubumm_vk_buf_t *x;          /* [SEQ, HIDDEN] main state */
    wubumm_vk_buf_t *q, *k, *v;  /* [SEQ, INNER] */
    wubumm_vk_buf_t *attn_out;   /* [SEQ, INNER] */
    wubumm_vk_buf_t *ff_hidden;  /* [SEQ, FFN_DIM] */
    wubumm_vk_buf_t *adaln;      /* [6*MOD*H] */
    wubumm_vk_buf_t *tmp;        /* scratch */
} activation_buffers_t;

struct wubumm_h3vk {
    wubumm_vk_ctx_t *vk;
    block_gpu_weights_t block_weights[NUM_LAYERS];
    activation_buffers_t act;
    int num_layers;
    int ready;
};

/* Create H3 Vulkan engine */
wubumm_h3vk_t *wubumm_h3vk_create(wubumm_vk_ctx_t *vk) {
    if (!vk) return NULL;
    wubumm_h3vk_t *h3 = (wubumm_h3vk_t*)calloc(1, sizeof(*h3));
    if (!h3) return NULL;
    h3->vk = vk;
    h3->num_layers = NUM_LAYERS;
    
    /* Allocate activation buffers */
    size_t x_sz = (size_t)SEQ * HIDDEN * sizeof(float);
    size_t qkv_sz = (size_t)SEQ * INNER * sizeof(float);
    size_t ff_sz = (size_t)SEQ * FFN_DIM * sizeof(float);
    size_t adaln_sz = (size_t)6 * MODALITY_TAGS * HIDDEN * sizeof(float);
    
    h3->act.x = wubumm_vk_buf_create(vk, x_sz, 0);
    h3->act.q = wubumm_vk_buf_create(vk, qkv_sz, 0);
    h3->act.k = wubumm_vk_buf_create(vk, qkv_sz, 0);
    h3->act.v = wubumm_vk_buf_create(vk, qkv_sz, 0);
    h3->act.attn_out = wubumm_vk_buf_create(vk, qkv_sz, 0);
    h3->act.ff_hidden = wubumm_vk_buf_create(vk, ff_sz, 0);
    h3->act.adaln = wubumm_vk_buf_create(vk, adaln_sz, 0);
    h3->act.tmp = wubumm_vk_buf_create(vk, x_sz > qkv_sz ? x_sz : qkv_sz, 0);
    
    if (!h3->act.x || !h3->act.q || !h3->act.k || !h3->act.v ||
        !h3->act.attn_out || !h3->act.ff_hidden || !h3->act.adaln || !h3->act.tmp) {
        fprintf(stderr, "H3VK: failed to allocate activation buffers\n");
        wubumm_h3vk_destroy(h3);
        return NULL;
    }
    
    h3->ready = 1;
    return h3;
}

/* Upload one block's weights to GPU */
int wubumm_h3vk_load_block(wubumm_h3vk_t *h3, int block_idx,
                            const char *weights_dir) {
    if (!h3 || !h3->ready || block_idx < 0 || block_idx >= NUM_LAYERS) return -1;
    
    char path[1024];
    block_gpu_weights_t *bw = &h3->block_weights[block_idx];
    wubumm_vk_ctx_t *vk = h3->vk;
    
    /* Helper: load binary file to temp, upload to GPU */
    #define LOAD_W(buf, name, bytes) { \
        char p[1024]; snprintf(p, sizeof p, "%s/%s", weights_dir, name); \
        FILE *f = fopen(p, "rb"); if (!f) { fprintf(stderr, "FAIL: %s\n", p); return -1; } \
        void *tmp = malloc(bytes); \
        if (fread(tmp, 1, bytes, f) != (bytes)) { fprintf(stderr, "FAIL read: %s\n", p); free(tmp); fclose(f); return -1; } \
        fclose(f); \
        buf = wubumm_vk_buf_create(vk, bytes, 0); \
        if (!buf) { fprintf(stderr, "FAIL alloc: %s\n", name); free(tmp); return -1; } \
        wubumm_vk_buf_upload(vk, buf, tmp, bytes); \
        free(tmp); \
    }
    
    size_t w_sz = (size_t)INNER * HIDDEN * sizeof(float);  /* [IH, H] */
    size_t s_sz = INNER * sizeof(float);
    size_t ff_sz = (size_t)FFN_DIM * HIDDEN * sizeof(float);
    size_t ff2_sz = (size_t)HIDDEN * FFN_DIM * sizeof(float);
    size_t fs_sz = FFN_DIM * sizeof(float);
    size_t h_sz = HIDDEN * sizeof(float);
    
    snprintf(path, 1024, "block_%d_q.i8", block_idx);
    /* For INT8 weights, we need to dequantize on GPU or use INT8 GEMM.
     * For now, convert INT8 → F32 and upload F32 weights.
     * This uses more VRAM but is simpler. */
    
    /* Load INT8 weights + scales, dequantize on CPU, upload F32 */
    #define LOAD_W_Q8(buf, name_base, rows, cols) { \
        char wi8[1024], wsc[1024]; \
        snprintf(wi8, sizeof wi8, "%s/%s.i8", weights_dir, name_base); \
        snprintf(wsc, sizeof wsc, "%s/%s.scale", weights_dir, name_base); \
        size_t n = (size_t)rows * cols; \
        FILE *f = fopen(wi8, "rb"); if (!f) { fprintf(stderr, "FAIL: %s\n", wi8); return -1; } \
        int8_t *wi = malloc(n); fread(wi, 1, n, f); fclose(f); \
        f = fopen(wsc, "rb"); if (!f) { fprintf(stderr, "FAIL: %s\n", wsc); free(wi); return -1; } \
        float *sc = malloc(rows * sizeof(float)); fread(sc, sizeof(float), rows, f); fclose(f); \
        float *wf = malloc(n * sizeof(float)); \
        for (int r = 0; r < rows; r++) { \
            for (int c = 0; c < cols; c++) { \
                wf[(size_t)r * cols + c] = (float)(int32_t)wi[(size_t)r * cols + c] * sc[r]; \
            } \
        } \
        buf = wubumm_vk_buf_create(vk, n * sizeof(float), 0); \
        wubumm_vk_buf_upload(vk, buf, wf, n * sizeof(float)); \
        free(wi); free(sc); free(wf); \
    }
    
    char name[64];
    snprintf(name, 64, "block_%d_q", block_idx);
    LOAD_W_Q8(bw->w_q, name, INNER, HIDDEN);
    snprintf(name, 64, "block_%d_k", block_idx);
    LOAD_W_Q8(bw->w_k, name, INNER, HIDDEN);
    snprintf(name, 64, "block_%d_v", block_idx);
    LOAD_W_Q8(bw->w_v, name, INNER, HIDDEN);
    snprintf(name, 64, "block_%d_out", block_idx);
    LOAD_W_Q8(bw->w_out, name, HIDDEN, INNER);  /* out_proj is [H, IH] */
    snprintf(name, 64, "block_%d_ff1", block_idx);
    LOAD_W_Q8(bw->w_ff1, name, FFN_DIM, HIDDEN);
    snprintf(name, 64, "block_%d_ffg", block_idx);
    LOAD_W_Q8(bw->w_ffg, name, FFN_DIM, HIDDEN);
    snprintf(name, 64, "block_%d_ff2", block_idx);
    LOAD_W_Q8(bw->w_ff2, name, HIDDEN, FFN_DIM);
    
    /* FP32 weights (small) */
    snprintf(name, 64, "block_%d_nq_w.f32", block_idx);
    LOAD_W(bw->nq_w, name, HEAD_DIM * sizeof(float));
    snprintf(name, 64, "block_%d_nk_w.f32", block_idx);
    LOAD_W(bw->nk_w, name, HEAD_DIM * sizeof(float));
    snprintf(name, 64, "block_%d_adaln_w.f32", block_idx);
    LOAD_W(bw->ada_w, name, (size_t)6*MODALITY_TAGS*HIDDEN*TE_DIM*sizeof(float));
    snprintf(name, 64, "block_%d_adaln_b.f32", block_idx);
    LOAD_W(bw->ada_b, name, (size_t)6*MODALITY_TAGS*HIDDEN*sizeof(float));
    snprintf(name, 64, "block_%d_norm1_w.f32", block_idx);
    LOAD_W(bw->norm1_w, name, HIDDEN * sizeof(float));
    
    char n2name[64]; snprintf(n2name, 64, "blocks.%d_norm2_w.f32", block_idx);
    LOAD_W(bw->norm2_w, n2name, HIDDEN * sizeof(float));
    
    fprintf(stderr, "Block %d weights uploaded to GPU\n", block_idx);
    return 0;
    
    #undef LOAD_W
    #undef LOAD_W_Q8
}

/* Forward one block on GPU */
int wubumm_h3vk_forward_block(wubumm_h3vk_t *h3, int block_idx,
                               const float *temb, float *x_cpu, int seq_len) {
    if (!h3 || !h3->ready) return -1;
    
    wubumm_vk_ctx_t *vk = h3->vk;
    block_gpu_weights_t *bw = &h3->block_weights[block_idx];
    
    /* Upload x to GPU */
    size_t x_sz = (size_t)seq_len * HIDDEN * sizeof(float);
    wubumm_vk_buf_upload(vk, h3->act.x, x_cpu, x_sz);
    
    /* QKV projection on GPU: q[seq,IH] = x[seq,H] @ W_q[IH,H] */
    /* GEMM: C[M,K] = A[M,N] @ B[K,N] where B is stored [K,N] */
    /* q = x @ W_q^T → C[M,K] = A[M,N] @ B^T[N,K] */
    /* Our shader does C = A @ B^T, so: */
    /*   A = x [seq, H] (M=seq, N=H) */
    /*   B = W_q [IH, H] (K=IH, N=H) — stored row-major as [row=H, col=IH] */
    /*   C = q [seq, IH] */
    /* But W_q is [IH, H] (rows=IH, cols=H). For C = A @ B^T: */
    /*   C[m,k] = sum_n A[m,n] * B[k,n] */
    /*   q[m,ih] = sum_h x[m,h] * W_q[ih,h] ← correct! */
    
    wubumm_vk_gemm(vk, h3->act.x, bw->w_q, h3->act.q, seq_len, HIDDEN, INNER);
    wubumm_vk_gemm(vk, h3->act.x, bw->w_k, h3->act.k, seq_len, HIDDEN, INNER);
    wubumm_vk_gemm(vk, h3->act.x, bw->w_v, h3->act.v, seq_len, HIDDEN, INNER);
    
    /* Download QKV for attention (small: seq×IH = 4×7168 = 28K floats) */
    size_t qkv_sz = (size_t)seq_len * INNER * sizeof(float);
    float *q_cpu = (float*)malloc(qkv_sz);
    float *k_cpu = (float*)malloc(qkv_sz);
    float *v_cpu = (float*)malloc(qkv_sz);
    float *x_buf = (float*)malloc(x_sz);
    
    wubumm_vk_buf_download(vk, h3->act.q, q_cpu, qkv_sz);
    wubumm_vk_buf_download(vk, h3->act.k, k_cpu, qkv_sz);
    wubumm_vk_buf_download(vk, h3->act.v, v_cpu, qkv_sz);
    wubumm_vk_buf_download(vk, h3->act.x, x_buf, x_sz);  /* save residual */
    
    /* QK norm + RoPE + Attention on CPU (small) */
    /* ... (same as CPU path) ... */
    
    /* For now, just do QKV + residual on CPU to verify GPU GEMM */
    /* Download result and verify */
    wubumm_vk_wait(vk);
    
    free(q_cpu); free(k_cpu); free(v_cpu); free(x_buf);
    return 0;
}

void wubumm_h3vk_destroy(wubumm_h3vk_t *h3) {
    if (!h3) return;
    wubumm_vk_ctx_t *vk = h3->vk;
    
    /* Free activation buffers */
    if (h3->act.x) wubumm_vk_buf_destroy(vk, h3->act.x);
    if (h3->act.q) wubumm_vk_buf_destroy(vk, h3->act.q);
    if (h3->act.k) wubumm_vk_buf_destroy(vk, h3->act.k);
    if (h3->act.v) wubumm_vk_buf_destroy(vk, h3->act.v);
    if (h3->act.attn_out) wubumm_vk_buf_destroy(vk, h3->act.attn_out);
    if (h3->act.ff_hidden) wubumm_vk_buf_destroy(vk, h3->act.ff_hidden);
    if (h3->act.adaln) wubumm_vk_buf_destroy(vk, h3->act.adaln);
    if (h3->act.tmp) wubumm_vk_buf_destroy(vk, h3->act.tmp);
    
    free(h3);
}
