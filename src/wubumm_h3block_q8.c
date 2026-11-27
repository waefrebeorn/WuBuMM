/* wubumm_h3block_q8.c — INT8 quantized H3 block via declarative graph + batched GEMM.
 *
 * PHILOSOPHY: Declare buffer lifetimes, declare operations, let the engine manage memory.
 *
 * PERFORMANCE: Batched GEMM processes all tokens at once per weight matrix.
 * With SEQ=64: 7 GEMMs per block (not 7*64=448 GEMVs).
 */
#include "wubumm_h3block_q8.h"
#include "wubumm_graph.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <immintrin.h>
#include <stdio.h>

extern void gemv_int8_f32_avx2(const int8_t *W, int rows, int cols, const float *x, const float *scale_w, float *y);
extern void gemm_int8_f32_batched(const int8_t *B, const float *scale_b, const float *A, float *C, int M, int K, int N);

static void gemv(const int8_t *W, int rows, int cols, const float *x, const float *scale_w, float *y) {
    gemv_int8_f32_avx2(W, rows, cols, x, scale_w, y);
}

int wubumm_h3block_q8_init(wubumm_h3block_q8_t *blk, int hidden, int heads, int head_dim, int ffn_dim, int te_dim) {
    if (!blk) return -1;
    memset(blk, 0, sizeof(*blk));
    blk->hidden = hidden; blk->heads = heads; blk->head_dim = head_dim;
    blk->ffn_dim = ffn_dim; blk->te_dim = te_dim;
    return 0;
}

void wubumm_h3block_q8_close(wubumm_h3block_q8_t *blk) { (void)blk; }

int wubumm_h3block_q8_forward(
    wubumm_h3block_q8_t *blk,
    float *x, const float *temb, const int *adaln_idx,
    const float *rot_cos, const float *rot_sin,
    int seq_len, int rotary_dim, float *scratch, size_t scratch_size) {

    int H = blk->hidden, IH = blk->heads * blk->head_dim, FD = blk->ffn_dim;
    (void)scratch; (void)scratch_size;

    /* Arena: account for overlapping buffer lifetimes + hive alignment overhead.
     * Hive aligns each buffer to 64 bytes, adding up to 64 bytes per buffer.
     * Peak memory at op 2: adaln + norm + q + k + v + res + attn (7 buffers)
     * Peak memory at op 5: ffn_res + gate + up (3 buffers, overlaps with norm)
     */
    size_t peak1_raw = (size_t)18*H + 2*(size_t)seq_len*H + 4*(size_t)seq_len*IH;
    size_t peak2_raw = (size_t)seq_len*H + 2*(size_t)seq_len*FD;
    size_t n_buffers = 10;
    size_t arena = (peak1_raw > peak2_raw ? peak1_raw : peak2_raw) + n_buffers * 64 + 4096;
    wubumm_graph_t *g = wubumm_graph_create(arena * sizeof(float));
    if (!g) return -1;


    /* Declare buffers with lifetimes */
    wubumm_buf_t *b_adaln  = wubumm_graph_alloc(g, "adaln", 18*H*sizeof(float), 0, 1);
    wubumm_buf_t *b_norm   = wubumm_graph_alloc(g, "norm", (size_t)seq_len*H*sizeof(float), 1, 5);
    wubumm_buf_t *b_q      = wubumm_graph_alloc(g, "q", (size_t)seq_len*IH*sizeof(float), 1, 2);
    wubumm_buf_t *b_k      = wubumm_graph_alloc(g, "k", (size_t)seq_len*IH*sizeof(float), 1, 2);
    wubumm_buf_t *b_v      = wubumm_graph_alloc(g, "v", (size_t)seq_len*IH*sizeof(float), 1, 2);
    wubumm_buf_t *b_attn   = wubumm_graph_alloc(g, "attn", (size_t)seq_len*IH*sizeof(float), 2, 3);
    wubumm_buf_t *b_res    = wubumm_graph_alloc(g, "res", (size_t)seq_len*H*sizeof(float), 1, 3);
    wubumm_buf_t *b_ffnres = wubumm_graph_alloc(g, "ffn_res", (size_t)seq_len*H*sizeof(float), 4, 6);
    wubumm_buf_t *b_gate   = wubumm_graph_alloc(g, "gate", (size_t)seq_len*FD*sizeof(float), 5, 6);
    wubumm_buf_t *b_up     = wubumm_graph_alloc(g, "up", (size_t)seq_len*FD*sizeof(float), 5, 6);

    float *adaln = (float*)wubumm_graph_data(b_adaln);
    float *norm_x = (float*)wubumm_graph_data(b_norm);
    float *q = (float*)wubumm_graph_data(b_q);
    float *k = (float*)wubumm_graph_data(b_k);
    float *v = (float*)wubumm_graph_data(b_v);
    float *attn_out = (float*)wubumm_graph_data(b_attn);
    float *res = (float*)wubumm_graph_data(b_res);
    float *ffn_res = (float*)wubumm_graph_data(b_ffnres);
    float *gate_buf = (float*)wubumm_graph_data(b_gate);
    float *up_buf = (float*)wubumm_graph_data(b_up);

    if (!adaln||!norm_x||!q||!k||!v||!attn_out||!res||!ffn_res||!gate_buf||!up_buf) {
        wubumm_graph_destroy(g);
        return -1;
    }

    /* Zero all buffers to prevent stale data from previous blocks */
    memset(adaln, 0, 18*H*sizeof(float));
    memset(norm_x, 0, (size_t)seq_len*H*sizeof(float));
    memset(q, 0, (size_t)seq_len*IH*sizeof(float));
    memset(k, 0, (size_t)seq_len*IH*sizeof(float));
    memset(v, 0, (size_t)seq_len*IH*sizeof(float));
    memset(attn_out, 0, (size_t)seq_len*IH*sizeof(float));
    memset(res, 0, (size_t)seq_len*H*sizeof(float));
    memset(ffn_res, 0, (size_t)seq_len*H*sizeof(float));
    memset(gate_buf, 0, (size_t)FD*sizeof(float));
    memset(up_buf, 0, (size_t)FD*sizeof(float));

    float *scores = (float*)malloc(seq_len * sizeof(float));
    if (!scores) { wubumm_graph_destroy(g); return -1; }

    /* ============================================================
     * Op 0: AdaLN projection (once per block)
     * ============================================================ */
    {
        float silu_temb[8];
        for (int i = 0; i < blk->te_dim; i++) {
            float s = 1.0f / (1.0f + expf(-temb[i]));
            silu_temb[i] = temb[i] * s;
        }
        for (int i = 0; i < 6 * 3 * H; i++) {
            double acc = blk->ada_b ? blk->ada_b[i] : 0.0;
            if (blk->ada_w) {
                const float *wrow = blk->ada_w + (size_t)i * blk->te_dim;
                for (int j = 0; j < blk->te_dim; j++) acc += (double)wrow[j] * silu_temb[j];
            }
            adaln[i] = (float)acc;
        }
    }

    /* ============================================================
     * Per-token: Save residual + AdaLN norm (preparation for batched GEMM)
     * ============================================================ */
    for (int s = 0; s < seq_len; s++) {
        int idx = adaln_idx[s];
        int base = idx * 6 * H;
        const float *gmsa = adaln + base + H;

        /* Save attention residual */
        memcpy(res + (size_t)s * H, x + (size_t)s * H, H * sizeof(float));

        /* AdaLN norm → norm_x[s, :] */
        float *nx = norm_x + (size_t)s * H;
        const float *xi = x + (size_t)s * H;
        double ss = 0;
        for (int h = 0; h < H; h++) ss += (double)xi[h] * xi[h];
        float inv_rms = 1.0f / sqrtf(ss / H + 1e-5f);
        for (int h = 0; h < H; h++)
            nx[h] = (xi[h] * inv_rms) * (1.0f + gmsa[h]) + adaln[base + h];
    }

    /* ============================================================
     * Op 1: Batched QKV GEMM (all tokens at once)
     * norm_x [seq_len, H] × W_q^T [H, IH] → q [seq_len, IH]
     * Using GEMM instead of GEMV×N for better cache reuse.
     * ============================================================ */
    if (blk->q_q) {
        gemm_int8_f32_batched(blk->q_q, blk->row_scales_q, norm_x, q, IH, H, seq_len);
        gemm_int8_f32_batched(blk->q_k, blk->row_scales_k, norm_x, k, IH, H, seq_len);
        gemm_int8_f32_batched(blk->q_v, blk->row_scales_v, norm_x, v, IH, H, seq_len);
    }

    /* ============================================================
     * Per-token: QK norm + RoPE + Attention + Output + FFN
     * ============================================================ */
    for (int s = 0; s < seq_len; s++) {
        int idx = adaln_idx[s];
        int base = idx * 6 * H;
        const float *gatesa = adaln + base + 2*H;
        const float *smlp = adaln + base + 3*H;
        const float *gmlp = adaln + base + 4*H;
        const float *gate_mlp = adaln + base + 5*H;

        /* Op 2: QK norm + RoPE + Attention */
        float *qs = q + (size_t)s * IH, *ks = k + (size_t)s * IH;
        for (int h = 0; h < blk->heads; h++) {
            double sq = 0, sk = 0;
            for (int d = 0; d < blk->head_dim; d++) {
                sq += (double)qs[h*blk->head_dim+d] * qs[h*blk->head_dim+d];
                sk += (double)ks[h*blk->head_dim+d] * ks[h*blk->head_dim+d];
            }
            float rq = 1.0f / sqrtf(sq / blk->head_dim + 1e-5f);
            float rk = 1.0f / sqrtf(sk / blk->head_dim + 1e-5f);
            for (int d = 0; d < blk->head_dim; d++) {
                qs[h*blk->head_dim+d] *= blk->nq_w[d] * rq;
                ks[h*blk->head_dim+d] *= blk->nk_w[d] * rk;
            }
        }

        const float *cos_s = rot_cos + (size_t)s * rotary_dim;
        const float *sin_s = rot_sin + (size_t)s * rotary_dim;
        for (int h = 0; h < blk->heads; h++) {
            for (int d = 0; d < rotary_dim/2 && d < blk->head_dim/2; d++) {
                float c = cos_s[d], sn = sin_s[d];
                int d1 = d*2, d2 = d*2+1;
                if (d1 < blk->head_dim && d2 < blk->head_dim) {
                    float q1 = qs[h*blk->head_dim+d1], q2 = qs[h*blk->head_dim+d2];
                    float k1 = ks[h*blk->head_dim+d1], k2 = ks[h*blk->head_dim+d2];
                    qs[h*blk->head_dim+d1] = q1*c - q2*sn;
                    qs[h*blk->head_dim+d2] = q1*sn + q2*c;
                    ks[h*blk->head_dim+d1] = k1*c - k2*sn;
                    ks[h*blk->head_dim+d2] = k1*sn + k2*c;
                }
            }
        }

        for (int h = 0; h < blk->heads; h++) {
            float max_sc = -1e30f;
            for (int s2 = 0; s2 <= s; s2++) {
                float dot = 0;
                const float *qp = qs + h*blk->head_dim;
                const float *kp = k + (size_t)s2*IH + h*blk->head_dim;
                for (int d = 0; d < blk->head_dim; d++) dot += (double)qp[d]*kp[d];
                dot /= sqrtf((float)blk->head_dim);
                scores[s2] = dot;
                if (dot > max_sc) max_sc = dot;
            }
            float sum_exp = 0;
            for (int s2 = 0; s2 <= s; s2++) {
                scores[s2] = expf(scores[s2] - max_sc);
                sum_exp += scores[s2];
            }
            float inv_sum = 1.0f / (sum_exp + 1e-10f);
            float *out = attn_out + (size_t)s*IH + h*blk->head_dim;
            memset(out, 0, blk->head_dim * sizeof(float));
            for (int s2 = 0; s2 <= s; s2++) {
                const float *vp = v + (size_t)s2*IH + h*blk->head_dim;
                float w = scores[s2] * inv_sum;
                for (int d = 0; d < blk->head_dim; d++) out[d] += w * vp[d];
            }
        }

        /* Op 3: Output projection + residual */
        if (blk->q_out)
            gemv(blk->q_out, H, IH, attn_out + (size_t)s*IH, blk->row_scales_out, x + (size_t)s*H);
        {
            const float *ri = res + (size_t)s*H;
            for (int h = 0; h < H; h++)
                x[s*H+h] = ri[h] + gatesa[h] * x[s*H+h];
        }

        /* Op 4: FFN AdaLN + save residual (per token) */
        {
            float *fnx = norm_x + (size_t)s * H;
            const float *xi2 = x + (size_t)s * H;
            double ss2 = 0;
            for (int h = 0; h < H; h++) ss2 += (double)xi2[h] * xi2[h];
            float ir = 1.0f / sqrtf(ss2 / H + 1e-5f);
            for (int h = 0; h < H; h++)
                fnx[h] = (xi2[h] * ir) * (1.0f + gmlp[h]) + smlp[h];
            memcpy(ffn_res + (size_t)s*H, x + (size_t)s*H, H * sizeof(float));
        }
    }

    /* Op 5: Batched SwiGLU GEMM (all tokens at once) */
    if (blk->q_ff1) {
        gemm_int8_f32_batched(blk->q_ffg, blk->row_scales_ffg, norm_x, gate_buf, FD, H, seq_len);
        gemm_int8_f32_batched(blk->q_ff1, blk->row_scales_ff1, norm_x, up_buf, FD, H, seq_len);
        for (int s = 0; s < seq_len; s++) {
            float *gb = gate_buf + (size_t)s * FD;
            float *ub = up_buf + (size_t)s * FD;
            for (int i = 0; i < FD; i++) {
                float gv = gb[i];
                gb[i] = (gv / (1.0f + expf(-gv))) * ub[i];
            }
        }
    }

    /* Op 6: Batched FFN down + residual */
    if (blk->q_ff2)
        gemm_int8_f32_batched(blk->q_ff2, blk->row_scales_ff2, gate_buf, x, H, FD, seq_len);
    for (int s = 0; s < seq_len; s++) {
        int idx = adaln_idx[s];
        int base = idx * 6 * H;
        const float *gate_mlp = adaln + base + 5*H;
        const float *fi = ffn_res + (size_t)s*H;
        for (int h = 0; h < H; h++)
            x[s*H+h] = fi[h] + gate_mlp[h] * x[s*H+h];
    }

    free(scores);
    wubumm_graph_destroy(g);
    return 0;
}
