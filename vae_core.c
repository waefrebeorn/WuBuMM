/* vae_core.c — Shared VAE decoder core for CPU and GPU VAE
 * Compiled once, linked into both h3_vae_st.exe and h3_vae_gpu.exe
 * Ensures bit-exact results between both implementations.
 *
 * FIXED to match ComfyUI/Wan2GP reference:
 *   - norm_out: LayerNorm (not RMSNorm)
 *   - Attention: per-head softmax (not combined)
 *   - RoPE: axis-major ordering (matching Wan2GP flatten(2,3))
 *   - RoPE inv_freq: 2*i/16 = i/8 (matching Wan2GP 2*n_dim/dim)
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>

/* ---- VAE dimensions ---- */
#define VAE_HIDDEN   2048
#define VAE_HEADS    32
#define VAE_HEAD_DIM 64
#define VAE_FF_HID   8192
#define VAE_FF_OUT   16384
#define VAE_LATENT   24

/* ---- Math helpers ---- */
static float silu(float x) {
    return x / (1.0f + expf(-x));
}

/* Tiled matmul: out[M][N] = x[M][K] * w^T[N][K] (w is [N][K]) */
void vae_matmul_tiled(float *out, const float *x, const float *w, int M, int N, int K) {
    int m0;
    #pragma omp parallel for schedule(dynamic, 1)
    for (m0 = 0; m0 < M; m0 += 64) {
        int m_end = m0 + 64; if (m_end > M) m_end = M;
        for (int n0 = 0; n0 < N; n0 += 64) {
            int n_end = n0 + 64; if (n_end > N) n_end = N;
            for (int k0 = 0; k0 < K; k0 += 64) {
                int k_end = k0 + 64; if (k_end > K) k_end = K;
                for (int m = m0; m < m_end; m++) {
                    const float *xm = x + (size_t)m * K;
                    for (int n = n0; n < n_end; n++) {
                        const float *wn = w + (size_t)n * K;
                        float sum = (k0 == 0) ? 0 : out[(size_t)m * N + n];
                        int k;
                        for (k = k0; k < k_end - 3; k += 4) {
                            sum += xm[k] * wn[k] + xm[k+1] * wn[k+1]
                                 + xm[k+2] * wn[k+2] + xm[k+3] * wn[k+3];
                        }
                        for (; k < k_end; k++) sum += xm[k] * wn[k];
                        out[(size_t)m * N + n] = sum;
                    }
                }
            }
        }
    }
}

/* Tiled GEMM with bias: out[M][N] = x[M][K] * w^T[N][K] + b[N] */
void vae_linear_layer(float *out, const float *x, const float *w, const float *b, int M, int N, int K) {
    vae_matmul_tiled(out, x, w, M, N, K);
    if (b) {
        for (int m = 0; m < M; m++) {
            float *om = out + (size_t)m * N;
            for (int n = 0; n < N; n++) om[n] += b[n];
        }
    }
}

/* RMSNorm: out[i] = x[i] * w[i] / rms(x) */
void vae_rmsnorm(float *out, const float *x, const float *w, int n) {
    float ss = 0;
    for (int i = 0; i < n; i++) ss += x[i] * x[i];
    float scale = 1.0f / sqrtf(ss / n + 1e-5f);
    for (int i = 0; i < n; i++) out[i] = x[i] * scale * w[i];
}

/* LayerNorm: out[i] = (x[i] - mean) / std * w[i] + b[i] */
void vae_layernorm(float *out, const float *x, const float *w, const float *b, int n) {
    float mean = 0;
    for (int i = 0; i < n; i++) mean += x[i];
    mean /= n;
    float var = 0;
    for (int i = 0; i < n; i++) { float d = x[i] - mean; var += d * d; }
    float inv_std = 1.0f / sqrtf(var / n + 1e-5f);
    for (int i = 0; i < n; i++)
        out[i] = (x[i] - mean) * inv_std * w[i] + (b ? b[i] : 0.0f);
}

/* Compute 3D RoPE cos/sin — matches Wan2GP axis-major ordering */
void vae_compute_rope(float *cos_out, float *sin_out,
                     int latent_t, int latent_h, int latent_w, int seq_full) {
    float t_coords[64], h_coords[64], w_coords[64];
    for (int i = 0; i < latent_t; i++) t_coords[i] = 2.0f * (i + 0.5f) / latent_t - 1.0f;
    for (int i = 0; i < latent_h; i++) h_coords[i] = 2.0f * (i + 0.5f) / latent_h - 1.0f;
    for (int i = 0; i < latent_w; i++) w_coords[i] = 2.0f * (i + 0.5f) / latent_w - 1.0f;

    /* inv_freq = 1 / theta^(arange(0, 1, 2*n_dim/dim))
     * dim = 48 (rope_dim), n_dim = 3
     * step = 2*3/48 = 1/8
     * inv_freq = [1/100^0, 1/100^(1/8), ..., 1/100^(7/8)] */
    float inv_freq[8];
    for (int i = 0; i < 8; i++)
        inv_freq[i] = 1.0f / powf(100.0f, (2.0f * i) / 16.0f);

    int num_patches = latent_t * latent_h * latent_w;
    int idx = 0;
    for (int ti = 0; ti < latent_t; ti++) {
        for (int hi = 0; hi < latent_h; hi++) {
            for (int wi = 0; wi < latent_w; wi++) {
                float pos[3] = {t_coords[ti], h_coords[hi], w_coords[wi]};
                float angles[48];
                /* Wan2GP ordering: axis-major [t*f0..t*f7, h*f0..h*f7, w*f0..w*f7, t*f0..w*f7] */
                for (int f = 0; f < 8; f++)
                    angles[f]       = 2.0f * 3.14159265f * pos[0] * inv_freq[f];
                for (int f = 0; f < 8; f++)
                    angles[8 + f]   = 2.0f * 3.14159265f * pos[1] * inv_freq[f];
                for (int f = 0; f < 8; f++)
                    angles[16 + f]  = 2.0f * 3.14159265f * pos[2] * inv_freq[f];
                /* Tile: repeat */
                for (int f = 0; f < 24; f++) angles[24 + f] = angles[f];
                for (int d = 0; d < 48; d++) {
                    cos_out[idx * 48 + d] = cosf(angles[d]);
                    sin_out[idx * 48 + d] = sinf(angles[d]);
                }
                idx++;
            }
        }
    }
    /* Register + cls tokens: position (0,0,0) => cos=1, sin=0 */
    for (int s = num_patches; s < seq_full; s++)
        for (int d = 0; d < 48; d++) {
            cos_out[s * 48 + d] = 1.0f;
            sin_out[s * 48 + d] = 0.0f;
        }
}

/* Apply QK norm + RoPE on CPU — matches Wan2GP: norm FIRST, then RoPE */
void vae_apply_rope_qk_norm(float *q, int seq, int heads, int head_dim,
                            const float *cos, const float *sin, int rope_dim,
                            float *work_buf) {
    /* Copy q into work_buf first */
    memcpy(work_buf, q, (size_t)seq * heads * head_dim * sizeof(float));
    for (int s = 0; s < seq; s++) {
        const float *c = cos + s * rope_dim;
        const float *sn = sin + s * rope_dim;
        for (int h = 0; h < heads; h++) {
            float *qh = work_buf + (size_t)s * heads * head_dim + h * head_dim;
            /* QK norm FIRST (before RoPE) — per-head RMSNorm */
            float ss = 0;
            for (int d = 0; d < head_dim; d++) ss += qh[d] * qh[d];
            float sc = 1.0f / sqrtf(ss / head_dim + 1e-5f);
            for (int d = 0; d < head_dim; d++) qh[d] *= sc;
            /* RoPE AFTER norm — matches Wan2GP: pair dim[i] with dim[i+24] */
            /* cos/sin layout: [t0..t7, h0..h7, w0..w7, t0..w7] (tiled) */
            /* Wan2GP: query_first = qh[0..23], query_second = qh[24..47] */
            /* query_first_out[i] = qh[i]*cos[i] - qh[i+24]*sin[i] */
            /* query_second_out[i] = qh[i+24]*cos[i] + qh[i]*sin[i] */
            for (int i = 0; i < 24; i++) {
                float q_first = qh[i];
                float q_second = qh[i + 24];
                float ci = c[i];
                float si = sn[i];
                qh[i]      = q_first * ci - q_second * si;
                qh[i + 24] = q_second * ci + q_first * si;
            }
        }
    }
    /* Copy back to q */
    memcpy(q, work_buf, (size_t)seq * heads * head_dim * sizeof(float));
}

/* Per-head attention: for each head, Q_h * K_h^T / sqrt(d) -> softmax -> * V_h */
void vae_attention_forward(float *out, const float *q, const float *k, const float *v,
                           int seq, int heads, int head_dim) {
    float scale = 1.0f / sqrtf((float)head_dim);

    int h;
    #pragma omp parallel for schedule(dynamic, 4)
    for (h = 0; h < heads; h++) {
        /* Compute attention scores for this head: scores[seq, seq] = Q_h * K_h^T */
        float *scores = (float*)calloc((size_t)seq * seq, sizeof(float));
        for (int i = 0; i < seq; i++) {
            const float *qi = q + (size_t)i * heads * head_dim + h * head_dim;
            for (int j = 0; j < seq; j++) {
                const float *kj = k + (size_t)j * heads * head_dim + h * head_dim;
                float dot = 0;
                for (int d = 0; d < head_dim; d++) dot += qi[d] * kj[d];
                scores[(size_t)i * seq + j] = dot * scale;
            }
        }
        /* Softmax per row */
        for (int i = 0; i < seq; i++) {
            float *row = scores + (size_t)i * seq;
            float max_val = row[0];
            for (int t = 1; t < seq; t++) if (row[t] > max_val) max_val = row[t];
            float sum = 0;
            for (int t = 0; t < seq; t++) { row[t] = expf(row[t] - max_val); sum += row[t]; }
            float inv_sum = 1.0f / (sum + 1e-10f);
            for (int t = 0; t < seq; t++) row[t] *= inv_sum;
        }
        /* scores * V_h */
        for (int i = 0; i < seq; i++) {
            float *oi = out + (size_t)i * heads * head_dim + h * head_dim;
            const float *sr = scores + (size_t)i * seq;
            memset(oi, 0, head_dim * sizeof(float));
            for (int j = 0; j < seq; j++) {
                const float *vj = v + (size_t)j * heads * head_dim + h * head_dim;
                float w = sr[j];
                for (int d = 0; d < head_dim; d++) oi[d] += w * vj[d];
            }
        }
        free(scores);
    }
}
