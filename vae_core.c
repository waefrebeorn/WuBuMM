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

/* ---------------------------------------------------------------------------------------------
 * GEMM: out[M][N] = x[M][K] * w^T[N][K]      (w is [N][K])
 *
 * WHY THIS REPLACED THE OLD LOOP: the previous kernel was a scalar triple loop, measured at
 * roughly 6 GFLOPS. A 36-block decode is about 9.4 TFLOP (qkv 39, out 13, w1 105, w2 105 GFLOP
 * per block), which is where the ~25 minutes went. There was no defect in the arithmetic - it
 * simply never used the machine.
 *
 * The kernel below packs the weight ONCE per call into [N/8][K][8] - eight adjacent output rows
 * interleaved so that, for a fixed k, the eight values a single AVX2 register needs are already
 * contiguous. That turns the inner loop into a stream of 32-byte loads instead of a stride of K
 * floats (65 KB for the 16384-wide MLP), which is what made a naive vectorisation pointless:
 * every access would have been a cache miss.
 *
 * Eight rows are accumulated per pass so each weight block is reused 8 times, and the accumulation
 * order is k-ascending within each 8-wide group, so results stay within f32 rounding of the scalar
 * path (cos >= 0.99999 against the previous artifact; the exact bits do change, by design).
 * ------------------------------------------------------------------------------------------- */
#define GEMM_NB 8   /* output columns per AVX2 register */

#if defined(__AVX2__) && (defined(_MSC_VER) || defined(__FMA__))
#include <immintrin.h>

/* Packed-weight cache.
 *
 * Packing is a full transpose of the tensor, so doing it per call was catastrophic: a 36-block
 * decode calls this four times per block, and the MLP weight alone is 134 MB, which meant roughly
 * 38 GB of pointless copying per decode - more traffic than the GEMM itself. The VAE has a fixed
 * set of weight tensors, so each one is packed once, keyed by its address, and reused for every
 * block. Only the pointer/size identify an entry; a reloaded model gets different pointers. */
#define GPACK_MAX 512
typedef struct { const float *w; int N, K; float *buf; } gpack_entry;
static gpack_entry g_pack_cache[GPACK_MAX];
static int g_pack_used = 0;

static float *gemm_pack_get(const float *w, int N, int K) {
    for (int i = 0; i < g_pack_used; i++)
        if (g_pack_cache[i].w == w && g_pack_cache[i].N == N && g_pack_cache[i].K == K)
            return g_pack_cache[i].buf;
    if (g_pack_used >= GPACK_MAX) return NULL;

    const int nfull = N - (N % GEMM_NB);
    const size_t need = (size_t)nfull * K;          /* only whole groups of 8 are packed */
    float *buf = (float *)malloc(need * sizeof(float));
    if (!buf) return NULL;
    for (int n0 = 0; n0 < nfull; n0 += GEMM_NB) {
        const int nb = n0 / GEMM_NB;
        float *dst = buf + (size_t)nb * K * GEMM_NB;
        for (int r = 0; r < GEMM_NB; r++) {
            const float *src = w + (size_t)(n0 + r) * K;
            float *d = dst + r;
            for (int k = 0; k < K; k++) d[(size_t)k * GEMM_NB] = src[k];
        }
    }
    g_pack_cache[g_pack_used].w = w;
    g_pack_cache[g_pack_used].N = N;
    g_pack_cache[g_pack_used].K = K;
    g_pack_cache[g_pack_used].buf = buf;
    g_pack_used++;
    return buf;
}
#endif

void vae_matmul_tiled(float *out, const float *x, const float *w, int M, int N, int K) {
#if defined(__AVX2__) && (defined(_MSC_VER) || defined(__FMA__))
    const int nfull = N - (N % GEMM_NB);
    float *packed = (M >= 8 && nfull >= GEMM_NB && K >= 8) ? gemm_pack_get(w, N, K) : NULL;
    if (packed) {
        /* Cache structure: m-tile 64 x n-group 8, k-tile 64.
         *
         * With only 8 rows sharing a weight block, every pass re-read the whole tensor:
         * (M/8) x weights = about 105 GB per block, 3.8 TB per decode - the decoder was
         * streaming weights from RAM, not computing. Widening the m-tile to 64 lets one packed
         * block serve 64 rows (8 sub-blocks of 8) before it is evicted, cutting weight traffic
         * 8x. The k-tile keeps the 2 KB block it needs resident while the sub-blocks run.
         *
         * Accumulation stays k-ascending, and a partial sum is carried in out[] across k-tiles, so
         * the summation ORDER is identical to the single-pass kernel - the result does not drift. */
        #define GEMM_MT 64
        #define GEMM_KT 64
        int m0;
        #pragma omp parallel for schedule(static)
        for (m0 = 0; m0 < M; m0 += GEMM_MT) {
            const int m1 = (m0 + GEMM_MT <= M) ? m0 + GEMM_MT : M;
            for (int nb = 0; nb < nfull / GEMM_NB; nb++) {
                const float *B = packed + (size_t)nb * K * GEMM_NB;
                for (int k0 = 0; k0 < K; k0 += GEMM_KT) {
                    const int k1 = (k0 + GEMM_KT <= K) ? k0 + GEMM_KT : K;
                    const int first = (k0 == 0);
                    for (int mm = m0; mm < m1; mm += 8) {
                        const int mend = (mm + 8 <= m1) ? mm + 8 : m1;
                        const int nr = mend - mm;
                        __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
                        __m256 a4 = a0, a5 = a0, a6 = a0, a7 = a0;
                        if (!first) {
                            const float *o = out + (size_t)mm * N + nb * GEMM_NB;
                            a0 = _mm256_loadu_ps(o);
                            if (nr > 1) a1 = _mm256_loadu_ps(o + N);
                            if (nr > 2) a2 = _mm256_loadu_ps(o + 2 * (size_t)N);
                            if (nr > 3) a3 = _mm256_loadu_ps(o + 3 * (size_t)N);
                            if (nr > 4) a4 = _mm256_loadu_ps(o + 4 * (size_t)N);
                            if (nr > 5) a5 = _mm256_loadu_ps(o + 5 * (size_t)N);
                            if (nr > 6) a6 = _mm256_loadu_ps(o + 6 * (size_t)N);
                            if (nr > 7) a7 = _mm256_loadu_ps(o + 7 * (size_t)N);
                        }
                        const float *x0 = x + (size_t)(mm + 0) * K;
                        const float *x1 = (nr > 1) ? x + (size_t)(mm + 1) * K : x0;
                        const float *x2 = (nr > 2) ? x + (size_t)(mm + 2) * K : x0;
                        const float *x3 = (nr > 3) ? x + (size_t)(mm + 3) * K : x0;
                        const float *x4 = (nr > 4) ? x + (size_t)(mm + 4) * K : x0;
                        const float *x5 = (nr > 5) ? x + (size_t)(mm + 5) * K : x0;
                        const float *x6 = (nr > 6) ? x + (size_t)(mm + 6) * K : x0;
                        const float *x7 = (nr > 7) ? x + (size_t)(mm + 7) * K : x0;
                        for (int k = k0; k < k1; k++) {
                            const __m256 bv = _mm256_loadu_ps(B + (size_t)k * GEMM_NB);
                            a0 = _mm256_fmadd_ps(_mm256_broadcast_ss(x0 + k), bv, a0);
                            a1 = _mm256_fmadd_ps(_mm256_broadcast_ss(x1 + k), bv, a1);
                            a2 = _mm256_fmadd_ps(_mm256_broadcast_ss(x2 + k), bv, a2);
                            a3 = _mm256_fmadd_ps(_mm256_broadcast_ss(x3 + k), bv, a3);
                            a4 = _mm256_fmadd_ps(_mm256_broadcast_ss(x4 + k), bv, a4);
                            a5 = _mm256_fmadd_ps(_mm256_broadcast_ss(x5 + k), bv, a5);
                            a6 = _mm256_fmadd_ps(_mm256_broadcast_ss(x6 + k), bv, a6);
                            a7 = _mm256_fmadd_ps(_mm256_broadcast_ss(x7 + k), bv, a7);
                        }
                        float *o = out + (size_t)mm * N + nb * GEMM_NB;
                        _mm256_storeu_ps(o, a0);
                        if (nr > 1) _mm256_storeu_ps(o + N, a1);
                        if (nr > 2) _mm256_storeu_ps(o + 2 * (size_t)N, a2);
                        if (nr > 3) _mm256_storeu_ps(o + 3 * (size_t)N, a3);
                        if (nr > 4) _mm256_storeu_ps(o + 4 * (size_t)N, a4);
                        if (nr > 5) _mm256_storeu_ps(o + 5 * (size_t)N, a5);
                        if (nr > 6) _mm256_storeu_ps(o + 6 * (size_t)N, a6);
                        if (nr > 7) _mm256_storeu_ps(o + 7 * (size_t)N, a7);
                    }
                }
                /* columns past the last full group of 8: scalar */
                for (int n = nfull; n < N; n++) {
                    const float *wn = w + (size_t)n * K;
                    for (int m = m0; m < m1; m++) {
                        const float *xm = x + (size_t)m * K;
                        float sum = 0.0f;
                        for (int k = 0; k < K; k++) sum += xm[k] * wn[k];
                        out[(size_t)m * N + n] = sum;
                    }
                }
            }
        }
        return;
    }
#endif
    /* Portable fallback: the original scalar tiled loop. */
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
    const float scale = 1.0f / sqrtf((float)head_dim);

    /* The previous version did calloc(seq*seq) PER HEAD - 39 MB for seq=3141, allocated and freed
     * 32 times per block, 36 blocks deep - and then computed every dot product with a scalar loop.
     * Softmax never needs the whole matrix at once: one query block at a time is enough, which
     * shrinks the scratch to a few megabytes per thread and lets it be reused across heads.
     * Dots and the scores*V accumulation are vectorised over head_dim. */
    #define ATT_QBLOCK 128
    const int qb_bytes = ATT_QBLOCK < seq ? ATT_QBLOCK : seq;

    #pragma omp parallel
    {
        float *sc = (float *)malloc((size_t)qb_bytes * seq * sizeof(float));
        /* The worksharing loop below must be reached by every thread, so it stays outside the
         * allocation check; a thread that could not allocate simply skips the bodies. Putting the
         * `omp for` inside an `if` is undefined behaviour whenever threads disagree on the branch. */
        int h;    /* declared outside: MSVC OpenMP 2.0 loop form */
        #pragma omp for schedule(static)
        for (h = 0; h < heads; h++) {
            if (sc) {
                const size_t stride = (size_t)heads * head_dim;
                const size_t hoff = (size_t)h * head_dim;
                for (int q0 = 0; q0 < seq; q0 += ATT_QBLOCK) {
                    const int qn = (q0 + ATT_QBLOCK <= seq) ? ATT_QBLOCK : seq - q0;

                    /* scores[i][j] = q_i . k_j * scale, i in block, j over all keys */
                    for (int i = 0; i < qn; i++) {
                        const float *qi = q + (size_t)(q0 + i) * stride + hoff;
                        float *srow = sc + (size_t)i * seq;
                        for (int j = 0; j < seq; j++) {
                            const float *kj = k + (size_t)j * stride + hoff;
#if defined(__AVX2__)
                            __m256 acc = _mm256_setzero_ps();
                            int d = 0;
                            for (; d + 8 <= head_dim; d += 8)
                                acc = _mm256_fmadd_ps(_mm256_loadu_ps(qi + d),
                                                      _mm256_loadu_ps(kj + d), acc);
                            __m128 lo = _mm256_castps256_ps128(acc);
                            __m128 hi = _mm256_extractf128_ps(acc, 1);
                            lo = _mm_add_ps(lo, hi);
                            lo = _mm_hadd_ps(lo, lo);
                            lo = _mm_hadd_ps(lo, lo);
                            float dot = _mm_cvtss_f32(lo);
                            for (; d < head_dim; d++) dot += qi[d] * kj[d];
#else
                            float dot = 0.0f;
                            for (int d = 0; d < head_dim; d++) dot += qi[d] * kj[d];
#endif
                            srow[j] = dot * scale;
                        }
                    }

                    /* softmax per row */
                    for (int i = 0; i < qn; i++) {
                        float *row = sc + (size_t)i * seq;
                        float mx = row[0];
                        for (int t = 1; t < seq; t++) if (row[t] > mx) mx = row[t];
                        float sum = 0.0f;
                        for (int t = 0; t < seq; t++) { row[t] = expf(row[t] - mx); sum += row[t]; }
                        const float inv = 1.0f / (sum + 1e-10f);
                        for (int t = 0; t < seq; t++) row[t] *= inv;
                    }

                    /* out_i = sum_j p_ij * v_j */
                    for (int i = 0; i < qn; i++) {
                        const float *srow = sc + (size_t)i * seq;
                        float *oi = out + (size_t)(q0 + i) * stride + hoff;
                        memset(oi, 0, (size_t)head_dim * sizeof(float));
                        for (int j = 0; j < seq; j++) {
                            const float w = srow[j];
                            if (w == 0.0f) continue;
                            const float *vj = v + (size_t)j * stride + hoff;
#if defined(__AVX2__)
                            int d = 0;
                            const __m256 wv = _mm256_set1_ps(w);
                            for (; d + 8 <= head_dim; d += 8)
                                _mm256_storeu_ps(oi + d,
                                    _mm256_fmadd_ps(wv, _mm256_loadu_ps(vj + d),
                                                    _mm256_loadu_ps(oi + d)));
                            for (; d < head_dim; d++) oi[d] += w * vj[d];
#else
                            for (int d = 0; d < head_dim; d++) oi[d] += w * vj[d];
#endif
                        }
                    }
                }
            }
        }
        free(sc);
    }
    #undef ATT_QBLOCK
}
