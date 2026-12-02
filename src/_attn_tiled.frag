/* Key-blocked (flash-style) attention. Replaces the row-at-a-time loop whose K/V reads had a
 * 28,672-byte stride and no reuse: measured 2.5 GFLOPS per thread, scaling dead past four threads.
 *
 * Here a 256-key panel (256 x 128 x 4 B = 128 KB) is held in L2 and swept by 128 query rows before the
 * next panel is fetched, so every K/V byte is reused 128 times instead of being re-streamed per row.
 * The softmax is the online (running max / running sum) form, which is exact up to the usual
 * rescaling rounding -- verify against the scalar path, do not assume it.
 */
#define H3_QB 128
#define H3_KB 256

static void attention_tiled(const float *q, const float *k, const float *v, float *out, int n,
                            int IH, int HD, int heads, int qpkv)
{
    const float ascale = 1.0f / sqrtf((float)HD);
    const int hd8 = HD & ~7;
    const size_t acc_n = (size_t)H3_QB * (size_t)HD;
    const size_t sc_n = (size_t)H3_QB * (size_t)H3_KB;
    const size_t per_thread = acc_n + sc_n + 2u * (size_t)H3_QB;

    int nth = 1;
#ifdef _OPENMP
    nth = omp_get_max_threads();
#endif
    float *pool = (float *)malloc((size_t)nth * per_thread * sizeof(float));
    if (!pool) return;

#pragma omp parallel for schedule(static)
    for (int h = 0; h < heads; h++) {
        float *acc = pool + (size_t)omp_get_thread_num() * per_thread;
        float *sc = acc + acc_n;
        float *rowm = sc + sc_n;
        float *rowl = rowm + H3_QB;
        const int kvh = h / qpkv;
        const __m256 vasc = _mm256_set1_ps(ascale);

        for (int i0 = 0; i0 < n; i0 += H3_QB) {
            const int qn = (n - i0 < H3_QB) ? n - i0 : H3_QB;
            for (int i = 0; i < qn; i++) {
                rowm[i] = -INFINITY;
                rowl[i] = 0.0f;
                float *a = acc + (size_t)i * HD;
                for (int d = 0; d < HD; d++) a[d] = 0.0f;
            }

            for (int j0 = 0; j0 < n; j0 += H3_KB) {
                const int kn = (n - j0 < H3_KB) ? n - j0 : H3_KB;

                for (int i = 0; i < qn; i++) {
                    const float *qi = q + (size_t)(i0 + i) * IH + (size_t)h * HD;
                    float *row = sc + (size_t)i * H3_KB;
                    int j = 0;
                    for (; j + 4 <= kn; j += 4) {
                        const float *k0 = k + (size_t)(j0 + j + 0) * IH + (size_t)kvh * HD;
                        const float *k1 = k + (size_t)(j0 + j + 1) * IH + (size_t)kvh * HD;
                        const float *k2 = k + (size_t)(j0 + j + 2) * IH + (size_t)kvh * HD;
                        const float *k3 = k + (size_t)(j0 + j + 3) * IH + (size_t)kvh * HD;
                        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
                        __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
                        int d = 0;
                        for (; d < hd8; d += 8) {
                            const __m256 qv = _mm256_loadu_ps(qi + d);
                            a0 = _mm256_fmadd_ps(qv, _mm256_loadu_ps(k0 + d), a0);
                            a1 = _mm256_fmadd_ps(qv, _mm256_loadu_ps(k1 + d), a1);
                            a2 = _mm256_fmadd_ps(qv, _mm256_loadu_ps(k2 + d), a2);
                            a3 = _mm256_fmadd_ps(qv, _mm256_loadu_ps(k3 + d), a3);
                        }
                        float d0 = hsum256_ps(a0), d1 = hsum256_ps(a1);
                        float d2 = hsum256_ps(a2), d3 = hsum256_ps(a3);
                        for (; d < HD; d++) {
                            const float qv = qi[d];
                            d0 += qv * k0[d]; d1 += qv * k1[d];
                            d2 += qv * k2[d]; d3 += qv * k3[d];
                        }
                        row[j + 0] = d0 * ascale;
                        row[j + 1] = d1 * ascale;
                        row[j + 2] = d2 * ascale;
                        row[j + 3] = d3 * ascale;
                    }
                    for (; j < kn; j++) {
                        const float *kj = k + (size_t)(j0 + j) * IH + (size_t)kvh * HD;
                        __m256 a0 = _mm256_setzero_ps();
                        int d = 0;
                        for (; d < hd8; d += 8)
                            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(qi + d), _mm256_loadu_ps(kj + d), a0);
                        float dot = hsum256_ps(a0);
                        for (; d < HD; d++) dot += qi[d] * kj[d];
                        row[j] = dot * ascale;
                    }
                    (void)vasc;
                }

                for (int i = 0; i < qn; i++) {
                    float *row = sc + (size_t)i * H3_KB;
                    float bmax = row[0];
                    for (int j = 1; j < kn; j++)
                        if (row[j] > bmax) bmax = row[j];
                    const float m_old = rowm[i];
                    const float m_new = (bmax > m_old) ? bmax : m_old;
                    const float corr = (m_old == -INFINITY) ? 0.0f : expf(m_old - m_new);
                    float *a = acc + (size_t)i * HD;
                    if (corr != 1.0f) {
                        const __m256 vc = _mm256_set1_ps(corr);
                        int d = 0;
                        for (; d < hd8; d += 8)
                            _mm256_storeu_ps(a + d, _mm256_mul_ps(_mm256_loadu_ps(a + d), vc));
                        for (; d < HD; d++) a[d] *= corr;
                    }
                    float sum = 0.0f;
                    for (int j = 0; j < kn; j++) {
                        const float w = expf(row[j] - m_new);
                        row[j] = w;
                        sum += w;
                    }
                    rowl[i] = rowl[i] * corr + sum;
                    rowm[i] = m_new;
                    for (int j = 0; j < kn; j++) {
                        const float w = row[j];
                        const float *vj = v + (size_t)(j0 + j) * IH + (size_t)kvh * HD;
                        const __m256 wv = _mm256_set1_ps(w);
                        int d = 0;
                        for (; d < hd8; d += 8)
                            _mm256_storeu_ps(a + d, _mm256_fmadd_ps(wv, _mm256_loadu_ps(vj + d),
                                                                   _mm256_loadu_ps(a + d)));
                        for (; d < HD; d++) a[d] += w * vj[d];
                    }
                }
            }

            for (int i = 0; i < qn; i++) {
                const float *a = acc + (size_t)i * HD;
                const float inv = (rowl[i] > 0.0f) ? 1.0f / rowl[i] : 0.0f;
                float *oi = out + (size_t)(i0 + i) * IH + (size_t)h * HD;
                const __m256 vi = _mm256_set1_ps(inv);
                int d = 0;
                for (; d < hd8; d += 8)
                    _mm256_storeu_ps(oi + d, _mm256_mul_ps(_mm256_loadu_ps(a + d), vi));
                for (; d < HD; d++) oi[d] = a[d] * inv;
            }
        }
    }
    free(pool);
}
