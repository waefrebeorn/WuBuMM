/* AVX2 attention. Measured, not assumed: the scalar path runs at 1.5 GFLOP/s, and at 5,078 tokens
 * (a 480x832 13-frame take) one block call took 248 s -- 3.4 hours per denoise step, days per clip.
 * The dot products are the reason: they were `double` scalar loops, one multiply-add per element.
 *
 * Numerics: f32 with 8-lane accumulation (8 independent partial sums, then a horizontal add), which is
 * at least as accurate as a long f32 chain and close to the f64 reference. The softmax is a max-
 * subtracted expf sum, identical in form to the scalar path.
 */
static inline float hsum256_ps(__m256 v)
{
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    lo = _mm_add_ps(lo, hi);
    __m128 sh = _mm_movehdup_ps(lo);
    __m128 s2 = _mm_add_ps(lo, sh);
    s2 = _mm_add_ss(s2, _mm_movehl_ps(s2, s2));
    return _mm_cvtss_f32(s2);
}

static inline float hmax256_ps(__m256 v)
{
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    lo = _mm_max_ps(lo, hi);
    __m128 sh = _mm_movehdup_ps(lo);
    __m128 s2 = _mm_max_ps(lo, sh);
    s2 = _mm_max_ss(s2, _mm_movehl_ps(s2, s2));
    return _mm_cvtss_f32(s2);
}

static void attention_avx2(const float *q, const float *k, const float *v, float *out, int n,
                           int IH, int HD, int heads, int qpkv)
{
    const float ascale = 1.0f / sqrtf((float)HD);
    const int hd8 = HD & ~7;

    for (int h = 0; h < heads; h++) {
        const int kvh = h / qpkv;
        for (int q0 = 0; q0 < n; q0 += H3_QBLK) {
            const int qn = (n - q0 < H3_QBLK) ? n - q0 : H3_QBLK;
            for (int i = 0; i < qn; i++) {
                const float *qi = q + (size_t)(q0 + i) * IH + (size_t)h * HD;
                float *row = scores + (size_t)i * n;

                __m256 vmx = _mm256_set1_ps(-INFINITY);
                for (int j = 0; j < n; j++) {
                    const float *kj = k + (size_t)j * IH + (size_t)kvh * HD;
                    __m256 acc = _mm256_setzero_ps();
                    int d = 0;
                    for (; d < hd8; d += 8)
                        acc = _mm256_fmadd_ps(_mm256_loadu_ps(qi + d), _mm256_loadu_ps(kj + d), acc);
                    float dot = hsum256_ps(acc);
                    for (; d < HD; d++) dot += qi[d] * kj[d];
                    const float sv = dot * ascale;
                    row[j] = sv;
                    vmx = _mm256_max_ps(vmx, _mm256_set1_ps(sv));
                }

                const float mx = hmax256_ps(vmx);
                float sum = 0.0f;
                for (int j = 0; j < n; j++) {
                    const float e = expf(row[j] - mx);
                    row[j] = e;
                    sum += e;
                }
                const float inv = (sum > 0.0f) ? 1.0f / sum : 0.0f;

                float *oi = out + (size_t)(q0 + i) * IH + (size_t)h * HD;
                for (int d = 0; d < HD; d++) oi[d] = 0.0f;
                for (int j = 0; j < n; j++) {
                    const float w = row[j] * inv;
                    const __m256 wv = _mm256_set1_ps(w);
                    const float *vj = v + (size_t)j * IH + (size_t)kvh * HD;
                    int d = 0;
                    for (; d < hd8; d += 8)
                        _mm256_storeu_ps(oi + d,
                                         _mm256_fmadd_ps(wv, _mm256_loadu_ps(vj + d),
                                                         _mm256_loadu_ps(oi + d)));
                    for (; d < HD; d++) oi[d] += w * vj[d];
                }
            }
        }
    }
}
