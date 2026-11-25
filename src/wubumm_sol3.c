/* wubumm_sol3.c - Sol3 hierarchical sparse attention routing (C11, portable).
 *
 * Port of the upstream reference
 *   reference/sol3/src/sol3_attn/backends/sm80/_shared/sol3.py
 * (Apache-2.0, arXiv:2611.32562). Training-free: it needs no weights, only the
 * layer's own Q/K/V. Logits are computed in log2 units (scale*log2(e)) exactly
 * like upstream, so exp2() replaces exp().
 *
 *   prepare : KC=block-mean(K) bf16-rounded, VS=block-sum(V), C=log2(n*rms_v),
 *             plus per-head moments of KC and C.
 *   route   : th1 = mu + b1*sqrt(var+eps)      (exact block threshold)
 *             th2 = mu + mc + b2*sqrt(var+vc+eps)
 *             exact if proxy>th1 | |qb-kb|<=1 | sink block
 *             pure  if proxy + C < th2
 *             mixed otherwise -> select tokens with a > am + b3*sqrt(av+eps)
 *   forward : each non-exact block is one representative token
 *             (key=KC, value=VS, count=n); exact blocks are token-exact; mixed
 *             blocks replace the representative weight of the selected tokens
 *             with their exact weight.
 *
 * Layout is the engine's native [token][head][dim] F32.
 */
#include "wubumm_sol3.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define S3_BLK 64
#define S3_LOG2E 1.4426950408889634f
#define S3_EPS 1e-6f

struct wubumm_sol3 {
    wubumm_sol3_cfg cfg;
    int T, H, D, n;
    float scale;      /* dim^-0.5 */
    float *kc;        /* [n][H][D]  block-mean K (bf16-rounded) */
    float *vs;        /* [n][H][D]  block-sum V */
    float *cv;        /* [n][H]     C = log2(n*rms_v) */
    float *mk;        /* [H][D] */
    float *vk;        /* [H][D] */
    float *mc;        /* [H] */
    float *vc;        /* [H] */
    float *cnt;       /* [n] */
    float *qb;        /* [n][H][D]  block-mean Q */
    int32_t *flags;   /* [H][n][n] */
    uint8_t *mask;    /* [H][n][n][BLK] */
    wubumm_sol3_stats stats;
};

static float s3_bf16(float x)
{
    uint32_t u;
    memcpy(&u, &x, 4);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;               /* round-to-nearest-even */
    u &= 0xffff0000u;
    float r;
    memcpy(&r, &u, 4);
    return r;
}

static float s3_dot(const float *a, const float *b, int d)
{
    float s = 0.0f;
    for (int i = 0; i < d; i++) s += a[i] * b[i];
    return s;
}

wubumm_sol3_cfg wubumm_sol3_default_cfg(float tau)
{
    wubumm_sol3_cfg c;
    c.block = S3_BLK;
    c.beta1 = tau + 1.0f;  /* upstream: b1 = tau + BETA1_DELTA(1.0) */
    c.beta2 = 0.0f;
    c.beta3 = 1.0f;
    c.sink_tokens = 0;
    c.sink_start = 0;
    return c;
}

wubumm_sol3 *wubumm_sol3_create(int tokens, int heads, int dim, const wubumm_sol3_cfg *cfg)
{
    if (tokens <= 0 || heads <= 0 || dim <= 0) return NULL;
    wubumm_sol3 *s = (wubumm_sol3 *)calloc(1, sizeof(*s));
    if (!s) return NULL;
    s->cfg = cfg ? *cfg : wubumm_sol3_default_cfg(1.0f);
    if (s->cfg.block != S3_BLK) { free(s); return NULL; }  /* reference block size */
    s->T = tokens; s->H = heads; s->D = dim;
    s->n = (tokens + S3_BLK - 1) / S3_BLK;
    s->scale = 1.0f / sqrtf((float)dim);
    size_t hd = (size_t)heads * dim, nhd = (size_t)s->n * hd, nn = (size_t)s->n * s->n;
    s->kc = (float *)malloc(nhd * sizeof(float));
    s->vs = (float *)malloc(nhd * sizeof(float));
    s->cv = (float *)malloc((size_t)s->n * heads * sizeof(float));
    s->mk = (float *)malloc(hd * sizeof(float));
    s->vk = (float *)malloc(hd * sizeof(float));
    s->mc = (float *)malloc((size_t)heads * sizeof(float));
    s->vc = (float *)malloc((size_t)heads * sizeof(float));
    s->cnt = (float *)malloc((size_t)s->n * sizeof(float));
    s->qb = (float *)malloc(nhd * sizeof(float));
    s->flags = (int32_t *)malloc((size_t)heads * nn * sizeof(int32_t));
    s->mask = (uint8_t *)malloc((size_t)heads * nn * S3_BLK);
    if (!s->kc || !s->vs || !s->cv || !s->mk || !s->vk || !s->mc || !s->vc ||
        !s->cnt || !s->qb || !s->flags || !s->mask) {
        wubumm_sol3_free(s);
        return NULL;
    }
    for (int j = 0; j < s->n; j++)
        s->cnt[j] = (float)((j == s->n - 1) ? tokens - (s->n - 1) * S3_BLK : S3_BLK);
    return s;
}

void wubumm_sol3_free(wubumm_sol3 *s)
{
    if (!s) return;
    free(s->kc); free(s->vs); free(s->cv); free(s->mk); free(s->vk);
    free(s->mc); free(s->vc); free(s->cnt); free(s->qb);
    free(s->flags); free(s->mask);
    free(s);
}

int wubumm_sol3_prepare(wubumm_sol3 *s, const float *K, const float *V)
{
    if (!s || !K || !V) return -1;
    const int H = s->H, D = s->D, n = s->n;
    for (int j = 0; j < n; j++) {
        int t0 = j * S3_BLK;
        int tn = (int)s->cnt[j];
        for (int h = 0; h < H; h++) {
            float *km = s->kc + ((size_t)j * H + h) * D;
            float *vsum = s->vs + ((size_t)j * H + h) * D;
            memset(km, 0, sizeof(float) * D);
            memset(vsum, 0, sizeof(float) * D);
            for (int t = 0; t < tn; t++) {
                const float *k = K + ((size_t)(t0 + t) * H + h) * D;
                const float *v = V + ((size_t)(t0 + t) * H + h) * D;
                for (int d = 0; d < D; d++) { km[d] += k[d]; vsum[d] += v[d]; }
            }
            for (int d = 0; d < D; d++) km[d] = s3_bf16(km[d] / (float)tn);
            /* rms of V around the block mean */
            float var = 0.0f;
            for (int t = 0; t < tn; t++) {
                const float *v = V + ((size_t)(t0 + t) * H + h) * D;
                for (int d = 0; d < D; d++) {
                    float dv = v[d] - vsum[d] / (float)tn;
                    var += dv * dv;
                }
            }
            var /= (float)tn * (float)D;
            float rms = sqrtf(var > 0.0f ? var : 0.0f);
            float mass = (float)tn * (rms > S3_EPS ? rms : S3_EPS);
            s->cv[(size_t)j * H + h] = log2f(mass);
        }
    }
    /* moments over blocks, per head */
    for (int h = 0; h < H; h++) {
        for (int d = 0; d < D; d++) {
            float sum = 0.0f, sq = 0.0f;
            for (int j = 0; j < n; j++) {
                float x = s->kc[((size_t)j * H + h) * D + d];
                sum += x; sq += x * x;
            }
            float mean = sum / (float)n;
            float var = sq / (float)n - mean * mean;
            s->mk[(size_t)h * D + d] = mean;
            s->vk[(size_t)h * D + d] = var > 0.0f ? var : 0.0f;
        }
        float sum = 0.0f, sq = 0.0f;
        for (int j = 0; j < n; j++) {
            float x = s->cv[(size_t)j * H + h];
            sum += x; sq += x * x;
        }
        float mean = sum / (float)n;
        float var = sq / (float)n - mean * mean;
        s->mc[h] = mean;
        s->vc[h] = var > 0.0f ? var : 0.0f;
    }
    return 0;
}

static void s3_pool_query(wubumm_sol3 *s, const float *Q)
{
    const int H = s->H, D = s->D, n = s->n;
    for (int j = 0; j < n; j++) {
        int t0 = j * S3_BLK, tn = (int)s->cnt[j];
        for (int h = 0; h < H; h++) {
            float *qb = s->qb + ((size_t)j * H + h) * D;
            memset(qb, 0, sizeof(float) * D);
            for (int t = 0; t < tn; t++) {
                const float *q = Q + ((size_t)(t0 + t) * H + h) * D;
                for (int d = 0; d < D; d++) qb[d] += q[d];
            }
            for (int d = 0; d < D; d++) qb[d] /= (float)tn;
        }
    }
}

int wubumm_sol3_route(wubumm_sol3 *s, const float *Q, const float *K)
{
    if (!s || !Q || !K) return -1;
    const int H = s->H, D = s->D, n = s->n;
    const wubumm_sol3_cfg cfg = s->cfg;
    const float sl = s->scale * S3_LOG2E;
    s3_pool_query(s, Q);

    int s0 = 0, s1 = 0;
    if (cfg.sink_tokens > 0) {
        s0 = cfg.sink_start / S3_BLK;
        s1 = (cfg.sink_start + cfg.sink_tokens + S3_BLK - 1) / S3_BLK;
    }

    long exact = 0, pure = 0, mixed = 0, sel_tokens = 0;
    for (int h = 0; h < H; h++) {
        const float *mk = s->mk + (size_t)h * D;
        const float *vk = s->vk + (size_t)h * D;
        for (int qi = 0; qi < n; qi++) {
            const float *qb = s->qb + ((size_t)qi * H + h) * D;
            float mu = s3_dot(qb, mk, D) * sl;
            float qq = 0.0f;
            for (int d = 0; d < D; d++) qq += qb[d] * qb[d] * vk[d];
            float var = qq * sl * sl;
            float th1 = mu + cfg.beta1 * sqrtf((var > 0.0f ? var : 0.0f) + S3_EPS);
            float th2v = var + s->vc[h];
            float th2 = mu + s->mc[h] + cfg.beta2 *
                        sqrtf((th2v > 0.0f ? th2v : 0.0f) + S3_EPS);
            for (int j = 0; j < n; j++) {
                const float *kc = s->kc + ((size_t)j * H + h) * D;
                float proxy = s3_dot(qb, kc, D) * sl;
                int local = (qi - j <= 1) && (j - qi <= 1);
                int sink = (cfg.sink_tokens > 0) && (j >= s0) && (j < s1);
                size_t fi = ((size_t)h * n + qi) * n + j;
                uint8_t *msk = s->mask + (((size_t)h * n + qi) * n + j) * S3_BLK;
                if ((proxy > th1) || local || sink) {
                    s->flags[fi] = -1; exact++;
                    continue;
                }
                if ((proxy + s->cv[(size_t)j * H + h]) < th2) {
                    s->flags[fi] = -2; pure++;
                    continue;
                }
                /* mixed: select tokens against the pooled query */
                int t0 = j * S3_BLK, tn = (int)s->cnt[j];
                float am = 0.0f, av = 0.0f;
                for (int t = 0; t < tn; t++) {
                    const float *k = K + ((size_t)(t0 + t) * H + h) * D;
                    am += s3_dot(qb, k, D) * sl;
                }
                am /= (float)tn;
                for (int t = 0; t < tn; t++) {
                    const float *k = K + ((size_t)(t0 + t) * H + h) * D;
                    float a = s3_dot(qb, k, D) * sl - am;
                    av += a * a;
                }
                av /= (float)tn;
                float thr = am + cfg.beta3 * sqrtf((av > 0.0f ? av : 0.0f) + S3_EPS);
                int cnt = 0;
                for (int t = 0; t < tn; t++) {
                    const float *k = K + ((size_t)(t0 + t) * H + h) * D;
                    float a = s3_dot(qb, k, D) * sl;
                    if (a > thr) msk[cnt++] = (uint8_t)t;
                }
                s->flags[fi] = cnt;
                mixed++; sel_tokens += cnt;
            }
        }
    }
    long tot = (long)H * n * n;
    s->stats.exact = tot ? (double)exact / (double)tot : 0.0;
    s->stats.pure = tot ? (double)pure / (double)tot : 0.0;
    s->stats.mixed = tot ? (double)mixed / (double)tot : 0.0;
    s->stats.selected_frac = mixed ? (double)sel_tokens / ((double)mixed * S3_BLK) : 0.0;
    return 0;
}

void wubumm_sol3_get_stats(const wubumm_sol3 *s, wubumm_sol3_stats *out)
{
    if (s && out) *out = s->stats;
}

int wubumm_sol3_forward(wubumm_sol3 *s, const float *Q, const float *K, const float *V, float *O)
{
    if (!s || !Q || !K || !V || !O) return -1;
    const int H = s->H, D = s->D, n = s->n;
    const float sl = s->scale * S3_LOG2E;

    for (int qi = 0; qi < n; qi++) {
        int q0 = qi * S3_BLK, qn = (int)s->cnt[qi];
        for (int h = 0; h < H; h++) {
            float *base = (float *)malloc(sizeof(float) * (size_t)qn * (size_t)n);
            float *num = (float *)malloc(sizeof(float) * (size_t)qn * (size_t)D);
            float *den = (float *)malloc(sizeof(float) * (size_t)qn * sizeof(float));
            float *mx = (float *)malloc(sizeof(float) * (size_t)qn * sizeof(float));
            if (!base || !num || !den || !mx) {
                free(base); free(num); free(den); free(mx);
                return -2;
            }
            for (int r = 0; r < qn; r++) {
                const float *q = Q + ((size_t)(q0 + r) * H + h) * D;
                for (int j = 0; j < n; j++)
                    base[(size_t)r * n + j] =
                        s3_dot(q, s->kc + ((size_t)j * H + h) * D, D) * sl;
                mx[r] = -INFINITY;
                den[r] = 0.0f;
                memset(num + (size_t)r * D, 0, sizeof(float) * D);
            }
            /* pass 1: global row max over every participating logit */
            for (int r = 0; r < qn; r++) {
                const float *q = Q + ((size_t)(q0 + r) * H + h) * D;
                float m = -INFINITY;
                for (int j = 0; j < n; j++) {
                    int32_t f = s->flags[((size_t)h * n + qi) * n + j];
                    if (f != -1) {
                        float b = base[(size_t)r * n + j];
                        if (b > m) m = b;
                        continue;
                    }
                    int t0 = j * S3_BLK, tn = (int)s->cnt[j];
                    for (int t = 0; t < tn; t++) {
                        float v = s3_dot(q, K + ((size_t)(t0 + t) * H + h) * D, D) * sl;
                        if (v > m) m = v;
                    }
                }
                for (int j = 0; j < n; j++) {
                    int32_t f = s->flags[((size_t)h * n + qi) * n + j];
                    if (f <= 0) continue;   /* -1 exact, -2 pure, 0 mixed-no-token */
                    const uint8_t *msk = s->mask + (((size_t)h * n + qi) * n + j) * S3_BLK;
                    int t0 = j * S3_BLK;
                    for (int c = 0; c < f; c++) {
                        float v = s3_dot(q, K + ((size_t)(t0 + msk[c]) * H + h) * D, D) * sl;
                        if (v > m) m = v;
                    }
                }
                mx[r] = m;
            }
            /* pass 2: accumulate */
            for (int r = 0; r < qn; r++) {
                const int qrow = q0 + r;
                float *nrow = num + (size_t)r * D;
                float m = mx[r];
                for (int j = 0; j < n; j++) {
                    int32_t f = s->flags[((size_t)h * n + qi) * n + j];
                    int t0 = j * S3_BLK;
                    if (f != -1) {
                        float w = exp2f(base[(size_t)r * n + j] - m);
                        const float *vsum = s->vs + ((size_t)j * H + h) * D;
                        for (int d = 0; d < D; d++) nrow[d] += w * vsum[d];
                        den[r] += w * s->cnt[j];
                    }
                    if (f == -1) {
                        int tn = (int)s->cnt[j];
                        const float *q = Q + ((size_t)qrow * H + h) * D;
                        for (int t = 0; t < tn; t++) {
                            float v = s3_dot(q, K + ((size_t)(t0 + t) * H + h) * D, D) * sl;
                            float w = exp2f(v - m);
                            const float *vv = V + ((size_t)(t0 + t) * H + h) * D;
                            for (int d = 0; d < D; d++) nrow[d] += w * vv[d];
                            den[r] += w;
                        }
                    } else if (f > 0) {
                        const uint8_t *msk = s->mask + (((size_t)h * n + qi) * n + j) * S3_BLK;
                        float wb = exp2f(base[(size_t)r * n + j] - m);
                        const float *q = Q + ((size_t)qrow * H + h) * D;
                        for (int c = 0; c < f; c++) {
                            int t = msk[c];
                            float v = s3_dot(q, K + ((size_t)(t0 + t) * H + h) * D, D) * sl;
                            float w = exp2f(v - m) - wb;
                            const float *vv = V + ((size_t)(t0 + t) * H + h) * D;
                            for (int d = 0; d < D; d++) nrow[d] += w * vv[d];
                            den[r] += w;
                        }
                    }
                }
                float inv = den[r] > 0.0f ? 1.0f / den[r] : 0.0f;
                float *orow = O + ((size_t)qrow * H + h) * D;
                for (int d = 0; d < D; d++) orow[d] = nrow[d] * inv;
            }
            free(base); free(num); free(den); free(mx);
        }
    }
    return 0;
}

int wubumm_attn_dense_ref(const float *Q, const float *K, const float *V, float *O,
                          int tokens, int heads, int dim)
{
    if (!Q || !K || !V || !O || tokens <= 0 || heads <= 0 || dim <= 0) return -1;
    const float sl = 1.0f / sqrtf((float)dim);
    float *row = (float *)malloc(sizeof(float) * (size_t)tokens);
    if (!row) return -2;
    for (int h = 0; h < heads; h++) {
        for (int t = 0; t < tokens; t++) {
            const float *q = Q + ((size_t)t * heads + h) * dim;
            float m = -INFINITY;
            for (int s = 0; s < tokens; s++) {
                float v = s3_dot(q, K + ((size_t)s * heads + h) * dim, dim) * sl;
                row[s] = v;
                if (v > m) m = v;
            }
            double sum = 0.0;
            for (int s = 0; s < tokens; s++) {
                row[s] = expf(row[s] - m);
                sum += row[s];
            }
            float inv = (float)(1.0 / sum);
            float *o = O + ((size_t)t * heads + h) * dim;
            for (int d = 0; d < dim; d++) o[d] = 0.0f;
            for (int s = 0; s < tokens; s++) {
                float w = row[s] * inv;
                const float *v = V + ((size_t)s * heads + h) * dim;
                for (int d = 0; d < dim; d++) o[d] += w * v[d];
            }
        }
    }
    free(row);
    return 0;
}
