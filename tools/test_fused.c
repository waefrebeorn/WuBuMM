/*
 * tools/test_fused.c — test fused kernels: QKV, norm+residual, online attention.
 */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <time.h>

#include "wubumm_fused.h"
#include "wubumm_matmul.h"

static int fail = 0;
#define CHECK(cond, msg) do { if (!(cond)) { printf("  FAIL: %s\n", msg); fail++; } } while(0)

static void test_fused_qkv_f32(void) {
    printf("-- fused QKV (F32) --\n");
    int in_dim = 64, out_dim = 48;
    float *Wq = (float*)malloc((size_t)out_dim*in_dim*sizeof(float));
    float *Wk = (float*)malloc((size_t)out_dim*in_dim*sizeof(float));
    float *Wv = (float*)malloc((size_t)out_dim*in_dim*sizeof(float));
    float *x  = (float*)malloc((size_t)in_dim*sizeof(float));
    float *qf = (float*)malloc((size_t)out_dim*sizeof(float));
    float *kf = (float*)malloc((size_t)out_dim*sizeof(float));
    float *vf = (float*)malloc((size_t)out_dim*sizeof(float));
    float *qs = (float*)malloc((size_t)out_dim*sizeof(float));
    float *ks = (float*)malloc((size_t)out_dim*sizeof(float));
    float *vs = (float*)malloc((size_t)out_dim*sizeof(float));

    for (int i = 0; i < out_dim*in_dim; i++) {
        Wq[i] = (float)(rand()%100)/100.0f - 0.5f;
        Wk[i] = (float)(rand()%100)/100.0f - 0.5f;
        Wv[i] = (float)(rand()%100)/100.0f - 0.5f;
    }
    for (int i = 0; i < in_dim; i++) x[i] = (float)(rand()%100)/100.0f - 0.5f;

    /* Fused */
    wubumm_fused_qkv_f32(Wq, Wk, Wv, x, qf, kf, vf, out_dim, in_dim);
    /* Separate (reference) */
    wubumm_gemv_f32(Wq, x, qs, out_dim, in_dim);
    wubumm_gemv_f32(Wk, x, ks, out_dim, in_dim);
    wubumm_gemv_f32(Wv, x, vs, out_dim, in_dim);

    float max_diff = 0;
    for (int i = 0; i < out_dim; i++) {
        float dq = fabsf(qf[i]-qs[i]);
        float dk = fabsf(kf[i]-ks[i]);
        float dv = fabsf(vf[i]-vs[i]);
        if (dq > max_diff) max_diff = dq;
        if (dk > max_diff) max_diff = dk;
        if (dv > max_diff) max_diff = dv;
    }
    printf("  max diff vs separate: %.6e\n", max_diff);
    CHECK(max_diff < 1e-4f, "fused QKV F32 matches separate");
    free(Wq);free(Wk);free(Wv);free(x);free(qf);free(kf);free(vf);free(qs);free(ks);free(vs);
}

static void test_fused_qkv_bf16(void) {
    printf("-- fused QKV (BF16) --\n");
    int in_dim = 64, out_dim = 48;
    float *Wq_f = (float*)malloc((size_t)out_dim*in_dim*sizeof(float));
    float *Wk_f = (float*)malloc((size_t)out_dim*in_dim*sizeof(float));
    float *Wv_f = (float*)malloc((size_t)out_dim*in_dim*sizeof(float));
    uint16_t *Wq = (uint16_t*)malloc((size_t)out_dim*in_dim*sizeof(uint16_t));
    uint16_t *Wk = (uint16_t*)malloc((size_t)out_dim*in_dim*sizeof(uint16_t));
    uint16_t *Wv = (uint16_t*)malloc((size_t)out_dim*in_dim*sizeof(uint16_t));
    float *x  = (float*)malloc((size_t)in_dim*sizeof(float));
    float *qf = (float*)malloc((size_t)out_dim*sizeof(float));
    float *kf = (float*)malloc((size_t)out_dim*sizeof(float));
    float *vf = (float*)malloc((size_t)out_dim*sizeof(float));
    float *qs = (float*)malloc((size_t)out_dim*sizeof(float));
    float *ks = (float*)malloc((size_t)out_dim*sizeof(float));
    float *vs = (float*)malloc((size_t)out_dim*sizeof(float));

    for (int i = 0; i < out_dim*in_dim; i++) {
        Wq_f[i] = (float)(rand()%100)/100.0f - 0.5f;
        Wk_f[i] = (float)(rand()%100)/100.0f - 0.5f;
        Wv_f[i] = (float)(rand()%100)/100.0f - 0.5f;
        Wq[i] = 0; Wk[i] = 0; Wv[i] = 0;
        /* Convert to BF16 and back to get the BF16 approximation */
        float t = Wq_f[i]; uint16_t b;
        uint32_t u; memcpy(&u, &t, 4);
        b = (uint16_t)((u + 0x7fff + ((u>>16)&1)) >> 16);
        Wq[i] = b;
        t = Wk_f[i]; memcpy(&u, &t, 4);
        Wk[i] = (uint16_t)((u + 0x7fff + ((u>>16)&1)) >> 16);
        t = Wv_f[i]; memcpy(&u, &t, 4);
        Wv[i] = (uint16_t)((u + 0x7fff + ((u>>16)&1)) >> 16);
    }
    for (int i = 0; i < in_dim; i++) x[i] = (float)(rand()%100)/100.0f - 0.5f;

    /* Fused BF16 */
    wubumm_fused_qkv_bf16(Wq, Wk, Wv, x, qf, kf, vf, out_dim, in_dim);
    /* Separate BF16 reference */
    wubumm_gemv_bf16(Wq, x, qs, out_dim, in_dim);
    wubumm_gemv_bf16(Wk, x, ks, out_dim, in_dim);
    wubumm_gemv_bf16(Wv, x, vs, out_dim, in_dim);

    float max_diff = 0;
    for (int i = 0; i < out_dim; i++) {
        float dq = fabsf(qf[i]-qs[i]);
        float dk = fabsf(kf[i]-ks[i]);
        float dv = fabsf(vf[i]-vs[i]);
        if (dq > max_diff) max_diff = dq;
        if (dk > max_diff) max_diff = dk;
        if (dv > max_diff) max_diff = dv;
    }
    printf("  max diff vs separate BF16: %.6e\n", max_diff);
    CHECK(max_diff < 1e-4f, "fused QKV BF16 matches separate");
    free(Wq_f);free(Wk_f);free(Wv_f);free(Wq);free(Wk);free(Wv);free(x);
    free(qf);free(kf);free(vf);free(qs);free(ks);free(vs);
}

static void test_fused_norm_residual(void) {
    printf("-- fused norm+residual --\n");
    int d = 256;
    float *x = (float*)malloc((size_t)d*sizeof(float));
    float *w = (float*)malloc((size_t)d*sizeof(float));
    float *b = (float*)malloc((size_t)d*sizeof(float));
    float *r = (float*)malloc((size_t)d*sizeof(float));
    float *y  = (float*)malloc((size_t)d*sizeof(float));

    for (int i = 0; i < d; i++) {
        x[i] = (float)(rand()%100)/50.0f - 1.0f;
        w[i] = 1.0f; b[i] = 0.0f;
        r[i] = (float)(rand()%100)/100.0f - 0.5f;
    }

    /* Fused */
    memcpy(y, x, d*sizeof(float));
    wubumm_fused_norm_residual(y, w, b, r, d, 1e-5f);

    /* Reference: separate norm then add */
    /* norm */
    double mean = 0, var = 0;
    for (int i = 0; i < d; i++) mean += x[i];
    mean /= d;
    for (int i = 0; i < d; i++) { double t = x[i]-mean; var += t*t; }
    var /= d;
    float inv = 1.0f/sqrtf((float)var + 1e-5f);
    float ref[256];
    for (int i = 0; i < d; i++)
        ref[i] = (float)((x[i]-mean)*inv) * w[i] + b[i] + r[i];

    float max_diff = 0;
    for (int i = 0; i < d; i++) {
        float diff = fabsf(y[i]-ref[i]);
        if (diff > max_diff) max_diff = diff;
    }
    printf("  max diff vs reference: %.6e\n", max_diff);
    CHECK(max_diff < 1e-5f, "fused norm+residual matches reference");
    free(x);free(w);free(b);free(r);free(y);
}

static void test_online_attention(void) {
    printf("-- online fused attention --\n");
    int seq_len = 32, head_dim = 64;
    float *q  = (float*)malloc((size_t)head_dim*sizeof(float));
    float *keys = (float*)malloc((size_t)seq_len*head_dim*sizeof(float));
    float *vals = (float*)malloc((size_t)seq_len*head_dim*sizeof(float));
    float *out_online = (float*)malloc((size_t)head_dim*sizeof(float));
    float *out_ref   = (float*)malloc((size_t)head_dim*sizeof(float));

    for (int i = 0; i < head_dim; i++) q[i] = (float)(rand()%100)/100.0f - 0.5f;
    for (int i = 0; i < seq_len*head_dim; i++) {
        keys[i] = (float)(rand()%100)/100.0f - 0.5f;
        vals[i] = (float)(rand()%100)/100.0f - 0.5f;
    }

    float scale = 1.0f/sqrtf((float)head_dim);

    /* Online fused */
    wubumm_fused_online_attention(q, keys, vals, seq_len, head_dim, scale, out_online);

    /* Reference: full attention matrix */
    float *scores = (float*)malloc((size_t)seq_len*sizeof(float));
    memset(out_ref, 0, head_dim*sizeof(float));
    for (int j = 0; j < seq_len; j++) {
        double dot = 0;
        for (int i = 0; i < head_dim; i++) dot += (double)q[i]*keys[j*head_dim+i];
        scores[j] = (float)dot * scale;
    }
    float max_s = -INFINITY;
    for (int j = 0; j < seq_len; j++) if (scores[j] > max_s) max_s = scores[j];
    double sum = 0;
    for (int j = 0; j < seq_len; j++) { scores[j] = expf(scores[j]-max_s); sum += scores[j]; }
    for (int j = 0; j < seq_len; j++) scores[j] /= (float)sum;
    for (int j = 0; j < seq_len; j++) {
        for (int i = 0; i < head_dim; i++)
            out_ref[i] += scores[j] * vals[j*head_dim+i];
    }

    float max_diff = 0;
    for (int i = 0; i < head_dim; i++) {
        float diff = fabsf(out_online[i]-out_ref[i]);
        if (diff > max_diff) max_diff = diff;
    }
    printf("  max diff vs full attention: %.6e\n", max_diff);
    CHECK(max_diff < 1e-4f, "online attention matches full attention");
    free(q);free(keys);free(vals);free(out_online);free(out_ref);free(scores);
}

static void bench_fused_qkv(void) {
    printf("-- benchmark: fused vs separate QKV --\n");
    int in_dim = 2048, out_dim = 2048;
    float *Wq = (float*)malloc((size_t)out_dim*in_dim*sizeof(float));
    float *Wk = (float*)malloc((size_t)out_dim*in_dim*sizeof(float));
    float *Wv = (float*)malloc((size_t)out_dim*in_dim*sizeof(float));
    float *x  = (float*)malloc((size_t)in_dim*sizeof(float));
    float *q  = (float*)malloc((size_t)out_dim*sizeof(float));
    float *k  = (float*)malloc((size_t)out_dim*sizeof(float));
    float *v  = (float*)malloc((size_t)out_dim*sizeof(float));

    for (size_t i = 0; i < (size_t)out_dim*in_dim; i++) {
        Wq[i] = (float)(rand()%100)/100.0f - 0.5f;
        Wk[i] = (float)(rand()%100)/100.0f - 0.5f;
        Wv[i] = (float)(rand()%100)/100.0f - 0.5f;
    }
    for (int i = 0; i < in_dim; i++) x[i] = (float)(rand()%100)/100.0f - 0.5f;

    int N = 100;
    clock_t t0, t1;

    /* Separate */
    t0 = clock();
    for (int n = 0; n < N; n++) {
        wubumm_gemv_f32(Wq, x, q, out_dim, in_dim);
        wubumm_gemv_f32(Wk, x, k, out_dim, in_dim);
        wubumm_gemv_f32(Wv, x, v, out_dim, in_dim);
    }
    t1 = clock();
    double t_sep = (double)(t1-t0)/CLOCKS_PER_SEC;

    /* Fused */
    t0 = clock();
    for (int n = 0; n < N; n++) {
        wubumm_fused_qkv_f32(Wq, Wk, Wv, x, q, k, v, out_dim, in_dim);
    }
    t1 = clock();
    double t_fused = (double)(t1-t0)/CLOCKS_PER_SEC;

    printf("  separate: %.3f ms (%d iters)\n", t_sep*1000, N);
    printf("  fused:    %.3f ms (%d iters)\n", t_fused*1000, N);
    printf("  speedup:   %.2fx\n", t_sep/t_fused);
    free(Wq);free(Wk);free(Wv);free(x);free(q);free(k);free(v);
}

int main(void) {
    srand(42);
    printf("=== WuBuMM fused kernel tests ===\n");
    test_fused_qkv_f32();
    test_fused_qkv_bf16();
    test_fused_norm_residual();
    test_online_attention();
    bench_fused_qkv();
    printf("\n=== %s ===\n", fail ? "SOME FAILED" : "ALL PASSED");
    return fail ? 1 : 0;
}
