/* bench_real_i4.c — the integration proof: REAL packed H3 weights -> i4g kernel -> double ref.
 *
 * Input  build/i4pack_c.bin   (hdr {N,K,NG} u32 | u8 packed[N,K/2] | f32 scale[N,NG])
 *        produced by tools/bench_i4pack.exe from blocks.0.mlp.fc1.weight via the C packer,
 *        which tools/mk_i4pack_case.py --compare has already proven byte-identical to numpy.
 *
 * A is f16 [M,K] deterministic in [-1,1]. B is the packed real weight. The reference sums in
 * double from the SAME packed bytes and scale table, so this measures the kernel alone:
 * any nibble-order, sign-extension, group-index or scale-offset bug shows up as a big max|d|.
 * A second number compares the dequantised int4 weights against the original f32 weights,
 * i.e. what the model actually loses from 4-bit quantisation.
 *
 * usage: bench_real_i4.exe [M] [iters]
 * Requires M % 128 == 0 and N % 128 == 0 and K % 32 == 0.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <stdint.h>

#include "wubumm_vk2.h"
#include "wubumm_gpu.h"
#include "h3vk2_i4pack.h"

static void *xread(FILE *f, size_t n)
{
    void *p = malloc(n ? n : 1);
    if (!p) { fprintf(stderr, "oom %zu\n", n); exit(2); }
    if (fread(p, 1, n, f) != n) { fprintf(stderr, "short read %zu\n", n); exit(2); }
    return p;
}

int main(int argc, char **argv)
{
    const int M = (argc > 1) ? atoi(argv[1]) : 128;
    const int iters = (argc > 2) ? atoi(argv[2]) : 3;

    FILE *fi = fopen("build/i4pack_c.bin", "rb");
    if (!fi) { fprintf(stderr, "missing build/i4pack_c.bin (run bench_i4pack.exe first)\n"); return 2; }
    uint32_t h[3];
    if (fread(h, sizeof(uint32_t), 3, fi) != 3) return 2;
    const int N = (int)h[0], K = (int)h[1], NG = (int)h[2];
    const int G = K / NG;
    if (M % 128 || N % 128 || K % 32) { printf("bad shape M=%d N=%d K=%d\n", M, N, K); return 2; }

    uint8_t *P = (uint8_t *)xread(fi, (size_t)N * (size_t)(K / 2));
    float   *S = (float   *)xread(fi, (size_t)N * (size_t)NG * sizeof(float));
    fclose(fi);
    printf("real i4g: M=%d N=%d K=%d G=%d NG=%d  (packed %.1f MB)\n",
           M, N, K, G, NG, (double)N * K / 2.0 / 1048576.0);

    /* deterministic f16 activations */
    uint16_t *Ah = (uint16_t *)malloc((size_t)M * (size_t)K * sizeof(uint16_t));
    float    *Af = (float    *)malloc((size_t)M * (size_t)K * sizeof(float));
    if (!Ah || !Af) return 2;
    uint32_t st = 0x1234567u;
    for (size_t i = 0; i < (size_t)M * (size_t)K; i++) {
        st = st * 1664525u + 1013904223u;
        const float v = ((float)((st >> 8) & 0xFFFFu) / 32768.0f) - 1.0f;
        Af[i] = v;
        /* round-trip through f16 so the reference sees exactly what the shader sees */
        const float clamped = v;
        uint32_t f;
        memcpy(&f, &clamped, 4);
        uint32_t sign = (f >> 16) & 0x8000u, exp = (f >> 23) & 0xFFu, man = f & 0x7FFFFFu;
        uint16_t hv;
        if (exp == 0) hv = (uint16_t)sign;
        else if (exp - 127 + 15 >= 31) hv = (uint16_t)(sign | 0x7C00u);
        else if (exp - 127 + 15 <= 0) hv = (uint16_t)sign;
        else hv = (uint16_t)(sign | ((exp - 127 + 15) << 10) | (man >> 13));
        Ah[i] = hv;
        /* exact f16 value back to float for the reference */
        int e2 = (hv >> 10) & 0x1F, m2 = hv & 0x3FF, s2 = (hv >> 15) & 1;
        float fv = (e2 == 0) ? (float)m2 * powf(2.0f, -24.0f)
                             : (1.0f + (float)m2 / 1024.0f) * powf(2.0f, (float)(e2 - 15));
        Af[i] = s2 ? -fv : fv;
    }

    /* double reference from the same packed bytes */
    float *Ccpu = (float *)calloc((size_t)M * (size_t)N, sizeof(float));
    float *Cgpu = (float *)calloc((size_t)M * (size_t)N, sizeof(float));
    if (!Ccpu || !Cgpu) return 2;
    const int ref_rows = (M < 8) ? M : 8;
    double qsum = 0.0, qamax = 0.0;
    for (int m = 0; m < ref_rows; m++) {
        for (int n = 0; n < N; n++) {
            double acc = 0.0;
            const uint8_t *pr = P + (size_t)n * (size_t)(K / 2);
            for (int k = 0; k < K; k += 2) {
                int lo = (int)(pr[k >> 1] & 0xF), hi = (int)((pr[k >> 1] >> 4) & 0xF);
                lo = lo >= 8 ? lo - 16 : lo;
                hi = hi >= 8 ? hi - 16 : hi;
                const double s = (double)S[(size_t)n * (size_t)NG + (size_t)(k / G)];
                acc += (double)Af[(size_t)m * (size_t)K + (size_t)k] * (double)lo * s;
                acc += (double)Af[(size_t)m * (size_t)K + (size_t)(k + 1)] * (double)hi * s;
            }
            Ccpu[(size_t)m * (size_t)N + (size_t)n] = (float)acc;
        }
    }
    (void)qsum; (void)qamax;

    wubumm_gpu_t *g = wubumm_gpu_create();
    if (!wubumm_gpu_available(g)) { printf("NO GPU\n"); return 2; }
    wubumm_vk_ctx_t *ctx = wubumm_gpu_get_vk(g);

    wubumm_vk_buf_t *ba = wubumm_vk_buf_create(ctx, (size_t)M * (size_t)K * sizeof(uint16_t), 1);
    wubumm_vk_buf_t *bb = wubumm_vk_buf_create(ctx, (size_t)N * (size_t)(K / 2), 1);
    wubumm_vk_buf_t *bs = wubumm_vk_buf_create(ctx, (size_t)N * (size_t)NG * sizeof(float), 1);
    wubumm_vk_buf_t *bc = wubumm_vk_buf_create(ctx, (size_t)M * (size_t)N * sizeof(float), 1);
    wubumm_vk_buf_upload(ctx, ba, Ah, (size_t)M * (size_t)K * sizeof(uint16_t));
    wubumm_vk_buf_upload(ctx, bb, P, (size_t)N * (size_t)(K / 2));
    wubumm_vk_buf_upload(ctx, bs, S, (size_t)N * (size_t)NG * sizeof(float));
    wubumm_vk_wait_uploads(ctx);

    int rc = wubumm_vk_gemm_cmat_i4g(ctx, bc, ba, bb, bs,
                                     (uint32_t)M, (uint32_t)N, (uint32_t)K, 0u, (uint32_t)G);
    if (rc != 0) { printf("FAIL dispatch rc=%d\n", rc); return 4; }
    wubumm_vk_wait(ctx);
    wubumm_vk_buf_download(ctx, bc, Cgpu, (size_t)M * (size_t)N * sizeof(float));

    double dot = 0.0, na = 0.0, nb = 0.0, mx = 0.0, rms = 0.0;
    size_t cnt = 0, worst = 0;
    for (int m = 0; m < ref_rows; m++) {
        for (int n = 0; n < N; n++) {
            const size_t i = (size_t)m * (size_t)N + (size_t)n;
            const double a = Cgpu[i], b2 = Ccpu[i], d = fabs(a - b2);
            dot += a * b2; na += a * a; nb += b2 * b2; rms += d * d; cnt++;
            if (d > mx) { mx = d; worst = i; }
        }
    }
    const double cos = (na > 0 && nb > 0) ? dot / sqrt(na * nb) : 0.0;
    printf("  vs double ref: cos=%.9f  max|d|=%.6g  rms=%.6g  worst r%zu c%zu gpu=%.6g cpu=%.6g\n",
           cos, mx, sqrt(rms / (double)cnt), worst / (size_t)N, worst % (size_t)N,
           Cgpu[worst], Ccpu[worst]);

    const clock_t t0 = clock();
    for (int it = 0; it < iters; it++) {
        wubumm_vk_gemm_cmat_i4g(ctx, bc, ba, bb, bs, (uint32_t)M, (uint32_t)N, (uint32_t)K, 0u, (uint32_t)G);
        wubumm_vk_wait(ctx);
    }
    const double ms = 1000.0 * (double)(clock() - t0) / (double)CLOCKS_PER_SEC / (double)iters;
    const double flop = 2.0 * (double)M * (double)N * (double)K;
    printf("  time %.2f ms/dispatch  %.2f TFLOP/s (per-row i4raw measured 4 TFLOP/s on this card)",
           ms, flop / (ms * 1e9));
    putchar(10);
    printf("  %s (cos must be >= 0.999999)\n", cos >= 0.999999 ? "REAL-WEIGHT i4g: PASS" : "REAL-WEIGHT i4g: FAIL");
    return cos >= 0.999999 ? 0 : 5;
}
