/* test_conv2d_gpu.c — verify the Vulkan TAE conv against an independent CPU reference.
 *
 * This is deliberately narrower than a full decoder: it exercises the risky parts in
 * isolation first - the shader's padding logic, the [tap][co] weight packing, the push
 * constant order, and the dispatch wrapper's grid sizing - before any pipeline is built on
 * top of them. One dispatch of the tiny case is milliseconds of GPU time.
 *
 * The CPU side here is a naive, independently written triple loop (not the optimised conv in
 * tae_decode.c), so agreement means the shader is right rather than that two copies of the
 * same bug agree.
 *
 * build: see build_conv_test.bat
 * usage: test_conv2d_gpu.exe
 */
#include "../src/wubumm_vk2.h"

#include <windows.h>   /* QueryPerformanceCounter for the timing case */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct { float *w, *wp, *b; int ci, co, k; } layer_t;

static unsigned rng = 12345u;
static float frand(void) {
    rng = rng * 1664525u + 1013904223u;
    return (float)(rng >> 8) / 16777216.0f - 0.5f;
}

/* weights [co][ci][k][k] -> packed [tap][co], tap = (i*k + ky)*k + kx */
static void pack(layer_t *L) {
    L->wp = malloc((size_t)L->ci * L->k * L->k * L->co * sizeof(float));
    for (int i = 0; i < L->ci; i++)
        for (int ky = 0; ky < L->k; ky++)
            for (int kx = 0; kx < L->k; kx++)
                for (int o = 0; o < L->co; o++)
                    L->wp[((i * L->k + ky) * L->k + kx) * L->co + o] =
                        L->w[((o * L->ci + i) * L->k + ky) * L->k + kx];
}

/* independent reference: for every output element, sum every tap in (i, ky, kx) order */
static void cpu_ref(const layer_t *L, const float *in, float *out, int h, int w) {
    const int r = L->k / 2;
    for (int o = 0; o < L->co; o++)
        for (int y = 0; y < h; y++)
            for (int x = 0; x < w; x++) {
                double acc = L->b ? L->b[o] : 0.0;
                for (int i = 0; i < L->ci; i++)
                    for (int ky = 0; ky < L->k; ky++) {
                        int sy = y + ky - r;
                        if (sy < 0 || sy >= h) continue;
                        for (int kx = 0; kx < L->k; kx++) {
                            int sx = x + kx - r;
                            if (sx < 0 || sx >= w) continue;
                            acc += (double)L->w[((o * L->ci + i) * L->k + ky) * L->k + kx] *
                                   (double)in[((size_t)i * h + sy) * w + sx];
                        }
                    }
                out[((size_t)o * h + y) * w + x] = (float)acc;
            }
}

static int run_case(wubumm_vk_ctx_t *ctx, int ci, int co, int k, int h, int w,
                    int has_bias, const char *label, int time_iters, int tiled) {
    layer_t L = {0};
    L.ci = ci; L.co = co; L.k = k;
    L.w = malloc((size_t)ci * co * k * k * sizeof(float));
    for (size_t i = 0; i < (size_t)ci * co * k * k; i++) L.w[i] = frand();
    if (has_bias) { L.b = malloc((size_t)co * sizeof(float)); for (int o = 0; o < co; o++) L.b[o] = frand(); }
    pack(&L);

    const size_t n_in = (size_t)ci * h * w, n_out = (size_t)co * h * w;
    float *in = malloc(n_in * sizeof(float));
    for (size_t i = 0; i < n_in; i++) in[i] = frand();

    float *want = malloc(n_out * sizeof(float));
    float *got = malloc(n_out * sizeof(float));
    cpu_ref(&L, in, want, h, w);

    wubumm_vk_buf_t *bin = wubumm_vk_buf_create(ctx, n_in * sizeof(float), 0);
    wubumm_vk_buf_t *bw = wubumm_vk_buf_create(ctx, (size_t)ci * k * k * co * sizeof(float), 0);
    wubumm_vk_buf_t *bb = wubumm_vk_buf_create(ctx, 4u > (size_t)co * sizeof(float) ? 4u : (size_t)co * sizeof(float), 0);
    wubumm_vk_buf_t *bout = wubumm_vk_buf_create(ctx, n_out * sizeof(float), 0);
    if (!bin || !bw || !bb || !bout) { printf("  FAIL %s: buffer allocation\n", label); return 1; }

    wubumm_vk_buf_upload(ctx, bin, in, n_in * sizeof(float));
    wubumm_vk_buf_upload(ctx, bw, L.wp, (size_t)ci * k * k * co * sizeof(float));
    float dummy = 0.0f;
    wubumm_vk_buf_upload(ctx, bb, has_bias ? (const void *)L.b : (const void *)&dummy,
                         has_bias ? (size_t)co * sizeof(float) : sizeof(float));
    wubumm_vk_wait(ctx);

    const uint32_t uci = (uint32_t)ci, uco = (uint32_t)co, uk = (uint32_t)k;
    const uint32_t uh = (uint32_t)h, uw = (uint32_t)w, ub = has_bias ? 1u : 0u;
    int rc;
    if (tiled == 4)      rc = wubumm_vk_conv2d_tae_tiled8x4(ctx, bout, bin, bw, bb, uci, uco, uk, uh, uw, ub);
    else if (tiled == 3) rc = wubumm_vk_conv2d_tae_tiled8w(ctx, bout, bin, bw, bb, uci, uco, uk, uh, uw, ub);
    else if (tiled == 2) rc = wubumm_vk_conv2d_tae_tiled8(ctx, bout, bin, bw, bb, uci, uco, uk, uh, uw, ub);
    else if (tiled == 1) rc = wubumm_vk_conv2d_tae_tiled(ctx, bout, bin, bw, bb, uci, uco, uk, uh, uw, ub);
    else                 rc = wubumm_vk_conv2d_tae(ctx, bout, bin, bw, bb, uci, uco, uk, uh, uw, ub);
    if (rc != 0) { printf("  FAIL %s: dispatch returned %d\n", label, rc); return 1; }
    wubumm_vk_wait(ctx);
    wubumm_vk_buf_download(ctx, bout, got, n_out * sizeof(float));

    double worst = 0.0;
    for (size_t i = 0; i < n_out; i++) {
        double d = fabs((double)got[i] - (double)want[i]);
        if (d > worst) worst = d;
    }
    double ms = 0.0;
    if (time_iters > 0) {
        LARGE_INTEGER f, a, b2;
        QueryPerformanceFrequency(&f);
        QueryPerformanceCounter(&a);
        for (int it = 0; it < time_iters; it++) {
            if (tiled == 4)      wubumm_vk_conv2d_tae_tiled8x4(ctx, bout, bin, bw, bb, uci, uco, uk, uh, uw, ub);
            else if (tiled == 3) wubumm_vk_conv2d_tae_tiled8w(ctx, bout, bin, bw, bb, uci, uco, uk, uh, uw, ub);
            else if (tiled == 2) wubumm_vk_conv2d_tae_tiled8(ctx, bout, bin, bw, bb, uci, uco, uk, uh, uw, ub);
            else if (tiled == 1) wubumm_vk_conv2d_tae_tiled(ctx, bout, bin, bw, bb, uci, uco, uk, uh, uw, ub);
            else                 wubumm_vk_conv2d_tae(ctx, bout, bin, bw, bb, uci, uco, uk, uh, uw, ub);
        }
        wubumm_vk_wait(ctx);
        QueryPerformanceCounter(&b2);
        ms = (double)(b2.QuadPart - a.QuadPart) * 1000.0 / (double)f.QuadPart / (double)time_iters;
    }

    const int ok = worst < 1e-4;
    printf("  %s %-28s ci=%d co=%d %dx%d %s  max|diff|=%.3e%s\n",
           ok ? "PASS" : "FAIL", label, ci, co, h, w, has_bias ? "bias" : "nobias", worst,
           time_iters > 0 ? "" : "");
    if (time_iters > 0 && ok) {
        double macs = (double)ci * co * k * k * (double)h * (double)w;
        printf("       %.3f ms  (%.1f GMAC/s, %.1f GFLOPS)\n",
               ms, macs / (ms * 1e-3) / 1e9, 2.0 * macs / (ms * 1e-3) / 1e9);
    }

    free(L.w); free(L.wp); free(L.b); free(in); free(want); free(got);
    return ok ? 0 : 1;
}

int main(int argc, char **argv) {
    wubumm_vk_ctx_t *ctx = wubumm_vk2_create();
    if (!ctx) { printf("FAIL: could not create a Vulkan context\n"); return 1; }
    printf("device: %s\n\n", wubumm_vk_device_name(ctx));

    /* --profile: exactly ONE tiled8 dispatch at 128x128, so a profiler sees a clean single
     * launch instead of having to find it among the correctness cases and timing loops. */
    if (argc > 1 && strcmp(argv[1], "--profile") == 0) {
        const int rc = run_case(ctx, 64, 64, 3, 128, 128, 1, "profile tiled8", 0, 2);
        wubumm_vk2_destroy(ctx);
        return rc;
    }

    int fails = 0;
    printf("== shader correctness vs independent CPU reference ==\n");
    fails += run_case(ctx, 5, 7, 3, 6, 5, 1, "tiny, bias", 0, 0);
    fails += run_case(ctx, 5, 7, 3, 6, 5, 0, "tiny, no bias", 0, 0);
    fails += run_case(ctx, 1, 1, 3, 4, 4, 1, "single channel", 0, 0);
    fails += run_case(ctx, 24, 96, 3, 8, 8, 1, "module 1 shape", 0, 0);
    fails += run_case(ctx, 64, 64, 3, 16, 16, 1, "block conv at 16x16", 0, 0);
    fails += run_case(ctx, 96, 64, 3, 16, 16, 1, "96->64 transition", 0, 0);

    printf("\n== tiled kernel correctness (co % 4 == 0 shapes) ==\n");
    fails += run_case(ctx, 24, 96, 3, 8, 8, 1, "tiled 24->96 8x8", 0, 1);
    fails += run_case(ctx, 64, 64, 3, 16, 16, 1, "tiled 64->64 16x16", 0, 1);
    fails += run_case(ctx, 96, 64, 3, 16, 16, 1, "tiled 96->64 16x16", 0, 1);
    fails += run_case(ctx, 64, 64, 3, 37, 41, 1, "tiled odd size 37x41", 0, 1);
    fails += run_case(ctx, 96, 96, 3, 16, 16, 1, "tiled8 96->96 16x16", 0, 2);
    fails += run_case(ctx, 96, 96, 3, 16, 16, 1, "tiled8w 96->96 16x16", 0, 3);
    fails += run_case(ctx, 96, 64, 3, 16, 16, 1, "tiled8w 96->64 16x16", 0, 3);
    fails += run_case(ctx, 64, 64, 3, 37, 41, 1, "tiled8w odd 37x41", 0, 3);
    fails += run_case(ctx, 96, 96, 3, 16, 16, 1, "tiled8x4 96->96 16x16", 0, 4);
    fails += run_case(ctx, 96, 64, 3, 16, 16, 1, "tiled8x4 96->64 16x16", 0, 4);
    fails += run_case(ctx, 64, 64, 3, 37, 41, 1, "tiled8x4 odd 37x41", 0, 4);
    fails += run_case(ctx, 64, 64, 3, 37, 41, 1, "tiled8 odd size 37x41", 0, 2);

    printf("\n== timing: untiled vs tiled4 vs tiled8 ==\n");
    fails += run_case(ctx, 64, 64, 3, 128, 128, 1, "untiled 64->64 128x128", 20, 0);
    fails += run_case(ctx, 64, 64, 3, 128, 128, 1, "tiled   64->64 128x128", 20, 1);
    fails += run_case(ctx, 64, 64, 3, 128, 128, 1, "tiled8  64->64 128x128", 20, 2);
    fails += run_case(ctx, 64, 64, 3, 128, 128, 1, "tiled8w 64->64 128x128", 20, 3);
    fails += run_case(ctx, 64, 64, 3, 128, 128, 1, "tiled8x4 64->64 128x128", 20, 4);

    /* the whole point: how the last-scale block compares to the 14 GFLOPS CPU */
    printf("\n== reference points ==\n");
    printf("  CPU measured this session: ~14 GFLOPS (137-150 us/pixel at 512x512 output)\n");
    printf("  a full TAE frame at 768x768 is 1.19 TFLOP\n");

    wubumm_vk2_destroy(ctx);
    printf("\n%s (%d failure(s))\n", fails ? "RESULT: FAIL" : "RESULT: PASS", fails);
    return fails ? 1 : 0;
}
