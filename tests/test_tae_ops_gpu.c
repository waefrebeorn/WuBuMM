/* test_tae_ops_gpu.c — verify the TAE elementwise/resample shader against the CPU formulas.
 *
 * The CPU side repeats the reference formulas literally (max(x,0), tanh(x/3)*3, x >> 1 nearest)
 * rather than calling into tae_decode.c, so agreement means the shader matches the documented
 * semantics instead of two copies of one function agreeing with each other.
 *
 * The final case checks that an unknown mode writes NaN: a shader that silently copied its
 * input would let a wiring mistake look like a working pass.
 *
 * build: build_conv_test.bat   usage: test_tae_ops_gpu.exe
 */
#include "../src/wubumm_vk2.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static unsigned rng = 987654321u;
static float frand(void) {
    rng = rng * 1664525u + 1013904223u;
    return (float)(rng >> 8) / 16777216.0f * 4.0f - 2.0f;   /* -2..2, so relu/clamp both bite */
}

static int case_elementwise(wubumm_vk_ctx_t *ctx, uint32_t mode, const char *label) {
    enum { N = 4096 };
    float a[N], b[N], want[N], got[N];
    for (int i = 0; i < N; i++) { a[i] = frand(); b[i] = frand(); }

    for (int i = 0; i < N; i++) {
        switch (mode) {
            case 0: want[i] = a[i] < 0.0f ? 0.0f : a[i]; break;
            case 1: want[i] = tanhf(a[i] / 3.0f) * 3.0f; break;
            case 3: want[i] = a[i] + b[i]; break;
            case 4: { float s = a[i] + b[i]; want[i] = s < 0.0f ? 0.0f : s; } break;
            default: want[i] = 0.0f;
        }
    }

    wubumm_vk_buf_t *ba = wubumm_vk_buf_create(ctx, sizeof(a), 0);
    wubumm_vk_buf_t *bb = wubumm_vk_buf_create(ctx, sizeof(b), 0);
    wubumm_vk_buf_t *bo = wubumm_vk_buf_create(ctx, sizeof(got), 0);
    wubumm_vk_buf_upload(ctx, ba, a, sizeof(a));
    wubumm_vk_buf_upload(ctx, bb, b, sizeof(b));
    wubumm_vk_wait(ctx);

    if (wubumm_vk_tae_op(ctx, bo, ba, bb, mode, N, 0, 0, 0) != 0) {
        printf("  FAIL %-10s dispatch error\n", label);
        return 1;
    }
    wubumm_vk_wait(ctx);
    wubumm_vk_buf_download(ctx, bo, got, sizeof(got));

    double worst = 0.0;
    for (int i = 0; i < N; i++) {
        double d = fabs((double)got[i] - (double)want[i]);
        if (d > worst) worst = d;
    }
    int ok = worst < 1e-6;
    printf("  %s %-10s max|diff|=%.3e\n", ok ? "PASS" : "FAIL", label, worst);
    return ok ? 0 : 1;
}

static int case_upsample(wubumm_vk_ctx_t *ctx) {
    enum { C = 3, H = 7, W = 5 };   /* odd sizes: catches a >>1 vs ratio mistake */
    float a[C * H * W], want[C * 2 * H * 2 * W], got[C * 2 * H * 2 * W];
    for (int i = 0; i < C * H * W; i++) a[i] = frand();

    for (int ch = 0; ch < C; ch++)
        for (int y = 0; y < H * 2; y++)
            for (int x = 0; x < W * 2; x++)
                want[ch * 4 * H * W + y * 2 * W + x] = a[ch * H * W + (y >> 1) * W + (x >> 1)];

    wubumm_vk_buf_t *ba = wubumm_vk_buf_create(ctx, sizeof(a), 0);
    wubumm_vk_buf_t *bd = wubumm_vk_buf_create(ctx, 4, 0);
    wubumm_vk_buf_t *bo = wubumm_vk_buf_create(ctx, sizeof(got), 0);
    wubumm_vk_buf_upload(ctx, ba, a, sizeof(a));
    float dummy = 0.0f;
    wubumm_vk_buf_upload(ctx, bd, &dummy, sizeof(dummy));
    wubumm_vk_wait(ctx);

    if (wubumm_vk_tae_op(ctx, bo, ba, bd, 2, 0, C, H, W) != 0) {
        printf("  FAIL upsample2  dispatch error\n");
        return 1;
    }
    wubumm_vk_wait(ctx);
    wubumm_vk_buf_download(ctx, bo, got, sizeof(got));

    double worst = 0.0;
    for (size_t i = 0; i < sizeof(got) / sizeof(got[0]); i++) {
        double d = fabs((double)got[i] - (double)want[i]);
        if (d > worst) worst = d;
    }
    int ok = worst == 0.0;
    printf("  %s %-10s max|diff|=%.3e  (%dx%d -> %dx%d, exact integer indices expected)\n",
           ok ? "PASS" : "FAIL", "upsample2", worst, W, H, W * 2, H * 2);
    return ok ? 0 : 1;
}

static int case_unknown_mode(wubumm_vk_ctx_t *ctx) {
    enum { N = 256 };
    float a[N], got[N];
    for (int i = 0; i < N; i++) a[i] = frand();
    wubumm_vk_buf_t *ba = wubumm_vk_buf_create(ctx, sizeof(a), 0);
    wubumm_vk_buf_t *bb = wubumm_vk_buf_create(ctx, sizeof(a), 0);
    wubumm_vk_buf_t *bo = wubumm_vk_buf_create(ctx, sizeof(got), 0);
    wubumm_vk_buf_upload(ctx, ba, a, sizeof(a));
    wubumm_vk_buf_upload(ctx, bb, a, sizeof(a));
    wubumm_vk_wait(ctx);
    if (wubumm_vk_tae_op(ctx, bo, ba, bb, 99u, N, 0, 0, 0) != 0) {
        printf("  FAIL unknown    dispatch error\n");
        return 1;
    }
    wubumm_vk_wait(ctx);
    wubumm_vk_buf_download(ctx, bo, got, sizeof(got));
    int all_nan = 1;
    for (int i = 0; i < N; i++) if (!isnan(got[i])) { all_nan = 0; break; }
    printf("  %s %-10s %s\n", all_nan ? "PASS" : "FAIL", "unknown",
           all_nan ? "wrote NaN as designed" : "did NOT signal an unknown mode");
    return all_nan ? 0 : 1;
}

int main(void) {
    wubumm_vk_ctx_t *ctx = wubumm_vk2_create();
    if (!ctx) { printf("FAIL: no Vulkan context\n"); return 1; }
    printf("device: %s\n\n== tae_ops vs CPU formulas ==\n", wubumm_vk_device_name(ctx));

    int fails = 0;
    fails += case_elementwise(ctx, 0, "relu");
    fails += case_elementwise(ctx, 1, "clamp");
    fails += case_elementwise(ctx, 3, "add");
    fails += case_elementwise(ctx, 4, "add_relu");
    fails += case_upsample(ctx);
    fails += case_unknown_mode(ctx);

    wubumm_vk2_destroy(ctx);
    printf("\n%s (%d failure(s))\n", fails ? "RESULT: FAIL" : "RESULT: PASS", fails);
    return fails ? 1 : 0;
}
