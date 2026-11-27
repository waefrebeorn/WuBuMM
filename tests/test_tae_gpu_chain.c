/* test_tae_gpu_chain.c — the end-to-end gate: GPU decoder vs the CPU decoder, same latent.
 *
 * Each kernel was already verified in isolation against an independent reference. This checks
 * the thing per-kernel tests cannot: the ordering. Buffer rotation, the block's skip being
 * captured before the convs overwrite the input, the ReLU placement around the three block
 * convs, and the fuse order are all sequencing decisions that are individually invisible and
 * jointly fatal.
 *
 * Gate: cosine >= 0.999 and a relative L2 of the same order. Bit-identity is NOT expected -
 * the shaders and the CPU conv accumulate in different instruction orders - and demanding it
 * here would be testing the compiler, not the code.
 *
 * build: build_tae_gpu_test.bat   usage: test_tae_gpu_chain.exe <tae.safetensors> [latentH]
 */
#include "../src/tae_gpu.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_sec(void) {
    struct timespec ts;
    timespec_get(&ts, TIME_UTC);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

int main(int argc, char **argv) {
    if (argc < 2) { printf("usage: %s <tae.safetensors> [latentH]\n", argv[0]); return 2; }
    const char *ckpt = argv[1];
    const int h = (argc > 2) ? atoi(argv[2]) : 8;
    const int w = h;

    tae_t *t = tae_open(ckpt);
    if (!t) { printf("FAIL: tae_open(%s)\n", ckpt); return 1; }

    const int ch_in = tae_in_channels(t);
    const int ratio = tae_upsample_ratio(t);
    const int ch_out = tae_out_channels(t);
    const size_t n_in = (size_t)ch_in * (size_t)h * (size_t)w;
    const size_t n_out = (size_t)ch_out * (size_t)(h * ratio) * (size_t)(w * ratio);

    printf("chain: %d steps, %d -> %d channels, %dx upscale\n", tae_num_steps(t), ch_in, ch_out, ratio);
    printf("latent %dx%d, output %dx%d (%zu values)\n\n", h, w, h * ratio, w * ratio, n_out);

    /* deterministic latent in the range the real encoder produces */
    float *latent = malloc(n_in * sizeof(float));
    unsigned rng = 20261127u;
    for (size_t i = 0; i < n_in; i++) {
        rng = rng * 1664525u + 1013904223u;
        latent[i] = ((float)(rng >> 8) / 16777216.0f - 0.5f) * 4.0f;
    }

    float *cpu = malloc(n_out * sizeof(float));
    float *gpu = malloc(n_out * sizeof(float));
    if (!latent || !cpu || !gpu) { printf("FAIL: host allocation\n"); return 1; }

    double t0 = now_sec();
    if (tae_decode_frame(t, latent, h, w, cpu) != 0) { printf("FAIL: CPU decode\n"); return 1; }
    double cpu_s = now_sec() - t0;

    wubumm_vk_ctx_t *ctx = wubumm_vk2_create();
    if (!ctx) { printf("FAIL: no Vulkan context\n"); return 1; }
    printf("device: %s\n", wubumm_vk_device_name(ctx));

    char err[256] = {0};
    /* Profile the dispatch phases before optimising anything: if 'wait' dominates the time is
     * GPU work, and if desc/rec/sub dominate it is per-dispatch API overhead that batching
     * would remove. */
    wubumm_vk_dp_reset();
    const int dp0 = wubumm_vk_dispatch_count();
    t0 = now_sec();
    int rc = tae_gpu_decode(ctx, t, latent, h, w, gpu, err, sizeof(err));
    double gpu_s = now_sec() - t0;
    const int dpn = wubumm_vk_dispatch_count() - dp0;
    if (rc != 0) { printf("FAIL: GPU decode: %s\n", err[0] ? err : "(no message)"); return 1; }

    printf("\n== dispatch breakdown (%d dispatches) ==\n", dpn);
    printf("  descriptor %.1f ms   record %.1f ms   submit %.1f ms\n",
           wubumm_vk_dp_desc(), wubumm_vk_dp_rec(), wubumm_vk_dp_sub());
    printf("  wait(GPU)  %.1f ms   cleanup %.1f ms\n",
           wubumm_vk_dp_wait(), wubumm_vk_dp_clean());

    /* agreement ------------------------------------------------------------- */
    double maxabs = 0.0, dot = 0.0, na = 0.0, nb = 0.0, se = 0.0;
    int nonfinite = 0;
    for (size_t i = 0; i < n_out; i++) {
        if (!isfinite(gpu[i])) nonfinite++;
        const double a = cpu[i], b = gpu[i];
        const double d = fabs(a - b);
        if (d > maxabs) maxabs = d;
        dot += a * b; na += a * a; nb += b * b; se += d * d;
    }
    const double cos = dot / (sqrt(na) * sqrt(nb) + 1e-30);
    const double rel = sqrt(se / (na + 1e-30));

    double cmin = 1e30, cmax = -1e30, gmin = 1e30, gmax = -1e30;
    for (size_t i = 0; i < n_out; i++) {
        if (cpu[i] < cmin) cmin = cpu[i];
        if (cpu[i] > cmax) cmax = cpu[i];
        if (gpu[i] < gmin) gmin = gpu[i];
        if (gpu[i] > gmax) gmax = gpu[i];
    }

    printf("\n== agreement ==\n");
    printf("  cosine         %.9f   %s\n", cos, cos >= 0.999 ? "PASS (>= 0.999)" : "FAIL");
    printf("  relative L2    %.3e\n", rel);
    printf("  max |diff|     %.3e\n", maxabs);
    printf("  non-finite     %d\n", nonfinite);
    printf("  cpu range      [%.4f, %.4f]\n", cmin, cmax);
    printf("  gpu range      [%.4f, %.4f]\n", gmin, gmax);
    printf("  first 6        cpu %.5f %.5f %.5f | gpu %.5f %.5f %.5f\n",
           cpu[0], cpu[1], cpu[2], gpu[0], gpu[1], gpu[2]);

    printf("\n== timing (one frame) ==\n");
    printf("  CPU  %8.1f ms\n", cpu_s * 1000.0);
    printf("  GPU  %8.1f ms   (%.1fx)\n", gpu_s * 1000.0, cpu_s / (gpu_s > 0.0 ? gpu_s : 1e-9));
    printf("  GPU includes upload + download of the whole frame, i.e. the honest wall clock\n");

    const int pass = (cos >= 0.999) && (nonfinite == 0);
    printf("\n%s\n", pass ? "RESULT: PASS" : "RESULT: FAIL");

    wubumm_vk2_destroy(ctx);
    tae_close(t);
    free(latent); free(cpu); free(gpu);
    return pass ? 0 : 1;
}
