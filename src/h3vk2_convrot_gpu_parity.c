/* h3vk2_convrot_gpu_parity.c — gate the GPU INT8 dequant kernel against the CPU on real weights.
 *
 * usage: h3vk2_convrot_gpu_parity <i8.bin> <scale.f32> <rows> <k>
 *
 * The vector files are raw: i8.bin is rows*k signed bytes taken straight out of an H3 checkpoint
 * tensor, scale.f32 is `rows` fp32 per-row scales. The expected result is computed HERE, on the CPU,
 * with the engine's own formulas — not imported from the producer — so a failure means the kernel
 * disagrees with the path the engine uses on the host.
 *
 * Three comparisons:
 *   1. rot=0 must equal q*scale exactly (int8 -> float, no rotation).
 *   2. rot=1 must equal wubumm_convrot_rotate_rows(q*scale) (the ConvRot inverse).
 *   3. the two GPU outputs must differ (a rotation that does nothing is a broken push constant, and
 *      would otherwise pass gate 1 and be "verified").
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "wubumm_convrot.h"
#include "wubumm_vk2.h"

static float *read_file(const char *path, size_t bytes) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "missing %s\n", path); return NULL; }
    void *b = malloc(bytes ? bytes : 1);
    if (!b || fread(b, 1, bytes, f) != bytes) {
        fprintf(stderr, "short read %s\n", path);
        free(b); fclose(f); return NULL;
    }
    fclose(f);
    return (float *)b;
}

int main(int argc, char **argv) {
    if (argc != 5) {
        fprintf(stderr, "usage: %s <i8.bin> <scale.f32> <rows> <k>\n", argv[0]);
        return 2;
    }
    const int rows = atoi(argv[3]);
    const int k = atoi(argv[4]);
    if (rows <= 0 || k <= 0 || (k % 256) != 0) {
        fprintf(stderr, "bad geometry rows=%d k=%d (k must be a multiple of 256)\n", rows, k);
        return 2;
    }
    int8_t *q = (int8_t *)read_file(argv[1], (size_t)rows * k);
    float *scale = read_file(argv[2], (size_t)rows * sizeof(float));
    if (!q || !scale) return 2;

    const size_t n = (size_t)rows * k;
    float *cpu0 = malloc(n * sizeof(float));
    float *gpu0 = malloc(n * sizeof(float));
    float *gpu1 = malloc(n * sizeof(float));
    if (!cpu0 || !gpu0 || !gpu1) return 2;
    for (int r = 0; r < rows; r++)
        for (int c = 0; c < k; c++) cpu0[(size_t)r * k + c] = (float)q[(size_t)r * k + c] * scale[r];

    wubumm_vk_ctx_t *ctx = wubumm_vk2_create();
    if (!ctx) { fprintf(stderr, "vk create failed\n"); return 2; }
    wubumm_vk_buf_t *bi8 = wubumm_vk_buf_create(ctx, n, 0);
    wubumm_vk_buf_t *bsc = wubumm_vk_buf_create(ctx, (size_t)rows * sizeof(float), 0);
    wubumm_vk_buf_t *bout = wubumm_vk_buf_create(ctx, n * sizeof(float), 0);
    if (!bi8 || !bsc || !bout) { fprintf(stderr, "buffer create failed\n"); return 2; }
    wubumm_vk_buf_upload(ctx, bi8, q, n);
    wubumm_vk_buf_upload(ctx, bsc, scale, (size_t)rows * sizeof(float));

    int rc0 = wubumm_vk_convrot_i8_f32(ctx, bi8, bsc, bout, 0, 0, (uint32_t)k,
                                      (uint32_t)rows, (uint32_t)k, 0, 0);
    wubumm_vk_buf_download(ctx, bout, gpu0, n * sizeof(float));
    int rc1 = wubumm_vk_convrot_i8_f32(ctx, bi8, bsc, bout, 0, 0, (uint32_t)k,
                                      (uint32_t)rows, (uint32_t)k, 0, 1);
    wubumm_vk_buf_download(ctx, bout, gpu1, n * sizeof(float));
    printf("dispatch rc: rot0=%d rot1=%d\n", rc0, rc1);

    /* CPU oracle for rot=1: the helper the engine already trusts. */
    float *cpu1 = malloc(n * sizeof(float));
    memcpy(cpu1, cpu0, n * sizeof(float));
    wubumm_convrot_rotate_rows(cpu1, rows, k);

    const float *pairs[2][2] = {{gpu0, cpu0}, {gpu1, cpu1}};
    const char *names[2] = {"rot=0 vs q*scale", "rot=1 vs CPU ConvRot"};
    int fails = 0;
    for (int t = 0; t < 2; t++) {
        double dot = 0, ng = 0, nr = 0, maxabs = 0, se = 0;
        for (size_t i = 0; i < n; i++) {
            const double g = pairs[t][0][i], r = pairs[t][1][i];
            dot += g * r; ng += g * g; nr += r * r;
            const double d = fabs(g - r);
            if (d > maxabs) maxabs = d;
            se += d * d;
        }
        const double cos = (ng > 0 && nr > 0) ? dot / (sqrt(ng) * sqrt(nr)) : 0.0;
        const double rel = sqrt(se) / (sqrt(nr) + 1e-30);
        const int ok = (cos >= 0.9999995) && (rel <= 1e-6);
        if (!ok) fails++;
        printf("%-22s cos %.9f  relL2 %.3e  maxabs %.3e  -> %s\n", names[t], cos, rel, maxabs, ok ? "PASS" : "FAIL");
    }
    /* A rotation that changes nothing means the push constant never arrived. */
    double diff = 0, base = 0;
    for (size_t i = 0; i < n; i++) { diff += fabs(gpu1[i] - gpu0[i]); base += fabs(gpu0[i]); }
    const int rot_moved = (diff / (base + 1e-30)) > 1e-3;
    printf("rotation changed the output: %.3f%% of |w|  -> %s\n", 100.0 * diff / (base + 1e-30),
           rot_moved ? "YES" : "NO (push constant lost)");
    if (!rot_moved) fails++;

    /* ---- f16 destination: convrot_i8_f16, rot=0 ----------------------------------------
     * This path was unusable and nothing had ever exercised it: the store had no row term, so only
     * the first 256 elements of each row were written and every other row read back as whatever
     * was in the buffer. So the check is not just "does it match q*scale" - it also asserts that
     * every row was written at all, which is what a missing row stride silently breaks. */
    {
        uint16_t *h16 = malloc(n * sizeof(uint16_t));
        float *g16 = malloc(n * sizeof(float));
        wubumm_vk_buf_t *bo16 = wubumm_vk_buf_create(ctx, n * sizeof(uint16_t), 0);
        if (!h16 || !g16 || !bo16) { fprintf(stderr, "f16 buffer create failed\n"); return 2; }
        /* scale_row_offset=0, rot=0: this harness dequantises the whole matrix with no rotation, which
         * is the plain case. The wrapper now takes both (it used to hardcode them), so the f16 path can
         * finally be exercised on row-sliced and rotated tensors too - but the parity claim here is the
         * plain one. */
        int rc16 = wubumm_vk_convrot_i8_f16(ctx, bi8, bsc, bo16, 0, 0, (uint32_t)k,
                                           (uint32_t)rows, (uint32_t)k, 0u, 0u);
        wubumm_vk_buf_download(ctx, bo16, h16, n * sizeof(uint16_t));
        for (size_t i = 0; i < n; i++) {
            const uint32_t h = h16[i];
            const uint32_t s = (h >> 15) & 1u, e = (h >> 10) & 0x1Fu, m = h & 0x3FFu;
            float v;
            if (e == 0) v = ldexpf((float)m, -24);
            else if (e == 31) v = m ? NAN : INFINITY;
            else v = ldexpf((float)(m | 0x400u), (int)e - 25);
            g16[i] = s ? -v : v;
        }
        double dot = 0, ng = 0, nr = 0, maxabs = 0;
        long written = 0;
        for (size_t i = 0; i < n; i++) {
            const double g = g16[i], r = cpu0[i];
            dot += g * r; ng += g * g; nr += r * r;
            const double d = fabs(g - r);
            if (d > maxabs) maxabs = d;
            if (g != 0.0 || r == 0.0) written++;
        }
        const double cos = (ng > 0 && nr > 0) ? dot / (sqrt(ng) * sqrt(nr)) : 0.0;
        /* f16 has ~3 decimal digits: 1e-3 relative on a max element is the storage floor, not a bug. */
        const int ok16 = (rc16 == 0) && (cos >= 0.99999) && (maxabs <= 2e-3) && (written == (long)n);
        if (!ok16) fails++;
        printf("%-22s cos %.7f  maxabs %.3e  written %ld/%ld  -> %s\n",
               "f16 rot=0 vs q*scale", cos, maxabs, written, (long)n, ok16 ? "PASS" : "FAIL");
    }

    printf("CONVROT-GPU PARITY: %s\n", fails ? "FAIL" : "ALL PASS");
    return fails ? 1 : 0;
}
