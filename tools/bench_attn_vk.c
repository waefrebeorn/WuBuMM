/* bench_attn_vk.c — parity + timing for the Vulkan cooperative-matrix flash attention kernel.
 *
 * Parity is against a NAIVE f32 reference computed in this file, not against the CUDA kernel. The CUDA
 * kernel is what is being replaced; a comparison to it would answer "is it the same as the thing we are
 * removing", which is neither necessary nor the standard. The standard is the definition of attention.
 *
 *   cl /nologo /O2 /std:c11 /Fe:build/bench_attn_vk.exe tools/bench_attn_vk.c src/wubumm_vk2.c \
 *      /I src /I src/vulkan /I include /link vulkan-1.lib
 *
 *   ./build/bench_attn_vk.exe 128 2        # parity, small
 *   ./build/bench_attn_vk.exe 11984 56     # timing at the engine's real geometry (362 frames)
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#ifdef _MSC_VER
#include <windows.h>
#endif
#include "wubumm_vk2.h"

static double now_s(void)
{
#ifdef _MSC_VER
    static LARGE_INTEGER freq = { 0 };
    LARGE_INTEGER c;
    if (freq.QuadPart == 0) QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&c);
    return (double)c.QuadPart / (double)freq.QuadPart;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
#endif
}

static float frand(uint32_t *s)
{
    *s = (*s) * 1664525u + 1013904223u;
    return (float)((int)((*s >> 8) & 0xFFFFu) - 32768) / 16384.0f;
}

/* O[t][h][d] = softmax_j(scale * Q[t][h] . K[j][h]) V[j][h][d], full (non-causal) attention. */
static void ref_attn(const float *q, const float *k, const float *v, float *o,
                     int T, int H, int D, float scale)
{
    float *s = (float *)malloc(sizeof(float) * (size_t)T);
    for (int h = 0; h < H; ++h) {
        for (int t = 0; t < T; ++t) {
            const float *qp = q + ((size_t)t * H + h) * D;
            float mx = -1e30f;
            for (int j = 0; j < T; ++j) {
                const float *kp = k + ((size_t)j * H + h) * D;
                float acc = 0.0f;
                for (int d = 0; d < D; ++d) acc += qp[d] * kp[d];
                acc *= scale;
                s[j] = acc;
                if (acc > mx) mx = acc;
            }
            double sum = 0.0;
            for (int j = 0; j < T; ++j) { s[j] = expf(s[j] - mx); sum += s[j]; }
            float *op = o + ((size_t)t * H + h) * D;
            for (int d = 0; d < D; ++d) {
                double acc = 0.0;
                for (int j = 0; j < T; ++j) {
                    const float *vp = v + ((size_t)j * H + h) * D;
                    acc += (double)s[j] * (double)vp[d];
                }
                op[d] = (float)(acc / sum);
            }
        }
    }
    free(s);
}

int main(int argc, char **argv)
{
    const int D = 128;
    int T = (argc > 1) ? atoi(argv[1]) : 128;
    int H = (argc > 2) ? atoi(argv[2]) : 2;
    if (T <= 0 || H <= 0) { printf("usage: %s <tokens> <heads>\n", argv[0]); return 2; }

    /* ATTN_BR must equal the shader's BR: the kernel stores whole BR-row tiles into O, so the grid
     * AND the O allocation are both in units of ATTN_BR. A mismatch writes past the buffer and the
     * driver reports VK_ERROR_OUT_OF_DEVICE_MEMORY, which looks like a memory bug and is a grid bug. */
    /* BR and the shader name are arguments: cm1 is BR=64 (4 warps, 48 KB, 1 wg/SM), cm2 is BR=32
     * (2 warps, 21 KB, 2 wg/SM). A BR that disagrees with the shader stores past O and the driver
     * reports VK_ERROR_OUT_OF_DEVICE_MEMORY, which looks like a memory bug and is a grid bug. */
    const char *shname = (argc > 3) ? argv[3] : "flash_attn_cm1_shader";
    const int ATTN_BR = (argc > 4) ? atoi(argv[4]) : 64;
    const int Tp = ((T + ATTN_BR - 1) / ATTN_BR) * ATTN_BR;
    const size_t IH = (size_t)H * D;
    const size_t els = (size_t)T * IH, elsP = (size_t)Tp * IH;

    float *q = (float *)malloc(els * 4), *k = (float *)malloc(els * 4);
    float *v = (float *)malloc(els * 4), *o = (float *)malloc(elsP * 4);
    float *oref = (float *)malloc(els * 4);
    if (!q || !k || !v || !o || !oref) { printf("oom\n"); return 1; }

    uint32_t seed = 12345u;
    for (size_t i = 0; i < els; ++i) { q[i] = frand(&seed); k[i] = frand(&seed); v[i] = frand(&seed); }
    const float scale = 1.0f / sqrtf((float)D);

    wubumm_vk_ctx_t *vk = wubumm_vk2_create();
    if (!vk) { printf("no vulkan ctx\n"); return 1; }
    const int id = wubumm_vk_shader_id(vk, shname);
    if (id < 0) { printf("FAIL: %s not registered\n", shname); return 1; }
    /* Print the RESOLVED id and the grid it implies. An unresolved name previously left a stale id in
     * place and dispatched a DIFFERENT shader with this one's grid: the GPU crashed instead of the
     * lookup failing, and the failure looked like an out-of-memory bug. */
    printf("shader=%s id=%d BR=%d grid=%dx%dx1 Tp=%d\n", shname, id, ATTN_BR, Tp / ATTN_BR, H, Tp);

    wubumm_vk_buf_t *qb = wubumm_vk_buf_create(vk, els * 4, 0);
    wubumm_vk_buf_t *kb = wubumm_vk_buf_create(vk, els * 4, 0);
    wubumm_vk_buf_t *vb = wubumm_vk_buf_create(vk, els * 4, 0);
    wubumm_vk_buf_t *ob = wubumm_vk_buf_create(vk, elsP * 4, 0);   /* device-local: host-visible 343 MB thrashes over PCIe */
    if (!qb || !kb || !vb || !ob) { printf("FAIL: buffer alloc\n"); return 1; }
    wubumm_vk_buf_upload(vk, qb, q, els * 4);
    wubumm_vk_buf_upload(vk, kb, k, els * 4);
    wubumm_vk_buf_upload(vk, vb, v, els * 4);

    uint32_t p[4];
    p[0] = (uint32_t)T;
    p[1] = (uint32_t)IH;
    memcpy(&p[2], &scale, 4);
    p[3] = 0;                                  /* unused: head comes from the grid */
    wubumm_vk_buf_t *bufs[4] = { qb, kb, vb, ob };

    /* Does a host->device->host round trip through this buffer preserve data at all? */
    for (size_t i = 0; i < elsP; ++i) o[i] = 7.0f;
    wubumm_vk_buf_upload(vk, ob, o, elsP * 4);
    {   float *chk = (float *)malloc(elsP * 4);
        wubumm_vk_buf_download(vk, ob, chk, elsP * 4);
        printf("ROUNDTRIP: %s (chk[0]=%.1f)\n", (chk[0] == 7.0f) ? "OK" : "BROKEN", chk[0]);
        free(chk); }

    wubumm_vk_dispatch_count_reset();
    int rc = wubumm_vk_dispatch(vk, id, bufs, 4, p, 4, (uint32_t)(Tp / ATTN_BR), (uint32_t)H, 1);
    wubumm_vk_wait(vk);
    printf("dispatch rc=%d count=%d grid=%dx%dx1\n", rc, wubumm_vk_dispatch_count(), Tp / 32, H);
    if (rc != 0) { printf("FAIL: dispatch rc=%d (no timing)\n", rc); return 1; }
    wubumm_vk_buf_download(vk, ob, o, elsP * 4);

    /* ---- parity ---- */
    /* The naive reference is O(T^2*D*H) SCALAR work - 2 TFLOP at the engine's geometry, i.e. hours.
     * Parity is a small-T question; timing is the big-T question. Never compute a 2 TFLOP reference
     * to time a kernel: a 0% GPU utilisation with 2 GB allocated is what that mistake looks like. */
    const int check = (T <= 2048);
    int finite = 1;
    for (size_t i = 0; i < elsP; ++i) if (!isfinite(o[i])) { finite = 0; break; }
    if (!finite) { printf("PARITY FAIL: non-finite output\n"); return 1; }

    if (check) ref_attn(q, k, v, oref, T, H, D, scale);
    {
        int nz = 0; float mn = 1e30f, mx = -1e30f;
        for (size_t i = 0; i < els; ++i) {
            if (o[i] != 0.0f) ++nz;
            if (o[i] < mn) mn = o[i];
            if (o[i] > mx) mx = o[i];
        }
        printf("O: nonzero=%d/%zu min=%.4f max=%.4f  o[0..3]=[%.4f %.4f %.4f %.4f] ref[0..3]=[%.4f %.4f %.4f %.4f]\n",
               nz, els, mn, mx, o[0], o[1], o[2], o[3], oref[0], oref[1], oref[2], oref[3]);
    }
    double dot = 0, na = 0, nb = 0, maxabs = 0;
    for (size_t i = 0; check && i < els; ++i) {
        dot += (double)o[i] * (double)oref[i];
        na  += (double)o[i] * (double)o[i];
        nb  += (double)oref[i] * (double)oref[i];
        double d = fabs((double)o[i] - (double)oref[i]);
        if (d > maxabs) maxabs = d;
    }
    double cos = dot / (sqrt(na) * sqrt(nb) + 1e-30);
    if (check) {
        printf("PARITY T=%d H=%d: cos=%.9f maxabs=%.3e  %s\n", T, H, cos, maxabs,
               (cos >= 0.9999) ? "PASS" : "FAIL");
        /* Per-16-row cosine: a whole-tile error (one subgroup wrong) and a scattered error (a race)
         * look identical in the global number and completely different here. */
        for (int r0 = 0; r0 + 16 <= T && r0 < 64; r0 += 16) {
            double d2 = 0, a2 = 0, b2 = 0;
            for (int r = r0; r < r0 + 16; ++r)
                for (int c = 0; c < (int)IH; ++c) {
                    size_t i = (size_t)r * IH + c;
                    d2 += (double)o[i] * oref[i]; a2 += (double)o[i] * o[i]; b2 += (double)oref[i] * oref[i];
                }
            printf("   rows %2d-%2d cos=%.9f\n", r0, r0 + 15, d2 / (sqrt(a2) * sqrt(b2) + 1e-30));
        }
        /* Column-block occupancy: a missing accumulator tile shows up as 16 zero columns, which the
         * global cosine reports only as "wrong" and the row breakdown does not reveal at all. */
        for (int c0 = 0; c0 < (int)IH; c0 += 16) {
            int nz2 = 0;
            for (int r = 0; r < T && r < 64; ++r)
                for (int c = c0; c < c0 + 16; ++c)
                    if (o[(size_t)r * IH + c] != 0.0f) ++nz2;
            printf("   cols %3d-%3d nonzero=%d\n", c0, c0 + 15, nz2);
        }
    } else
        printf("PARITY skipped (T=%d > 2048): timing-only run, no reference computed\n", T);

    /* ---- timing ---- */
    const int iters = (T >= 4096) ? 3 : 20;
    wubumm_vk_wait(vk);
    double t0 = now_s();
    for (int i = 0; i < iters; ++i)
        wubumm_vk_dispatch(vk, id, bufs, 4, p, 4, (uint32_t)(Tp / ATTN_BR), (uint32_t)H, 1);
    wubumm_vk_wait(vk);
    double dt = (now_s() - t0) / iters;
    double flops = 4.0 * (double)T * (double)T * (double)D * (double)H;   /* QK + PV, 2 flops each */
    printf("TIMING T=%d H=%d: %.2f ms  %.2f TFLOP/s\n", T, H, dt * 1e3, flops / dt * 1e-12);

    wubumm_vk_buf_destroy(vk, qb);
    wubumm_vk_buf_destroy(vk, kb);
    wubumm_vk_buf_destroy(vk, vb);
    wubumm_vk_buf_destroy(vk, ob);
    wubumm_vk2_destroy(vk);
    free(q); free(k); free(v); free(o); free(oref);
    return 0;
}
