/* attn_replay.c — run the Vulkan attention kernel on REAL engine tensors and compare to a reference.
 *
 * The bench proves the kernel against synthetic data. This proves it against the tensors the engine
 * actually feeds it, which is a different question: the engine's Q/K live in exported CUDA-interop
 * buffers with their own stride, and a kernel can be correct on synthetic data and wrong on the real
 * thing if the binding or stride is off. isolate-then-compare: same inputs, three implementations.
 *
 *   cl /nologo /O2 /std:c11 /W0 /FImath.h /Fe:build/attn_replay.exe tools/attn_replay.c src/wubumm_vk2.c \
 *      /I src /I src/vulkan /I include /link vulkan-1.lib
 *
 *   attn_replay.exe <q.bin> <k.bin> <v.bin> <ref_O.bin> <T> <H> [shader] [BR] [rows]
 *
 * q/k/v/ref are raw f32, row-major [T][H*D]. Prints per-row cosine for the first `rows` rows against
 * both the reference file and a naive f32 CPU attention over the same data.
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

static float *load_f32(const char *p, size_t n, const char *what)
{
    FILE *f = fopen(p, "rb");
    if (!f) { fprintf(stderr, "cannot open %s (%s)\n", p, what); return NULL; }
    float *b = (float *)malloc(n * sizeof(float));
    size_t got = fread(b, sizeof(float), n, f);
    fclose(f);
    if (got != n) {
        fprintf(stderr, "%s: read %zu of %zu floats\n", what, got, n);
        free(b);
        return NULL;
    }
    return b;
}

static double norm_row(const float *a, int D)
{
    double aa = 0;
    for (int d = 0; d < D; ++d) aa += (double)a[d] * a[d];
    return sqrt(aa);
}

static double cos_row(const float *a, const float *b, int D)
{
    double dot = 0, aa = 0, bb = 0;
    for (int d = 0; d < D; ++d) { dot += (double)a[d] * b[d]; aa += (double)a[d] * a[d]; bb += (double)b[d] * b[d]; }
    if (aa <= 0 || bb <= 0) return (aa == bb) ? 1.0 : 0.0;
    return dot / (sqrt(aa) * sqrt(bb));
}

/* One row of full attention in f32, straight from the definition. */
static void cpu_row(const float *q, const float *k, const float *v, float *out,
                    int T, int H, int D, float scale, int h, int t)
{
    const float *qp = q + ((size_t)t * H + h) * D;
    float *s = (float *)malloc(sizeof(float) * (size_t)T);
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
    for (int d = 0; d < D; ++d) out[d] = 0.0f;
    for (int j = 0; j < T; ++j) {
        const float *vp = v + ((size_t)j * H + h) * D;
        float w = (float)(s[j] / sum);
        for (int d = 0; d < D; ++d) out[d] += w * vp[d];
    }
    free(s);
}

/* Packed-f16 K/V input path. The f16 and f32 kernels stage K/V identically (float16_t shared
 * tiles); only the width on the wire differs. Packing here with the same ties-to-even conversion
 * the hardware uses is what makes the two paths comparable: any parity gap is then a kernel bug,
 * not a rounding difference in the harness. */
#include <immintrin.h>
static void pack_half2(const float *src, size_t n, uint32_t *dst) {
    size_t i = 0;
    for (; i + 3 < n; i += 4) {                    /* F16C: 4 floats -> 4 halves, ties-to-even */
        __m128i h = _mm_cvtps_ph(_mm_loadu_ps(src + i), _MM_FROUND_TO_NEAREST_INT);
        _mm_storel_epi64((__m128i *)(dst + (i >> 1)), h);
    }
    for (; i + 1 < n; i += 2) {                    /* scalar tail, same rounding */
        __m128i h = _mm_cvtps_ph(_mm_setr_ps(src[i], src[i + 1], 0.f, 0.f), _MM_FROUND_TO_NEAREST_INT);
        dst[i >> 1] = (uint32_t)_mm_cvtsi128_si32(h);
    }
}

int main(int argc, char **argv)
{
    if (argc < 7) {
        fprintf(stderr, "usage: %s <q.bin> <k.bin> <v.bin> <ref_O.bin> <T> <H> [shader] [BR] [rows]\n", argv[0]);
        return 2;
    }
    const char *qp_ = argv[1], *kp_ = argv[2], *vp_ = argv[3], *rp_ = argv[4];
    int T = atoi(argv[5]), H = atoi(argv[6]);
    const char *shname = (argc > 7) ? argv[7] : "flash_attn_cm2_shader";
    int BR = (argc > 8) ? atoi(argv[8]) : 32;
    int rows = (argc > 9) ? atoi(argv[9]) : 8;
    const int D = 128, IH = H * D;
    size_t n = (size_t)T * IH;

    float *q = load_f32(qp_, n, "q");
    float *k = load_f32(kp_, n, "k");
    float *v = load_f32(vp_, n, "v");
    float *ref = load_f32(rp_, n, "ref_O");
    if (!q || !k || !v || !ref) return 1;

    /* The data itself: a post-qknorm+rope head should have RMS ~1 across its 128 dims. */
    double rms = 0;
    for (int d = 0; d < D; ++d) rms += (double)q[d] * q[d];
    rms = sqrt(rms / D);
    int nonfinite = 0;
    for (size_t i = 0; i < n; ++i) if (!(q[i] == q[i]) || fabsf(q[i]) > 1e30f) { ++nonfinite; if (nonfinite > 8) break; }
    printf("input: T=%d H=%d  q row0 head0 rms=%.6f  non-finite(sample)=%d  q[0..3]=%.5f %.5f %.5f %.5f\n",
           T, H, rms, nonfinite, q[0], q[1], q[2], q[3]);

    float *o = (float *)calloc(n, sizeof(float));
    wubumm_vk_ctx_t *vk = wubumm_vk2_create();
    if (!vk) { fprintf(stderr, "vk ctx failed\n"); return 1; }
    const int id = wubumm_vk_shader_id(vk, shname);
    if (id < 0) { fprintf(stderr, "shader '%s' not registered\n", shname); return 1; }
    /* The kernel stores whole BR-row tiles, so a T that is not a multiple of BR writes past a
     * T-row buffer -- observed as VK_ERROR_DEVICE_LOST at grid 375x56 with T=11984/BR=32. The engine
     * pads to pad_rows (12032) and never hits it; a replay harness must pad the same way or it tests
     * the allocator instead of the kernel. */
    const size_t nbuf = (size_t)(((T + BR - 1) / BR) * BR) * IH;
    /* Packed-f16 K/V: the kernel stages float16_t tiles either way, so this changes the bytes on the
     * wire and nothing else. Selected by the cm2h shader name, or by a literal 'pack' as arg 10. */
    const int kvhalf = (strstr(shname, "cm2h") != NULL) || (argc > 10 && strcmp(argv[10], "pack") == 0);
    const size_t kv_bytes = kvhalf ? nbuf * 2 : nbuf * 4;
    wubumm_vk_buf_t *bq = wubumm_vk_buf_create(vk, nbuf * 4, 0), *bk = wubumm_vk_buf_create(vk, kv_bytes, 0);
    wubumm_vk_buf_t *bv = wubumm_vk_buf_create(vk, kv_bytes, 0), *bo = wubumm_vk_buf_create(vk, nbuf * 4, 0);
    if (!bq || !bk || !bv || !bo) { fprintf(stderr, "buffer alloc failed (nbuf=%zu rows, kvhalf=%d)\n", nbuf / IH, kvhalf); return 1; }
    wubumm_vk_buf_upload(vk, bq, q, n * 4);
    if (kvhalf) {
        const size_t npair = nbuf / 2;
        uint32_t *pk = (uint32_t *)calloc(npair, 4), *pv = (uint32_t *)calloc(npair, 4);
        if (!pk || !pv) { fprintf(stderr, "pack alloc failed\n"); return 1; }
        pack_half2(k, n, pk);
        pack_half2(v, n, pv);
        wubumm_vk_buf_upload(vk, bk, pk, npair * 4);
        wubumm_vk_buf_upload(vk, bv, pv, npair * 4);
        free(pk); free(pv);
        printf("kv input: packed f16 pairs  %zu elems -> %zu B/tensor on the wire (f32 would be %zu B)\n",
               nbuf, npair * 4, nbuf * 4);
    } else {
        wubumm_vk_buf_upload(vk, bk, k, n * 4);
        wubumm_vk_buf_upload(vk, bv, v, n * 4);
    }
    wubumm_vk_buf_upload(vk, bo, o, n * 4);

    uint32_t p[4];
    float scale = 1.0f / sqrtf((float)D);
    p[0] = (uint32_t)T; p[1] = (uint32_t)IH;
    memcpy(&p[2], &scale, 4); p[3] = 0;
    wubumm_vk_buf_t *b[4] = { bq, bk, bv, bo };
    int grid_x = (T + BR - 1) / BR;
    double t0 = now_s();
    int rc = wubumm_vk_dispatch(vk, id, b, 4, p, 4, (uint32_t)grid_x, (uint32_t)H, 1);
    double ms = (now_s() - t0) * 1000.0;
    if (rc) { fprintf(stderr, "dispatch rc=%d (BR=%d grid=%dx%d)\n", rc, BR, grid_x, H); return 1; }
    wubumm_vk_buf_download(vk, bo, o, n * 4);
    printf("kernel: %s id=%d BR=%d grid=%dx%d  %.2f ms\n", shname, id, BR, grid_x, H, ms);

    float *cr = (float *)malloc(sizeof(float) * (size_t)D);
    int shown = 0;
    for (int t = 0; t < rows && t < T; ++t) {
        for (int h = 0; h < H && shown < rows; ++h, ++shown) {
            cpu_row(q, k, v, cr, T, H, D, scale, h, t);
            const float *g = o + ((size_t)t * H + h) * D;
            const float *r = ref + ((size_t)t * H + h) * D;
            printf("  t=%4d h=%2d  gpu_vs_ref=%.6f  gpu_vs_cpu=%.6f  cpu_vs_ref=%.6f  |gpu|=%.4f |cpu|=%.4f |ref|=%.4f\n",
                   t, h, cos_row(g, r, D), cos_row(g, cr, D), cos_row(cr, r, D),
                   norm_row(g, D), norm_row(cr, D), norm_row(r, D));
        }
    }
    return 0;
}
