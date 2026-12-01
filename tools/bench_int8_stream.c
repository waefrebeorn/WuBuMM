/*
 * tools/bench_int8_stream.c — measure the per-block weight-movement cost of the INT8/mmap path.
 *
 * WHY: the production loader (src/h3vk2_blockw.c) dequantises every block on the CPU and uploads
 * f16. Measured at ~535 ms/block, 50 blocks = 29.8 s, which is 96% of a two-step take's runtime
 * (PHASE weights 29.8 s vs PHASE blocks 1.2 s). h3vk2_i8.c was supposed to offer the alternative --
 * mmap'd per-layer INT8 plus per-row scales, uploaded once per block -- but its block loop contains
 * a single Q GEMM and the comment "(K, V, Out, FFN similar)". Its 4 s runtime therefore measured
 * one-seventh of the upload work and no compute, and cannot be compared to the 29.8 s baseline.
 *
 * This benchmark does the comparison that matters: for all 50 blocks, mmap all seven weight files
 * and upload every one of them (packed INT8 bytes + float scales). No GEMM, no attention, no MLP --
 * so the elapsed time is purely weight movement, which is exactly what the baseline number measures.
 *
 * Build: gcc -std=gnu11 -O2 -I src tools/bench_int8_stream.c src/wubumm_vk2.c -o build/bench_int8_stream.exe -lvulkan-1
 * Run:   bench_int8_stream <weights_dir> [layers]
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <Windows.h>
#include <time.h>
#include "wubumm_vk2.h"

#define H        5376
#define IH       7168
#define FD       14336
#define LAYERS   50
#define RES_MAX  32

typedef struct { HANDLE hFile, hMap; void *data; } MmapFile;

static int mmap_open(MmapFile *mf, const char *path)
{
    mf->hFile = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING,
                            FILE_ATTRIBUTE_NORMAL, NULL);
    if (mf->hFile == INVALID_HANDLE_VALUE) { fprintf(stderr, "MISSING %s\n", path); return -1; }
    mf->hMap = CreateFileMapping(mf->hFile, NULL, PAGE_READONLY, 0, 0, NULL);
    if (!mf->hMap) { fprintf(stderr, "MAP FAIL %s\n", path); return -1; }
    mf->data = MapViewOfFile(mf->hMap, FILE_MAP_READ, 0, 0, 0);
    if (!mf->data) { fprintf(stderr, "VIEW FAIL %s\n", path); return -1; }
    return 0;
}

static void mmap_close(MmapFile *mf)
{
    if (mf->data) UnmapViewOfFile(mf->data);
    if (mf->hMap) CloseHandle(mf->hMap);
    if (mf->hFile && mf->hFile != INVALID_HANDLE_VALUE) CloseHandle(mf->hFile);
}

static double now_s(void)
{
    LARGE_INTEGER f, c; QueryPerformanceFrequency(&f); QueryPerformanceCounter(&c);
    return (double)c.QuadPart / (double)f.QuadPart;
}

/* Pack four int8 into one uint32, matching the shader's expected layout. */
static void pack_i8_to_u32(const int8_t *src, uint32_t *dst, size_t n)
{
    size_t words = n / 4;
    for (size_t i = 0; i < words; i++) {
        dst[i] = (uint32_t)(uint8_t)src[i*4]        | ((uint32_t)(uint8_t)src[i*4+1] << 8) |
                 ((uint32_t)(uint8_t)src[i*4+2] << 16) | ((uint32_t)(uint8_t)src[i*4+3] << 24);
    }
}

typedef struct { const char *label; size_t elems; size_t rows; } Part;

int main(int argc, char **argv)
{
    const char *dir = argc > 1 ? argv[1] : "C:/AI_NVMe/stream/h3_q8_weights";
    int layers = argc > 2 ? atoi(argv[2]) : LAYERS;
    /* residency: blocks kept in VRAM and uploaded ONCE, reused every step. Residency only pays
     * across steps, so the step count is a first-class argument. */
    int steps    = argc > 3 ? atoi(argv[3]) : 1;
    int resident = argc > 4 ? atoi(argv[4]) : 0;
    if (resident > layers) resident = layers;
    if (resident > RES_MAX) resident = RES_MAX;
    if (steps < 1) steps = 1;
    fprintf(stderr, "layers=%d steps=%d resident=%d\n", layers, steps, resident);

    /* Seven weight groups per block, with their element counts. */
    Part parts[7] = {
        {"q",   (size_t)IH * H,  (size_t)IH},
        {"k",   (size_t)IH * H,  (size_t)IH},
        {"v",   (size_t)IH * H,  (size_t)IH},
        {"out", (size_t)H * IH,  (size_t)H},
        {"ffg", (size_t)FD * H,  (size_t)FD},
        {"ff1", (size_t)FD * H,  (size_t)FD},
        {"ff2", (size_t)H * FD,  (size_t)H},
    };

    wubumm_vk_ctx_t *vk = wubumm_vk2_create();
    if (!vk) { fprintf(stderr, "VK init failed\n"); return 1; }
    fprintf(stderr, "Device: %s\n", wubumm_vk_device_name(vk));

    size_t max_packed = 0, max_elems = 0;
    for (int i = 0; i < 7; i++) {
        if (parts[i].elems > max_elems) max_elems = parts[i].elems;
        if ((parts[i].elems + 3) / 4 > max_packed) max_packed = (parts[i].elems + 3) / 4;
    }

    uint32_t *packed_buf = (uint32_t *)malloc(max_packed * sizeof(uint32_t));
    float    *scale_buf  = (float *)malloc(max_elems * sizeof(float));
    if (!packed_buf || !scale_buf) { fprintf(stderr, "OOM\n"); return 1; }

    wubumm_vk_buf_t *gpu_packed = wubumm_vk_buf_create(vk, max_packed * sizeof(uint32_t), 0);
    wubumm_vk_buf_t *gpu_scale  = wubumm_vk_buf_create(vk, max_elems * sizeof(float), 0);

    /* Mmap everything first: this is the "no copy, no staging" part we want to isolate. */
    static MmapFile mf[LAYERS][7];
    char path[1024];
    double t_map0 = now_s();
    for (int bl = 0; bl < layers; bl++) {
        for (int p = 0; p < 7; p++) {
            snprintf(path, sizeof path, "%s/block_%d_%s.i8", dir, bl, parts[p].label);
            if (mmap_open(&mf[bl][p], path) != 0) return 1;
        }
    }
    double t_map = now_s() - t_map0;

    /* Load the scale vectors once (small: kept in RAM, as the real path does). */
    static float *scales[LAYERS][7];
    double t_sc0 = now_s();
    for (int bl = 0; bl < layers; bl++) {
        for (int p = 0; p < 7; p++) {
            scales[bl][p] = (float *)malloc(parts[p].rows * sizeof(float));
            snprintf(path, sizeof path, "%s/block_%d_%s.scale", dir, bl, parts[p].label);
            FILE *f = fopen(path, "rb");
            if (!f) { fprintf(stderr, "MISSING %s\n", path); return 1; }
            if (fread(scales[bl][p], sizeof(float), parts[p].rows, f) != parts[p].rows) {
                fprintf(stderr, "SHORT SCALE %s\n", path); return 1;
            }
            fclose(f);
        }
    }
    double t_sc = now_s() - t_sc0;

    /* --- RESIDENT SET: allocated once, uploaded once, reused for every step --- */
    static wubumm_vk_buf_t *res_i8[RES_MAX][7];
    static wubumm_vk_buf_t *res_sc[RES_MAX][7];
    size_t res_bytes = 0;
    double t_init = 0;
    if (resident > 0) {
        double t0 = now_s();
        for (int bl = 0; bl < resident; bl++)
            for (int p = 0; p < 7; p++) {
                size_t pk = ((parts[p].elems + 3) / 4) * sizeof(uint32_t);
                res_i8[bl][p] = wubumm_vk_buf_create(vk, pk, 0);
                res_sc[bl][p] = wubumm_vk_buf_create(vk, parts[p].rows * sizeof(float), 0);
                pack_i8_to_u32((const int8_t *)mf[bl][p].data, packed_buf, parts[p].elems);
                wubumm_vk_buf_upload(vk, res_i8[bl][p], packed_buf, pk);
                wubumm_vk_buf_upload(vk, res_sc[bl][p], scales[bl][p], parts[p].rows * sizeof(float));
                res_bytes += parts[p].elems + parts[p].rows * sizeof(float);
            }
        t_init = now_s() - t0;
    }

    /* --- STREAMED SET: everything above the resident window, re-uploaded each step --- */
    double *step_t = (double *)calloc((size_t)steps, sizeof(double));
    for (int s = 0; s < steps; s++) {
        double t0 = now_s();
        for (int bl = resident; bl < layers; bl++)
            for (int p = 0; p < 7; p++) {
                pack_i8_to_u32((const int8_t *)mf[bl][p].data, packed_buf, parts[p].elems);
                wubumm_vk_buf_upload(vk, gpu_packed, packed_buf, ((parts[p].elems + 3) / 4) * sizeof(uint32_t));
                wubumm_vk_buf_upload(vk, gpu_scale, scales[bl][p], parts[p].rows * sizeof(float));
            }
        step_t[s] = now_s() - t0;
        fprintf(stderr, " step %d/%d: %6.2f s\n", s + 1, steps, step_t[s]);
    }

    double per_block = 0;
    for (int i = 0; i < 7; i++) per_block += (double)parts[i].elems / (1024.0 * 1024.0);
    double stream_total = 0;
    for (int s = 0; s < steps; s++) stream_total += step_t[s];
    double total = t_init + stream_total;

    /* Baseline: the f16 CPU-dequant path at 535 ms/block pays for all `layers` every step. */
    double baseline = 0.535 * layers * steps;

    fprintf(stderr, "\n=== INT8 residency benchmark\n");
    fprintf(stderr, "  blocks=%d steps=%d resident=%d (%.2f GB VRAM)\n",
            layers, steps, resident, (double)res_bytes / (1024.0 * 1024.0 * 1024.0));
    fprintf(stderr, "  mmap all files        : %7.2f s\n", t_map);
    fprintf(stderr, "  scales -> RAM         : %7.2f s\n", t_sc);
    fprintf(stderr, "  resident load (once)  : %7.2f s\n", t_init);
    if (steps > 0 && layers > resident)
        fprintf(stderr, "  streamed per step     : %7.2f s  (%.1f ms/block)\n",
                stream_total / steps, stream_total * 1000.0 / steps / (layers - resident));
    fprintf(stderr, "  ------------------------------------------------\n");
    fprintf(stderr, "  TOTAL (init + %d steps): %7.2f s\n", steps, total);
    fprintf(stderr, "  BASELINE 535ms x%d x%d: %7.2f s\n", layers, steps, baseline);
    fprintf(stderr, "  verdict               : %.2fx %s\n",
            baseline / total, baseline > total ? "FASTER" : "SLOWER");

    for (int bl = 0; bl < layers; bl++)
        for (int p = 0; p < 7; p++) { mmap_close(&mf[bl][p]); free(scales[bl][p]); }
    free(packed_buf); free(scale_buf); free(step_t);
    return 0;
}
