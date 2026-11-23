/* A/B: sequential SSD->pinned RAM->VRAM vs tandem-streamed upload.
 * Measures streaming throughput on the real base DiT file, not a full
 * 21.6GB in-VRAM residency (impossible on 8GB). Env:
 * BENCH_CHUNK (default 16MiB), BENCH_CHUNKS (default 64), BENCH_RING (default 4).
 */
#define _FILE_OFFSET_BITS 64
#define _POSIX_C_SOURCE 200809L
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "wubu_weight_stream.h"
#include "wubu_pinned_pool.h"
#include "wubumm_vk2.h"

static double now_s(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

typedef struct { wubumm_vk_ctx_t *ctx; wubumm_vk_buf_t *buf; } vk_target_t;
static int upload_to_vk(void *dst, const void *src, size_t n, void *user) {
    (void)user; vk_target_t *t = (vk_target_t *)dst;
    wubumm_vk_buf_upload(t->ctx, t->buf, src, n);
    return 0;
}

int main(void) {
    const char *path = getenv("BENCH_FILE");
    if (!path) path = "C:/AI_NVMe/pi3/models/diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors";
    size_t chunk = (size_t)(getenv("BENCH_CHUNK") ? atoll(getenv("BENCH_CHUNK")) : 16 * 1024 * 1024);
    int nchunks = getenv("BENCH_CHUNKS") ? atoi(getenv("BENCH_CHUNKS")) : 64;
    int ring = getenv("BENCH_RING") ? atoi(getenv("BENCH_RING")) : 4;
    printf("BENCH file=%s chunk=%zuB chunks=%d ring=%d\n", path, chunk, nchunks, ring);

    wubumm_vk_ctx_t *vk = wubumm_vk2_create();
    assert(vk);
    wubu_pinned_pool_t *host = wubu_pinned_pool_create(chunk, 1);
    assert(host);
    void *h = wubu_pinned_pool_slot(host, 0);
    wubumm_vk_buf_t *vbuf = wubumm_vk_buf_create(vk, chunk, 0);
    assert(vbuf);
    vk_target_t target = { vk, vbuf };

    /* A: sequential read then upload. */
    FILE *f = fopen(path, "rb");
    assert(f);
    double t0 = now_s();
    for (int i = 0; i < nchunks; i++) {
        assert(fseeko(f, (off_t)((size_t)i * chunk), SEEK_SET) == 0);
        assert(fread(h, 1, chunk, f) == chunk);
        wubumm_vk_buf_upload(vk, vbuf, h, chunk);
    }
    double seq = now_s() - t0;
    fclose(f);

    /* B: tandem stream via wubu_weight_stream. */
    wubu_weight_stream_t *ws = wubu_weight_stream_create(1, 1, chunk, ring, upload_to_vk, NULL);
    assert(ws);
    t0 = now_s();
    for (int i = 0; i < nchunks; i++) {
        assert(wubu_weight_stream_add(ws, (uint64_t)i, path, (uint64_t)((size_t)i * chunk), chunk, &target) == 0);
    }
    for (int i = 0; i < nchunks; i++) {
        int fr = wubu_weight_stream_prefetch(ws, (uint64_t)i);
        assert(fr >= 0);
    }
    for (int i = 0; i < nchunks; i++) assert(wubu_weight_stream_wait(ws, i) == 0);
    double tandem = now_s() - t0;

    uint64_t chunks = 0, bytes = 0, ra = 0, ua = 0, ha = 0;
    wubu_weight_stream_stats(ws, &chunks, &bytes, &ra, &ua, &ha);
    printf("VK_STREAM_BENCH pinned=%d sequential=%.3fs tandem=%.3fs speedup=%.2fx bytes=%llu\n",
           wubu_weight_stream_pinned(ws), seq, tandem, seq / tandem,
           (unsigned long long)bytes);
    wubu_weight_stream_destroy(ws);
    wubumm_vk_buf_destroy(vk, vbuf);
    wubu_pinned_pool_destroy(host);
    wubumm_vk2_destroy(vk);
    return 0;
}
