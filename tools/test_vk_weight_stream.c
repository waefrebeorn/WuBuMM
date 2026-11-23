/* Byte-exact Vulkan upload gate for the Strata-style weight streamer. */
#define _POSIX_C_SOURCE 200809L
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "wubu_weight_stream.h"
#include "wubumm_vk2.h"

typedef struct {
    wubumm_vk_ctx_t *ctx;
    wubumm_vk_buf_t *buf;
} vk_target_t;

static int upload_to_vk(void *dst, const void *src, size_t n, void *user) {
    (void)user;
    /* The chunk's vram_dst is its vk_target_t*, so no global table needed. */
    vk_target_t *t = (vk_target_t *)dst;
    wubumm_vk_buf_upload(t->ctx, t->buf, src, n);
    return 0;
}

int main(void) {
    const size_t CH = 4096, N = 8;
    const char *path = "build/tmp/vk_stream_weights.bin";
    FILE *f = fopen(path, "wb");
    assert(f);
    for (size_t i = 0; i < N; i++) {
        unsigned char b[CH];
        memset(b, (int)(i + 1), CH);
        fwrite(b, 1, CH, f);
    }
    fclose(f);

    wubumm_vk_ctx_t *vk = wubumm_vk2_create();
    assert(vk);
    printf("VK device: %s\n", wubumm_vk_device_name(vk));

    wubu_weight_stream_t *ws = wubu_weight_stream_create(1, 1, CH, 4, upload_to_vk, NULL);
    assert(ws);
    vk_target_t targets[N];
    for (size_t i = 0; i < N; i++) {
        targets[i].ctx = vk;
        targets[i].buf = wubumm_vk_buf_create(vk, CH, 0);
        assert(targets[i].buf);
        assert(wubu_weight_stream_add(ws, i, path, (uint64_t)(i * CH), CH, &targets[i]) == 0);
    }
    for (size_t i = 0; i < N; i++) {
        int fr = wubu_weight_stream_prefetch(ws, i);
        assert(fr >= 0);
    }
    for (size_t i = 0; i < N; i++) assert(wubu_weight_stream_wait(ws, (int)i) == 0);

    wubumm_vk_wait(vk);
    for (size_t i = 0; i < N; i++) {
        unsigned char got[CH];
        wubumm_vk_buf_download(vk, targets[i].buf, got, CH);
        for (size_t j = 0; j < CH; j++) assert(got[j] == (unsigned char)(i + 1));
        wubumm_vk_buf_destroy(vk, targets[i].buf);
    }
    printf("VK_WEIGHT_STREAM: PASS pinned=%d chunks=%zu\n",
           wubu_weight_stream_pinned(ws), N);
    wubu_weight_stream_destroy(ws);
    wubumm_vk2_destroy(vk);
    return 0;
}
