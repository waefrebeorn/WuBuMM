/* Measure per-dispatch host overhead on this Vulkan backend. */
#include <assert.h>
#include <stdio.h>
#include <time.h>
#include "wubumm_vk2.h"

static double now_s(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

int main(void) {
    wubumm_vk_ctx_t *vk = wubumm_vk2_create();
    assert(vk);
    wubumm_vk_buf_t *a = wubumm_vk_buf_create(vk, 4096 * sizeof(float), 1);
    wubumm_vk_buf_t *b = wubumm_vk_buf_create(vk, 4096 * sizeof(float), 0);
    assert(a && b);
    const int N = 100;
    double t0 = now_s();
    for (int i = 0; i < N; i++) {
        uint32_t p[] = {4096, 0, 0, 0};
        wubumm_vk_buf_t *bufs[] = {a, a, b};
        wubumm_vk_dispatch(vk, 8, bufs, 3, p, 4, 16, 1, 1);
    }
    double dt = now_s() - t0;
    printf("VK_DISPATCH_BENCH: %d dispatches in %.3fs = %.2fms each\n",
           N, dt, dt * 1000.0 / N);
    wubumm_vk_buf_destroy(vk, a);
    wubumm_vk_buf_destroy(vk, b);
    wubumm_vk2_destroy(vk);
    return 0;
}
