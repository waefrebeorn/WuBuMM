/*
 * test_readback.c — Test readback shader with large buffer
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "src/wubumm_vk2.h"

#define H 5376
#define ROWS 3142  /* total_tokens */

int main() {
    wubumm_vk_ctx_t *vk = wubumm_vk2_create();
    if (!vk) { fprintf(stderr, "Failed to init Vulkan\n"); return 1; }
    
    size_t x_bytes = (size_t)ROWS * H * sizeof(float);
    fprintf(stderr, "Buffer size: %zu MB\n", x_bytes / (1024*1024));
    
    wubumm_vk_buf_t *gpu_x = wubumm_vk_buf_create(vk, x_bytes, 0);
    wubumm_vk_buf_t *gpu_readback = wubumm_vk_buf_create(vk, x_bytes, 1);
    
    /* Fill input with test pattern */
    float *x = malloc(x_bytes);
    for (int i = 0; i < ROWS * H; i++) {
        x[i] = (float)(i % 1000) / 100.0f;  /* predictable pattern */
    }
    
    wubumm_vk_buf_upload(vk, gpu_x, x, x_bytes);
    
    /* Readback using shader 42 */
    uint32_t rb_p[] = {(uint32_t)(ROWS * H)};
    wubumm_vk_buf_t *rb_bufs[] = {gpu_x, gpu_readback};
    int ret = wubumm_vk_dispatch(vk, 42, rb_bufs, 2, rb_p, 1, (ROWS*H+255)/256, 1, 1);
    fprintf(stderr, "Readback dispatch returned: %d\n", ret);
    
    /* Download result */
    float *out = malloc(x_bytes);
    wubumm_vk_buf_download(vk, gpu_readback, out, x_bytes);
    
    /* Check result */
    int nan_count = 0, mismatch = 0;
    float min_v = 1e30f, max_v = -1e30f;
    for (int i = 0; i < ROWS * H; i++) {
        if (isnan(out[i]) || isinf(out[i])) nan_count++;
        if (out[i] < min_v) min_v = out[i];
        if (out[i] > max_v) max_v = out[i];
        if (fabsf(out[i] - x[i]) > 0.01f) mismatch++;
    }
    fprintf(stderr, "Output: range=[%.4f, %.4f], NaN/Inf=%d, mismatch=%d / %d\n", 
            min_v, max_v, nan_count, mismatch, ROWS*H);
    
    /* Check first and last values */
    fprintf(stderr, "First 5: %.4f %.4f %.4f %.4f %.4f (expected %.4f %.4f %.4f %.4f %.4f)\n",
            out[0], out[1], out[2], out[3], out[4],
            x[0], x[1], x[2], x[3], x[4]);
    fprintf(stderr, "Last 5: %.4f %.4f %.4f %.4f %.4f (expected %.4f %.4f %.4f %.4f %.4f)\n",
            out[ROWS*H-5], out[ROWS*H-4], out[ROWS*H-3], out[ROWS*H-2], out[ROWS*H-1],
            x[ROWS*H-5], x[ROWS*H-4], x[ROWS*H-3], x[ROWS*H-2], x[ROWS*H-1]);
    
    free(x); free(out);
    wubumm_vk2_destroy(vk);
    return 0;
}
