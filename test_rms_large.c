/*
 * test_rms_large.c — Test RMSNorm shader with large inputs
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "src/wubumm_vk2.h"

#define H 5376
#define ROWS 2

int main() {
    wubumm_vk_ctx_t *vk = wubumm_vk2_create();
    if (!vk) { fprintf(stderr, "Failed to init Vulkan\n"); return 1; }
    
    size_t x_bytes = (size_t)ROWS * H * sizeof(float);
    wubumm_vk_buf_t *gpu_x = wubumm_vk_buf_create(vk, x_bytes, 0);
    wubumm_vk_buf_t *gpu_w = wubumm_vk_buf_create(vk, H * sizeof(float), 0);
    wubumm_vk_buf_t *gpu_out = wubumm_vk_buf_create(vk, x_bytes, 0);
    
    /* Fill input with LARGE values (simulating block output) */
    float *x = malloc(x_bytes);
    srand(42);
    for (int i = 0; i < ROWS * H; i++) {
        x[i] = ((float)rand() / RAND_MAX - 0.5f) * 1000.0f;  /* [-500, 500] */
    }
    
    /* Fill weight with 2.0 */
    float *w = malloc(H * sizeof(float));
    for (int i = 0; i < H; i++) w[i] = 2.0f;
    
    wubumm_vk_buf_upload(vk, gpu_x, x, x_bytes);
    wubumm_vk_buf_upload(vk, gpu_w, w, H * sizeof(float));
    
    /* Dispatch RMSNorm (shader 43 = rmsnorm_generic) */
    uint32_t p[] = {(uint32_t)ROWS, H, 0};
    wubumm_vk_buf_t *bufs[] = {gpu_x, gpu_w, gpu_out};
    int ret = wubumm_vk_dispatch(vk, 43, bufs, 3, p, 3, ROWS, 1, 1);
    fprintf(stderr, "RMSNorm dispatch returned: %d\n", ret);
    
    /* Readback using shader 42 */
    wubumm_vk_buf_t *gpu_readback = wubumm_vk_buf_create(vk, x_bytes, 1);
    {
        uint32_t rb_p[] = {(uint32_t)(ROWS * H)};
        wubumm_vk_buf_t *rb_bufs[] = {gpu_out, gpu_readback};
        ret = wubumm_vk_dispatch(vk, 42, rb_bufs, 2, rb_p, 1, (ROWS*H+255)/256, 1, 1);
        fprintf(stderr, "Readback dispatch returned: %d\n", ret);
    }
    
    /* Download result */
    float *out = malloc(x_bytes);
    wubumm_vk_buf_download(vk, gpu_readback, out, x_bytes);
    
    /* Check result */
    int nan_count = 0;
    float min_v = 1e30f, max_v = -1e30f;
    for (int i = 0; i < ROWS * H; i++) {
        if (isnan(out[i]) || isinf(out[i])) nan_count++;
        if (out[i] < min_v) min_v = out[i];
        if (out[i] > max_v) max_v = out[i];
    }
    fprintf(stderr, "Output: range=[%.4f, %.4f], NaN/Inf=%d/%d\n", min_v, max_v, nan_count, ROWS*H);
    
    /* Expected: RMS of input * weight */
    for (int row = 0; row < ROWS; row++) {
        double ss = 0;
        for (int i = 0; i < H; i++) ss += (double)x[row*H+i] * (double)x[row*H+i];
        float expected_rms = sqrtf(ss / H + 1e-6f);
        float actual_rms = 0;
        for (int i = 0; i < H; i++) {
            double v = out[row*H+i] / 2.0f;  // remove weight
            actual_rms += v * v;
        }
        actual_rms = sqrtf(actual_rms / H);
        fprintf(stderr, "Row %d: input_rms=%.4f, output_rms=%.4f (expected ~1.0 after norm, ~2.0 after weight)\n",
                row, expected_rms, actual_rms * 2.0f);
        fprintf(stderr, "  first 5: %.6f %.6f %.6f %.6f %.6f\n",
                out[row*H], out[row*H+1], out[row*H+2], out[row*H+3], out[row*H+4]);
    }
    
    free(x); free(w); free(out);
    wubumm_vk2_destroy(vk);
    return 0;
}
