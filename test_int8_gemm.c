/* test_int8_gemm.c — Minimal test of INT8 GEMM shader with known data */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include "wubumm_vk2.h"

int main() {
    wubumm_vk_ctx_t *vk = wubumm_vk2_create();
    if (!vk) { fprintf(stderr, "No Vulkan\n"); return 1; }

    /* Test: C = A * B^T where:
     * A = [[1.0, 2.0, 3.0, 4.0]]  (1x4)
     * B = [[1.0, 0.0, 0.0, 0.0],
     *      [0.0, 1.0, 0.0, 0.0]]  (2x4)
     * B_quantized (INT8 with scale=1.0): same values
     * Expected C = [[1, 0], [0, 2]] ... wait, C = A * B^T
     * C[0,0] = 1*1 + 2*0 + 3*0 + 4*0 = 1
     * C[0,1] = 1*0 + 2*1 + 3*0 + 4*0 = 2
     */

    int M = 1, N = 2, K = 4;

    /* A buffer: [M*K] float32 */
    float A[4] = {1.0f, 2.0f, 3.0f, 4.0f};

    /* B buffer: [N, K] INT8 packed as uint32 */
    /* Row 0: [1, 0, 0, 0] -> uint32 = 0x00000001 */
    /* Row 1: [0, 1, 0, 0] -> uint32 = 0x00000100 */
    uint32_t B[2];
    B[0] = 0x01;  /* bytes: [1, 0, 0, 0] */
    B[1] = 0x0100; /* bytes: [0, 1, 0, 0] */

    /* Scale: [N] float32 */
    float scale[2] = {1.0f, 1.0f};

    /* C buffer: [M*N] float32 */
    float C[2] = {0, 0};

    /* Create buffers */
    wubumm_vk_buf_t *gpu_A = wubumm_vk_buf_create(vk, sizeof(A), 0);
    wubumm_vk_buf_t *gpu_B = wubumm_vk_buf_create(vk, sizeof(B), 0);
    wubumm_vk_buf_t *gpu_S = wubumm_vk_buf_create(vk, sizeof(scale), 0);
    wubumm_vk_buf_t *gpu_C = wubumm_vk_buf_create(vk, sizeof(C), 0);

    wubumm_vk_buf_upload(vk, gpu_A, A, sizeof(A));
    wubumm_vk_buf_upload(vk, gpu_B, B, sizeof(B));
    wubumm_vk_buf_upload(vk, gpu_S, scale, sizeof(scale));
    wubumm_vk_buf_upload(vk, gpu_C, C, sizeof(C));

    /* Dispatch INT8 GEMM (shader 36) */
    uint32_t p[] = {(uint32_t)M, (uint32_t)N, (uint32_t)K, 0, 0, 0};
    wubumm_vk_buf_t *bufs[] = {gpu_A, gpu_B, gpu_S, gpu_C};
    wubumm_vk_dispatch(vk, 36, bufs, 4, p, 6, 1, 1, 1);

    /* Read back */
    wubumm_vk_buf_download(vk, gpu_C, C, sizeof(C));

    printf("Result: C[0]=%.4f, C[1]=%.4f\n", C[0], C[1]);
    printf("Expected: C[0]=1.0000, C[1]=2.0000\n");

    wubumm_vk_wait(vk);
    wubumm_vk2_destroy(vk);
    return 0;
}
