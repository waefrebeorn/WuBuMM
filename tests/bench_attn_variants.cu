/* bench_attn_variants.cu — time and bit-compare the attention kernel variants.
 *
 * Sequestered experiment: random device buffers only, no checkpoint, no 37 GB load. Whole
 * benchmark is a few milliseconds of GPU time.
 *
 * Compares:
 *   scalar shared loads   (cuda_h3_attn_device_tiled)      - the shipping path
 *   float4 shared loads   (cuda_h3_attn_device_tiled_vec)  - same math, 4x fewer shared ops
 *
 * The two are supposed to be BIT-IDENTICAL: identical operation order, only the load
 * width changes. If max|diff| != 0 the "same order" claim is wrong and the variant must be
 * rejected before it is benchmarked for speed.
 *
 * build: nvcc -O3 -arch=sm_75 -DH3T_NO_MAIN -o build\bench_attn_variants.exe
 *        bench_attn_variants.cu cuda_h3_attn_tiled.cu
 * usage: bench_attn_variants.exe [T] [H] [D] [iters]
 */
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

extern "C" int cuda_h3_attn_device_tiled(const void *Q, const void *K, const void *V, void *O,
                                         int tokens, int heads, int dim);
extern "C" int cuda_h3_attn_device_tiled_vec(const void *Q, const void *K, const void *V, void *O,
                                             int tokens, int heads, int dim);

static void fill(float *p, size_t n, unsigned seed) {
    unsigned s = seed;
    for (size_t i = 0; i < n; i++) {
        s = s * 1664525u + 1013904223u;
        p[i] = ((float)(s >> 8) / 16777216.0f - 0.5f) * 0.1f;
    }
}

int main(int argc, char **argv) {
    int T = (argc > 1) ? atoi(argv[1]) : 944;
    int H = (argc > 2) ? atoi(argv[2]) : 56;
    int D = (argc > 3) ? atoi(argv[3]) : 128;
    int iters = (argc > 4) ? atoi(argv[4]) : 5;
    size_t n = (size_t)T * H * D;

    float *hq = (float *)malloc(n * 4), *hk = (float *)malloc(n * 4), *hv = (float *)malloc(n * 4);
    fill(hq, n, 1); fill(hk, n, 2); fill(hv, n, 3);

    float *dq, *dk, *dv, *oa, *ob;
    cudaMalloc(&dq, n * 4); cudaMalloc(&dk, n * 4); cudaMalloc(&dv, n * 4);
    cudaMalloc(&oa, n * 4); cudaMalloc(&ob, n * 4);
    cudaMemcpy(dq, hq, n * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dk, hk, n * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dv, hv, n * 4, cudaMemcpyHostToDevice);
    cudaMemset(oa, 0, n * 4); cudaMemset(ob, 0, n * 4);

    double flops = 2.0 * 2.0 * (double)T * T * D * H;   /* QK^T + PV */

    if (cuda_h3_attn_device_tiled(dq, dk, dv, oa, T, H, D)) { printf("scalar failed\n"); return 1; }
    if (cuda_h3_attn_device_tiled_vec(dq, dk, dv, ob, T, H, D)) { printf("vec failed\n"); return 1; }

    float *ha = (float *)malloc(n * 4), *hb = (float *)malloc(n * 4);
    cudaMemcpy(ha, oa, n * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(hb, ob, n * 4, cudaMemcpyDeviceToHost);
    double maxd = 0.0; size_t ndiff = 0;
    for (size_t i = 0; i < n; i++) {
        double d = fabs((double)ha[i] - (double)hb[i]);
        if (d > 0.0) ndiff++;
        if (d > maxd) maxd = d;
    }
    printf("bit-compare scalar vs vec : %s (max|diff|=%.3e, differing elements=%zu/%zu)\n",
           ndiff == 0 ? "IDENTICAL" : "DIFFERS", maxd, ndiff, n);

    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    struct { const char *name; int vec; } variants[2] = {{"scalar shared", 0}, {"float4 shared", 1}};
    for (int v = 0; v < 2; v++) {
        for (int i = 0; i < 2; i++)   /* warm */
            v ? cuda_h3_attn_device_tiled_vec(dq, dk, dv, ob, T, H, D)
              : cuda_h3_attn_device_tiled(dq, dk, dv, oa, T, H, D);
        cudaEventRecord(e0);
        for (int i = 0; i < iters; i++)
            v ? cuda_h3_attn_device_tiled_vec(dq, dk, dv, ob, T, H, D)
              : cuda_h3_attn_device_tiled(dq, dk, dv, oa, T, H, D);
        cudaEventRecord(e1); cudaEventSynchronize(e1);
        float ms = 0.f; cudaEventElapsedTime(&ms, e0, e1); ms /= iters;
        printf("%-15s %8.2f ms   %7.3f TFLOPS   (of ~40 f16-tensor / ~11 f32-CUDA peak)\n",
               variants[v].name, ms, flops / (ms * 1e-3) / 1e12);
    }
    printf("note: these entry points include a cudaDeviceSynchronize each, so subtract that\n"
           "      constant when comparing to a kernel-only figure.\n");
    return 0;
}
