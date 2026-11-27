/* bench_wmma_qk.cu — can tensor cores compute attention's QK^T on this card, and how fast?
 *
 * Bounded experiment before committing to a full flash-attention rewrite: this does ONLY
 * QK^T with nvcuda::wmma (16x16x16, f16 operands, f32 accumulate), checks it against a
 * scalar CPU reference, and reports TFLOPS.
 *
 * The shipping kernel reaches ~0.9 TFLOPS on the whole attention. If QK^T here lands well
 * above that, the tensor-core rewrite is justified; if it does not, the rewrite is not worth
 * writing and the estimate is wrong.
 *
 * build: nvcc -O3 -arch=sm_75 --std=c++14 -o build\bench_wmma_qk.exe tests\bench_wmma_qk.cu
 * usage: bench_wmma_qk.exe [T] [H] [D] [iters]
 */
#include <cuda_runtime.h>
#include <mma.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>

using namespace nvcuda;

/* One warp computes a 16x16 tile of S = Q·K^T for one head.
 * Q, K are [T][D] f16 for this head; S is [T][T] f32. */
/* 2x2 register blocking: one warp computes a 32x32 output block from two A tiles and two B
 * tiles, so each operand load feeds two tiles instead of one. The naive version reloads both
 * operands for every 16x16 tile, which is why it sits at 2.4 TFLOPS. */
__global__ void qk_wmma_kernel2(const __half *__restrict__ Q, const __half *__restrict__ K,
                                float *__restrict__ S, int T, int D, float scale) {
    const int row0 = blockIdx.y * 32;
    const int col0 = blockIdx.x * 32;
    if (row0 >= T || col0 >= T) return;

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a0, a1;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b0, b1;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c00, c01, c10, c11;
    wmma::fill_fragment(c00, 0.f); wmma::fill_fragment(c01, 0.f);
    wmma::fill_fragment(c10, 0.f); wmma::fill_fragment(c11, 0.f);

    for (int k0 = 0; k0 < D; k0 += 16) {
        if (row0 + 16 < T) wmma::load_matrix_sync(a1, Q + (size_t)(row0 + 16) * D + k0, D);
        if (col0 + 16 < T) wmma::load_matrix_sync(b1, K + (size_t)(col0 + 16) * D + k0, D);
        wmma::load_matrix_sync(a0, Q + (size_t)row0 * D + k0, D);
        wmma::load_matrix_sync(b0, K + (size_t)col0 * D + k0, D);
        wmma::mma_sync(c00, a0, b0, c00);
        if (col0 + 16 < T) wmma::mma_sync(c01, a0, b1, c01);
        if (row0 + 16 < T) {
            wmma::mma_sync(c10, a1, b0, c10);
            if (col0 + 16 < T) wmma::mma_sync(c11, a1, b1, c11);
        }
    }
    wmma::store_matrix_sync(S + (size_t)row0 * T + col0, c00, T, wmma::mem_row_major);
    if (col0 + 16 < T) wmma::store_matrix_sync(S + (size_t)row0 * T + col0 + 16, c01, T, wmma::mem_row_major);
    if (row0 + 16 < T) {
        wmma::store_matrix_sync(S + (size_t)(row0 + 16) * T + col0, c10, T, wmma::mem_row_major);
        if (col0 + 16 < T) wmma::store_matrix_sync(S + (size_t)(row0 + 16) * T + col0 + 16, c11, T, wmma::mem_row_major);
    }
}

__global__ void qk_wmma_kernel(const __half *__restrict__ Q, const __half *__restrict__ K,
                               float *__restrict__ S, int T, int D, float scale) {
    const int row0 = blockIdx.y * 16;
    const int col0 = blockIdx.x * 16;
    if (row0 >= T || col0 >= T) return;

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c;
    wmma::fill_fragment(c, 0.0f);

    for (int k0 = 0; k0 < D; k0 += 16) {
        /* A = Q[row0..row0+16, k0..k0+16]; B = K[col0..col0+16, k0..k0+16] used as columns,
         * which is exactly K·Q^T transposed -> the col_major layout gives S[i][j] = q_i . k_j */
        wmma::load_matrix_sync(a, Q + (size_t)row0 * D + k0, D);
        wmma::load_matrix_sync(b, K + (size_t)col0 * D + k0, D);
        wmma::mma_sync(c, a, b, c);
    }
    wmma::store_matrix_sync(S + (size_t)row0 * T + col0, c, T, wmma::mem_row_major);
}

static void ref_qk(const std::vector<__half> &Q, const std::vector<__half> &K,
                   std::vector<float> &S, int T, int D) {
    for (int i = 0; i < T; i++)
        for (int j = 0; j < T; j++) {
            float s = 0.f;
            for (int k = 0; k < D; k++)
                s += __half2float(Q[(size_t)i * D + k]) * __half2float(K[(size_t)j * D + k]);
            S[(size_t)i * T + j] = s;
        }
}

int main(int argc, char **argv) {
    int T = (argc > 1) ? atoi(argv[1]) : 944;
    int H = (argc > 2) ? atoi(argv[2]) : 56;
    int D = (argc > 3) ? atoi(argv[3]) : 128;
    int iters = (argc > 4) ? atoi(argv[4]) : 5;

    size_t n = (size_t)T * D;
    std::vector<__half> hq(n), hk(n);
    unsigned s = 12345u;
    for (size_t i = 0; i < n; i++) {
        s = s * 1664525u + 1013904223u;
        hq[i] = __float2half(((float)(s >> 8) / 16777216.0f - 0.5f) * 0.2f);
        s = s * 1664525u + 1013904223u;
        hk[i] = __float2half(((float)(s >> 8) / 16777216.0f - 0.5f) * 0.2f);
    }

    __half *dq, *dk; float *dS;
    cudaMalloc(&dq, n * 2); cudaMalloc(&dk, n * 2);
    cudaMalloc(&dS, (size_t)T * T * 4);
    cudaMemcpy(dq, hq.data(), n * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dk, hk.data(), n * 2, cudaMemcpyHostToDevice);

    int dev = 0; cudaGetDevice(&dev);
    cudaDeviceProp pr; cudaGetDeviceProperties(&pr, dev);
    printf("device: %s, %d SM\n", pr.name, pr.multiProcessorCount);

    dim3 grid((T + 15) / 16, (T + 15) / 16, 1);
    qk_wmma_kernel<<<grid, 32>>>(dq, dk, dS, T, D, 0.f);
    cudaError_t e = cudaDeviceSynchronize();
    if (e != cudaSuccess) { printf("kernel failed: %s\n", cudaGetErrorString(e)); return 1; }

    /* correctness against a single-head CPU reference */
    std::vector<float> got((size_t)T * T), want((size_t)T * T);
    cudaMemcpy(got.data(), dS, (size_t)T * T * 4, cudaMemcpyDeviceToHost);
    ref_qk(hq, hk, want, T, D);
    double mx = 0.0, mag = 0.0;
    for (size_t i = 0; i < (size_t)T * T; i++) {
        double d = fabs((double)got[i] - (double)want[i]);
        if (d > mx) mx = d;
        if (fabs((double)want[i]) > mag) mag = fabs((double)want[i]);
    }
    printf("QK^T wmma vs CPU f32: max|diff|=%.4e  rel=%.2e  (f16 operands, f32 accumulate)\n",
           mx, mx / (mag > 0 ? mag : 1));

    double flops = 2.0 * (double)T * T * D * H;   /* per head, times heads */
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    for (int i = 0; i < 2; i++)
        for (int h = 0; h < H; h++) qk_wmma_kernel<<<grid, 32>>>(dq, dk, dS, T, D, 0.f);
    cudaDeviceSynchronize();
    cudaEventRecord(e0);
    for (int i = 0; i < iters; i++)
        for (int h = 0; h < H; h++) qk_wmma_kernel<<<grid, 32>>>(dq, dk, dS, T, D, 0.f);
    cudaEventRecord(e1); cudaEventSynchronize(e1);
    float ms = 0.f; cudaEventElapsedTime(&ms, e0, e1); ms /= iters;
    printf("QK^T naive 16x16, all %d heads: %.2f ms  = %.3f TFLOPS\n", H, ms, flops / (ms * 1e-3) / 1e12);

    /* 2x2 register-blocked variant: same result, half the operand traffic */
    {
        dim3 g2((T + 31) / 32, (T + 31) / 32, 1);
        qk_wmma_kernel2<<<g2, 32>>>(dq, dk, dS, T, D, 0.f);
        cudaDeviceSynchronize();
        std::vector<float> got2((size_t)T * T);
        cudaMemcpy(got2.data(), dS, (size_t)T * T * 4, cudaMemcpyDeviceToHost);
        double mx2 = 0.0;
        for (size_t i = 0; i < (size_t)T * T; i++) {
            double d = fabs((double)got2[i] - (double)want[i]);
            if (d > mx2) mx2 = d;
        }
        printf("QK^T 2x2 vs CPU f32: max|diff|=%.4e\n", mx2);
        for (int i = 0; i < 2; i++) for (int h = 0; h < H; h++) qk_wmma_kernel2<<<g2, 32>>>(dq, dk, dS, T, D, 0.f);
        cudaDeviceSynchronize();
        cudaEventRecord(e0);
        for (int i = 0; i < iters; i++) for (int h = 0; h < H; h++) qk_wmma_kernel2<<<g2, 32>>>(dq, dk, dS, T, D, 0.f);
        cudaEventRecord(e1); cudaEventSynchronize(e1);
        float ms2 = 0.f; cudaEventElapsedTime(&ms2, e0, e1); ms2 /= iters;
        printf("QK^T 2x2 blocked, all %d heads: %.2f ms  = %.3f TFLOPS  (%.2fx)\n",
               H, ms2, flops / (ms2 * 1e-3) / 1e12, ms / ms2);
    }
    printf("(shipping scalar attention does the whole QK+PV at ~0.9 TFLOPS; QK alone is\n"
           " half its FLOPs, so any figure above ~2 TFLOPS justifies the rewrite)\n");
    return 0;
}
