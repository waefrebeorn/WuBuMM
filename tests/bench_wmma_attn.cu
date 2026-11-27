/* bench_wmma_attn.cu — full attention on tensor cores, three passes, measured and verified.
 *
 * Structure (deliberately simple before optimising):
 *   1.  S = Q·K^T            wmma 16x16x16, f16 in / f32 out        -> [T][T] f32
 *   2.  P = softmax(S * scale)  one block per row, coalesced        -> [T][T] f16
 *   3.  O = P·V              wmma, f16 in / f32 out                 -> [T][D] f32
 *
 * The intermediate S/P are materialised per head (944x944 f32 = 3.6 MB), which is affordable
 * and keeps the verification trivial. A flash-attention structure would avoid them, but this
 * answers the question that matters first: what does the whole attention cost on tensor
 * cores, and is it correct?
 *
 * build: nvcc -O3 -arch=sm_75 -std=c++14 -o build\bench_wmma_attn.exe tests\bench_wmma_attn.cu
 * usage: bench_wmma_attn.exe [T] [H] [D] [iters]      (verify runs at min(T,256))
 */
#include <cuda_runtime.h>
#include <mma.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <algorithm>

using namespace nvcuda;

__global__ void k_qk(const __half *__restrict__ Q, const __half *__restrict__ K,
                     float *__restrict__ S, int T, int D) {
    /* 2x2 register blocking: each A and B fragment load feeds two output tiles. */
    const int r0 = blockIdx.y * 32, c0 = blockIdx.x * 32;
    if (r0 < T && c0 < T) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a0, a1;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b0, b1;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> c00, c01, c10, c11;
        wmma::fill_fragment(c00, 0.f); wmma::fill_fragment(c01, 0.f);
        wmma::fill_fragment(c10, 0.f); wmma::fill_fragment(c11, 0.f);
        const bool r1ok = (r0 + 16) < T, c1ok = (c0 + 16) < T;
        for (int k0 = 0; k0 < D; k0 += 16) {
            wmma::load_matrix_sync(a0, Q + (size_t)r0 * D + k0, D);
            wmma::load_matrix_sync(b0, K + (size_t)c0 * D + k0, D);
            if (r1ok) wmma::load_matrix_sync(a1, Q + (size_t)(r0 + 16) * D + k0, D);
            if (c1ok) wmma::load_matrix_sync(b1, K + (size_t)(c0 + 16) * D + k0, D);
            wmma::mma_sync(c00, a0, b0, c00);
            if (c1ok) wmma::mma_sync(c01, a0, b1, c01);
            if (r1ok) { wmma::mma_sync(c10, a1, b0, c10); if (c1ok) wmma::mma_sync(c11, a1, b1, c11); }
        }
        wmma::store_matrix_sync(S + (size_t)r0 * T + c0, c00, T, wmma::mem_row_major);
        if (c1ok) wmma::store_matrix_sync(S + (size_t)r0 * T + c0 + 16, c01, T, wmma::mem_row_major);
        if (r1ok) { wmma::store_matrix_sync(S + (size_t)(r0 + 16) * T + c0, c10, T, wmma::mem_row_major);
                    if (c1ok) wmma::store_matrix_sync(S + (size_t)(r0 + 16) * T + c0 + 16, c11, T, wmma::mem_row_major); }
        return;
    }
    int row0 = blockIdx.y * 16, col0 = blockIdx.x * 16;
    if (row0 >= T || col0 >= T) return;
    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c;
    wmma::fill_fragment(c, 0.0f);
    for (int k0 = 0; k0 < D; k0 += 16) {
        wmma::load_matrix_sync(a, Q + (size_t)row0 * D + k0, D);
        wmma::load_matrix_sync(b, K + (size_t)col0 * D + k0, D);
        wmma::mma_sync(c, a, b, c);
    }
    wmma::store_matrix_sync(S + (size_t)row0 * T + col0, c, T, wmma::mem_row_major);
}

/* one block per query row: max, exp/sum, write f16 probabilities */
__global__ void k_softmax(const float *__restrict__ S, __half *__restrict__ P,
                          float *__restrict__ invsum, int T, float scale) {
    __shared__ float red[256];
    const int row = blockIdx.x;
    const float *s = S + (size_t)row * T;
    __half *p = P + (size_t)row * T;
    const int tid = threadIdx.x;
    float mx = -INFINITY;
    for (int j = tid; j < T; j += 256) mx = fmaxf(mx, s[j] * scale);
    red[tid] = mx; __syncthreads();
    for (int st = 128; st > 0; st >>= 1) { if (tid < st) red[tid] = fmaxf(red[tid], red[tid + st]); __syncthreads(); }
    const float m = red[0];
    float sum = 0.f;
    for (int j = tid; j < T; j += 256) sum += __expf(s[j] * scale - m);
    red[tid] = sum; __syncthreads();
    for (int st = 128; st > 0; st >>= 1) { if (tid < st) red[tid] += red[tid + st]; __syncthreads(); }
    const float inv = 1.0f / red[0];
    /* Write UNNORMALISED probabilities and hand back 1/sum: the previous version recomputed
     * exp a third time just to apply the normaliser, and a whole extra pass over T*T f16. */
    for (int j = tid; j < T; j += 256) p[j] = __float2half(__expf(s[j] * scale - m));
    if (tid == 0) invsum[row] = inv;
}

/* fold the softmax normaliser into the attention output instead of into P */
__global__ void k_scale_out(float *__restrict__ O, const float *__restrict__ invsum, int D) {
    const int row = blockIdx.y;
    const float k = invsum[row];
    float *o = O + (size_t)row * D;
    for (int d = blockIdx.x * blockDim.x + threadIdx.x; d < D; d += blockDim.x * gridDim.x) o[d] *= k;
}

__global__ void k_pv(const __half *__restrict__ P, const __half *__restrict__ V,
                     float *__restrict__ O, int T, int D) {
    const int r0 = blockIdx.y * 32, c0 = blockIdx.x * 32;
    if (r0 < T && c0 < D) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a0, a1;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b0, b1;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> q00, q01, q10, q11;
        wmma::fill_fragment(q00, 0.f); wmma::fill_fragment(q01, 0.f);
        wmma::fill_fragment(q10, 0.f); wmma::fill_fragment(q11, 0.f);
        const bool r1ok = (r0 + 16) < T, c1ok = (c0 + 16) < D;
        for (int k0 = 0; k0 < T; k0 += 16) {
            wmma::load_matrix_sync(a0, P + (size_t)r0 * T + k0, T);
            wmma::load_matrix_sync(b0, V + (size_t)k0 * D + c0, D);
            if (r1ok) wmma::load_matrix_sync(a1, P + (size_t)(r0 + 16) * T + k0, T);
            if (c1ok) wmma::load_matrix_sync(b1, V + (size_t)k0 * D + c0 + 16, D);
            wmma::mma_sync(q00, a0, b0, q00);
            if (c1ok) wmma::mma_sync(q01, a0, b1, q01);
            if (r1ok) { wmma::mma_sync(q10, a1, b0, q10); if (c1ok) wmma::mma_sync(q11, a1, b1, q11); }
        }
        wmma::store_matrix_sync(O + (size_t)r0 * D + c0, q00, D, wmma::mem_row_major);
        if (c1ok) wmma::store_matrix_sync(O + (size_t)r0 * D + c0 + 16, q01, D, wmma::mem_row_major);
        if (r1ok) { wmma::store_matrix_sync(O + (size_t)(r0 + 16) * D + c0, q10, D, wmma::mem_row_major);
                    if (c1ok) wmma::store_matrix_sync(O + (size_t)(r0 + 16) * D + c0 + 16, q11, D, wmma::mem_row_major); }
        return;
    }
    int row0 = blockIdx.y * 16, col0 = blockIdx.x * 16;
    if (row0 >= T || col0 >= D) return;
    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c;
    wmma::fill_fragment(c, 0.0f);
    for (int k0 = 0; k0 < T; k0 += 16) {
        wmma::load_matrix_sync(a, P + (size_t)row0 * T + k0, T);   /* A = P[16 rows][16 keys] */
        wmma::load_matrix_sync(b, V + (size_t)k0 * D + col0, D);   /* B = V[16 keys][16 dims] */
        wmma::mma_sync(c, a, b, c);
    }
    wmma::store_matrix_sync(O + (size_t)row0 * D + col0, c, D, wmma::mem_row_major);
}

static void cpu_ref(const std::vector<__half> &Q, const std::vector<__half> &K,
                    const std::vector<__half> &V, std::vector<float> &O, int T, int D) {
    std::vector<float> S((size_t)T * T);
    const float scale = 1.0f / sqrtf((float)D);
    for (int i = 0; i < T; i++)
        for (int j = 0; j < T; j++) {
            float s = 0.f;
            for (int k = 0; k < D; k++)
                s += __half2float(Q[(size_t)i * D + k]) * __half2float(K[(size_t)j * D + k]);
            S[(size_t)i * T + j] = s * scale;
        }
    for (int i = 0; i < T; i++) {
        float m = -INFINITY;
        for (int j = 0; j < T; j++) m = fmaxf(m, S[(size_t)i * T + j]);
        float sum = 0.f;
        for (int j = 0; j < T; j++) { S[(size_t)i * T + j] = expf(S[(size_t)i * T + j] - m); sum += S[(size_t)i * T + j]; }
        for (int j = 0; j < T; j++) S[(size_t)i * T + j] /= sum;
    }
    for (int i = 0; i < T; i++)
        for (int d = 0; d < D; d++) {
            float acc = 0.f;
            for (int j = 0; j < T; j++)
                acc += S[(size_t)i * T + j] * __half2float(V[(size_t)j * D + d]);
            O[(size_t)i * D + d] = acc;
        }
}

static void fill(std::vector<__half> &v, unsigned seed) {
    unsigned s = seed;
    for (auto &x : v) {
        s = s * 1664525u + 1013904223u;
        x = __float2half(((float)(s >> 8) / 16777216.0f - 0.5f) * 0.2f);
    }
}

int main(int argc, char **argv) {
    int T = (argc > 1) ? atoi(argv[1]) : 944;
    int H = (argc > 2) ? atoi(argv[2]) : 56;
    int D = (argc > 3) ? atoi(argv[3]) : 128;
    int iters = (argc > 4) ? atoi(argv[4]) : 5;
    int Tv = std::min(T, 256);

    /* ---- correctness at small T, one head ---- */
    {
        std::vector<__half> q((size_t)Tv * D), k((size_t)Tv * D), v((size_t)Tv * D);
        fill(q, 1); fill(k, 2); fill(v, 3);
        __half *dq, *dk, *dv; float *dS, *dO; __half *dP;
        cudaMalloc(&dq, (size_t)Tv * D * 2); cudaMalloc(&dk, (size_t)Tv * D * 2);
        cudaMalloc(&dv, (size_t)Tv * D * 2); cudaMalloc(&dS, (size_t)Tv * Tv * 4);
        cudaMalloc(&dP, (size_t)Tv * Tv * 2); cudaMalloc(&dO, (size_t)Tv * D * 4);
        float *dInv; cudaMalloc(&dInv, (size_t)Tv * 4);
        cudaMemcpy(dq, q.data(), (size_t)Tv * D * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dk, k.data(), (size_t)Tv * D * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dv, v.data(), (size_t)Tv * D * 2, cudaMemcpyHostToDevice);
        const float scale = 1.0f / sqrtf((float)D);
        k_qk<<<dim3((Tv + 31) / 32, (Tv + 31) / 32), 32>>>(dq, dk, dS, Tv, D);
        k_softmax<<<Tv, 256>>>(dS, dP, dInv, Tv, scale);
        k_pv<<<dim3((D + 31) / 32, (Tv + 31) / 32), 32>>>(dP, dv, dO, Tv, D);
        k_scale_out<<<dim3(1, Tv), 128>>>(dO, dInv, D);
        cudaError_t e = cudaDeviceSynchronize();
        if (e != cudaSuccess) { printf("verify kernel failed: %s\n", cudaGetErrorString(e)); return 1; }
        std::vector<float> got((size_t)Tv * D), want((size_t)Tv * D);
        cudaMemcpy(got.data(), dO, (size_t)Tv * D * 4, cudaMemcpyDeviceToHost);
        cpu_ref(q, k, v, want, Tv, D);
        double mx = 0.0, mag = 0.0;
        for (size_t i = 0; i < got.size(); i++) {
            double d = fabs((double)got[i] - (double)want[i]);
            if (d > mx) mx = d;
            if (fabs((double)want[i]) > mag) mag = fabs((double)want[i]);
        }
        printf("attention vs CPU f32 at T=%d: max|diff|=%.4e  rel=%.2e\n", Tv, mx, mx / (mag > 0 ? mag : 1));
        cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(dS); cudaFree(dP); cudaFree(dO); cudaFree(dInv);
    }

    /* ---- timing at full size ---- */
    std::vector<__half> q((size_t)T * D), k((size_t)T * D), v((size_t)T * D);
    fill(q, 1); fill(k, 2); fill(v, 3);
    __half *dq, *dk, *dv, *dP; float *dS, *dO;
    cudaMalloc(&dq, (size_t)T * D * 2); cudaMalloc(&dk, (size_t)T * D * 2);
    cudaMalloc(&dv, (size_t)T * D * 2); cudaMalloc(&dS, (size_t)T * T * 4);
    cudaMalloc(&dP, (size_t)T * T * 2); cudaMalloc(&dO, (size_t)T * D * 4);
    float *dInv; cudaMalloc(&dInv, (size_t)T * 4);
    cudaMemcpy(dq, q.data(), (size_t)T * D * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dk, k.data(), (size_t)T * D * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dv, v.data(), (size_t)T * D * 2, cudaMemcpyHostToDevice);
    const float scale = 1.0f / sqrtf((float)D);
    dim3 gqk((T + 31) / 32, (T + 31) / 32), gpv((D + 31) / 32, (T + 31) / 32);

    auto run_one_head = [&]() {
        k_qk<<<gqk, 32>>>(dq, dk, dS, T, D);
        k_softmax<<<T, 256>>>(dS, dP, dInv, T, scale);
        k_pv<<<gpv, 32>>>(dP, dv, dO, T, D);
        k_scale_out<<<dim3(1, T), 128>>>(dO, dInv, D);
    };
    for (int i = 0; i < 2; i++) for (int h = 0; h < H; h++) run_one_head();
    cudaDeviceSynchronize();
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    cudaEventRecord(e0);
    for (int i = 0; i < iters; i++) for (int h = 0; h < H; h++) run_one_head();
    cudaEventRecord(e1); cudaEventSynchronize(e1);
    float ms = 0.f; cudaEventElapsedTime(&ms, e0, e1); ms /= iters;
    double flops = 2.0 * 2.0 * (double)T * T * D * H;
    printf("full attention, all %d heads, tensor cores: %.2f ms = %.3f TFLOPS\n",
           H, ms, flops / (ms * 1e-3) / 1e12);
    printf("shipping scalar path measured ~28 ms at ~0.9 TFLOPS -> speedup %.2fx\n", 28.0 / ms);
    return 0;
}
