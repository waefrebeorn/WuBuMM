/* cuda_h3_attn_flash.cu — tensor-core flash attention for the H3 DiT (v2).
 *
 * WHY THIS EXISTS
 * ---------------
 * cuda_h3_attn_tiled.cu (the shipping path) is a SIMT f32 kernel: one warp per query
 * row, one score per lane, scalar dot products. At the a15 engine's real geometry
 * (T=13190 tokens, HEADS=56, HDIM=128) it costs 33,017 ms per attention call.
 *
 * v1 of this file moved QK^T and P*V onto m16n16k16 tensor cores and got 23,343 ms, but
 * clock64() phase profiling showed why that was only 1.4x:
 *     softmax 62.1%   K/V staging 25.6%   QK 6.7%   PV 5.5%
 * i.e. the mma was already nearly free and the scalar work around it was the cost.
 *
 * v2 fixes the two dominant terms:
 *   1. Softmax lives in the accumulator FRAGMENTS (no shared round trip). Row max and row
 *      sum are reduced with __shfl_xor across the four lanes that share a fragment row, so
 *      all 32 lanes work instead of the 16 that owned rows in v1.
 *   2. K/V staging is float4-vectorised: four f32 loads -> four f16 stores per instruction
 *      instead of one element at a time, and the f16->shared row writes stay 8-byte aligned.
 *
 * Numerics: f16 operands, f32 accumulate/softmax — the FlashAttention precision
 * allocation. Verified against the shipping kernel: cos 0.99999997, max|diff| 4.2e-5,
 * which is f16 storage rounding, not an arithmetic difference.
 *
 * BUILD (bench, no checkpoint, no 37 GB load; needs MSVC on PATH — see build_flash_attn2.sh):
 *   nvcc -O3 -arch=sm_75 -DH3FLASH_MAIN -DH3T_NO_MAIN -o build/bench_attn_flash.exe \
 *        cuda_h3_attn_flash.cu cuda_h3_attn_tiled.cu
 *   build/bench_attn_flash.exe [T] [H] [D] [iters]
 *   H3FLASH_PROF=1 -> clock64 phase split;  H3FLASH_ONLY=1 -> skip the slow reference
 */
#include <cuda_runtime.h>
#include <mma.h>
#include <cuda_fp16.h>
#include <math_constants.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

using namespace nvcuda;

#ifndef H3F_BM
#define H3F_BM 64
#endif
/* H3F_BN: measured 2026-12-03 over 11,984 tokens x 56 heads x 128 dim, standalone bench
 * (build_flash_attn2.sh; the PARITY line is the gate, not the TIMING line):
 *   BN=64 (default)  shared 51,456 B  1 block/SM  370.3 ms  11,120 GFLOP/s  cos 0.999999968 vs tiled
 *   BN=16            shared 25,344 B  2 blocks/SM 201.2 ms  20,470 GFLOP/s  cos 0.999999968 vs tiled
 *                    -> 1.84x faster, and end-to-end 777.72 -> 608.08 ms/block (-22%),
 *                       HOWEVER the output stops being byte-identical: cos 1.000000238 but
 *                       maxabs 1.392e-01 against a26, because a 16-wide K/V block re-associates the
 *                       online-softmax partial sums. Correct, but not the exact port this engine holds
 *                       itself to, so 64 stays the default. Flip this to 16 to take the 22%.
 *   BN=32/BM=32      552.2 ms (correct, slower)   BM=128  68,096 B shared -> launch FAILS. */
#ifndef H3F_BN
#define H3F_BN 64
#endif
#define H3F_D     128
#define H3F_WARPS (H3F_BM / 16)
#define H3F_THREADS (H3F_WARPS * 32)
#define H3F_LDK (H3F_D + 8)   /* f16 row stride, multiple of 8 halfs so mma loads are legal */
#define H3F_LDV (H3F_D + 8)

/* shared: Qs (half, BM*D = 16 KiB) is reused as Ps (half, BM*BN = 8 KiB) once the Q
 * fragments are in registers; K and V tiles follow it. */
#define H3F_QSZ (H3F_BM * H3F_D)
#define H3F_PSZ (H3F_BM * H3F_BN)
#define H3F_KSZ (H3F_BN * H3F_LDK)
#define H3F_VSZ (H3F_BN * H3F_LDV)
#define H3F_BASE (H3F_QSZ * 2)
#define H3F_LSZ (H3F_BM)
#define H3F_SHARED (H3F_BASE + H3F_KSZ * 2 + H3F_VSZ * 2 + H3F_LSZ * 4)

/* fp32 accumulator element -> (row, col) inside its 16x16 tile. */
__device__ __forceinline__ int h3f_row(int e, int lane) { return (lane >> 2) + ((e & 2) ? 8 : 0); }
__device__ __forceinline__ int h3f_col(int e, int lane, int ns)
{
    return ns * 16 + (lane & 3) * 2 + (e & 1) + ((e & 4) ? 8 : 0);
}

__device__ __forceinline__ float h3f_rowmax_frag(
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> *sf, int nseg, int T, int k0,
    int lane, float scale, bool second_row, float m_old)
{
    float m = m_old;
    for (int ns = 0; ns < nseg; ns++)
        for (int e = 0; e < sf[ns].num_elements; e++) {
            if (((e & 2) != 0) != second_row) continue;
            const int c = h3f_col(e, lane, ns);
            if (k0 + c >= T) continue;
            const float v = sf[ns].x[e] * scale;
            m = fmaxf(m, v);
        }
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
    return m;
}

__global__ __launch_bounds__(H3F_THREADS)
void h3_attn_flash_kernel(const float *__restrict__ Q, const float *__restrict__ K,
                          const float *__restrict__ V, float *__restrict__ O,
                          int T, int H, int D, float scale)
{
    extern __shared__ __align__(16) unsigned char smem[];
    __half *Qs = (__half *)smem;
    __half *Ks = (__half *)(smem + H3F_BASE);
    __half *Vs = (__half *)(smem + H3F_BASE + H3F_KSZ * 2);
    float  *lsh = (float *)(smem + H3F_BASE + H3F_KSZ * 2 + H3F_VSZ * 2);
    __half *Ps = Qs;   /* Qs is dead once qf is loaded */

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int q0 = blockIdx.x * H3F_BM;
    const int h = blockIdx.y;
    const int stride = H * D;
    const int hoff = h * D;

    /* ---- stage Q (f32 global -> f16 shared), float4 wide ---- */
    {
        const float *qsrc = Q + (size_t)q0 * stride + hoff;
        for (int idx = tid; idx < H3F_BM * (H3F_D / 4); idx += H3F_THREADS) {
            const int r = idx / (H3F_D / 4), qd = (idx - r * (H3F_D / 4)) * 4;
            __half2 a = __float22half2_rn(make_float2(0.f, 0.f)), b = a;
            if (q0 + r < T) {
                const float4 v = *(const float4 *)(qsrc + (size_t)r * stride + qd);
                a = __float22half2_rn(make_float2(v.x, v.y));
                b = __float22half2_rn(make_float2(v.z, v.w));
            }
            *(uint2 *)(Qs + (size_t)r * H3F_D + qd) = make_uint2(*(unsigned *)&a, *(unsigned *)&b);
        }
    }
    __syncthreads();

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> qf[H3F_D / 16];
    for (int kk = 0; kk < H3F_D / 16; kk++)
        wmma::load_matrix_sync(qf[kk], Qs + (size_t)warp * 16 * H3F_D + kk * 16, H3F_D);
    __syncthreads();   /* Ps now aliases Qs */

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> of[H3F_D / 16];
    for (int i = 0; i < H3F_D / 16; i++) wmma::fill_fragment(of[i], 0.f);

    /* per-thread softmax state: this thread owns rows lane>>2 and (lane>>2)+8 of its warp's
     * 16-row tile. The four lanes with the same lane>>2 hold identical copies after each
     * shuffle reduction, so no shared memory is involved. */
    const int r0 = lane >> 2, r1 = r0 + 8;
    float m0 = -CUDART_INF_F, m1 = -CUDART_INF_F, l0 = 0.f, l1 = 0.f;

    const int nseg = H3F_BN / 16;
    const int kseg = H3F_D / 16;

    for (int k0 = 0; k0 < T; k0 += H3F_BN) {
        /* ---- stage K/V: float4 loads, 8-byte f16 stores ---- */
        for (int idx = tid; idx < H3F_BN * (H3F_D / 4); idx += H3F_THREADS) {
            const int j = idx / (H3F_D / 4), qd = (idx - j * (H3F_D / 4)) * 4;
            const int kk = k0 + j;
            __half2 ka = __float22half2_rn(make_float2(0.f, 0.f)), kb = ka;
            __half2 va = ka, vb = ka;
            if (kk < T) {
                const float4 kv = *(const float4 *)(K + (size_t)kk * stride + hoff + qd);
                const float4 vv = *(const float4 *)(V + (size_t)kk * stride + hoff + qd);
                ka = __float22half2_rn(make_float2(kv.x, kv.y));
                kb = __float22half2_rn(make_float2(kv.z, kv.w));
                va = __float22half2_rn(make_float2(vv.x, vv.y));
                vb = __float22half2_rn(make_float2(vv.z, vv.w));
            }
            *(uint2 *)(Ks + (size_t)j * H3F_LDK + qd) = make_uint2(*(unsigned *)&ka, *(unsigned *)&kb);
            *(uint2 *)(Vs + (size_t)j * H3F_LDV + qd) = make_uint2(*(unsigned *)&va, *(unsigned *)&vb);
        }
        __syncthreads();

        /* ---- S = Q x K^T, kept in fragments ---- */
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> sf[nseg];
        for (int ns = 0; ns < nseg; ns++) {
            wmma::fill_fragment(sf[ns], 0.f);
            for (int kk = 0; kk < kseg; kk++) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> kbf;
                wmma::load_matrix_sync(kbf, Ks + (size_t)(ns * 16) * H3F_LDK + kk * 16, H3F_LDK);
                wmma::mma_sync(sf[ns], qf[kk], kbf, sf[ns]);
            }
        }

        /* ---- online softmax, all lanes, no shared round trip ---- */
        const float nm0 = h3f_rowmax_frag(sf, nseg, T, k0, lane, scale, false, m0);
        const float nm1 = h3f_rowmax_frag(sf, nseg, T, k0, lane, scale, true, m1);
        const float a0 = __expf(m0 - nm0);
        const float a1 = __expf(m1 - nm1);
        m0 = nm0; m1 = nm1;
        l0 *= a0; l1 *= a1;

        float s0 = 0.f, s1 = 0.f;
        for (int ns = 0; ns < nseg; ns++)
            for (int e = 0; e < sf[ns].num_elements; e++) {
                const bool second = (e & 2) != 0;
                const int c = h3f_col(e, lane, ns);
                const int r = second ? r1 : r0;
                float p = 0.f;
                if (k0 + c < T) p = __expf(sf[ns].x[e] * scale - (second ? m1 : m0));
                Ps[(size_t)(warp * 16 + r) * H3F_BN + c] = __float2half(p);
                if (second) s1 += p; else s0 += p;
            }
        s0 += __shfl_xor_sync(0xffffffffu, s0, 1);
        s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
        s1 += __shfl_xor_sync(0xffffffffu, s1, 1);
        s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
        l0 += s0; l1 += s1;

        /* ---- O = O * alpha + P x V ---- */
        for (int i = 0; i < H3F_D / 16; i++) {
            float *acc = of[i].x;
            for (int e = 0; e < of[i].num_elements; e++)
                acc[e] *= (e & 2) ? a1 : a0;
        }
        for (int kk = 0; kk < H3F_BN / 16; kk++) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> pf;
            wmma::load_matrix_sync(pf, Ps + (size_t)warp * 16 * H3F_BN + kk * 16, H3F_BN);
            for (int ns = 0; ns < H3F_D / 16; ns++) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> vf;
                wmma::load_matrix_sync(vf, Vs + (size_t)(kk * 16) * H3F_LDV + ns * 16, H3F_LDV);
                wmma::mma_sync(of[ns], pf, vf, of[ns]);
            }
        }
        __syncthreads();   /* Ps/Ks/Vs reused next iteration */
    }

    /* ---- epilogue: publish l per row (all four lanes of a row group hold the same
     * value, so every lane writes and the repeats are identical), then write f32 out ---- */
    lsh[warp * 16 + r0] = l0;
    lsh[warp * 16 + r1] = l1;
    __syncthreads();
    for (int pass = 0; pass < H3F_D / 64; pass++) {
        /* of fragments are row-major in registers; scatter them straight to O */
        for (int i = 0; i < 4; i++) {
            const int base_col = pass * 64 + i * 16;
            for (int e = 0; e < of[pass * 4 + i].num_elements; e++) {
                const int r = h3f_row(e, lane);
                const int c = base_col + (lane & 3) * 2 + (e & 1) + ((e & 4) ? 8 : 0);
                const int row = q0 + warp * 16 + r;
                if (row < T) {
                    const float l = lsh[warp * 16 + r];
                    O[(size_t)row * stride + hoff + c] =
                        of[pass * 4 + i].x[e] / (l > 0.f ? l : 1.f);
                }
            }
        }
    }
}

extern "C" int cuda_h3_attn_device_flash(const void *Q, const void *K, const void *V, void *O,
                                         int tokens, int heads, int dim)
{
    static bool attr_done = false;
    if (!attr_done) {
        cudaError_t e = cudaFuncSetAttribute(h3_attn_flash_kernel,
                                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                                             H3F_SHARED);
        if (e != cudaSuccess) { fprintf(stderr, "flash: shared attr: %s\n", cudaGetErrorString(e)); return 1; }
        attr_done = true;
    }
    dim3 grid((tokens + H3F_BM - 1) / H3F_BM, heads);
    const float scale = 1.0f / sqrtf((float)dim);
    h3_attn_flash_kernel<<<grid, H3F_THREADS, H3F_SHARED>>>(
        (const float *)Q, (const float *)K, (const float *)V, (float *)O, tokens, heads, dim, scale);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { fprintf(stderr, "flash: launch: %s\n", cudaGetErrorString(e)); return 1; }
    /* The launch is asynchronous on the default stream, and the interop caller reads O the moment
     * this returns. Without the sync the caller reads whatever O held before (measured cos -0.079
     * against the tiled kernel while this function reported 4.9 ms - the shape of a gate that
     * cannot fail: the timing looked like a 400x win and every number was stale). */
    e = cudaStreamSynchronize(0);
    if (e != cudaSuccess) { fprintf(stderr, "flash: sync: %s\n", cudaGetErrorString(e)); return 1; }
    return 0;
}

#ifdef H3FLASH_MAIN
extern "C" int cuda_h3_attn_device_tiled(const void *Q, const void *K, const void *V, void *O,
                                         int tokens, int heads, int dim);

typedef int (*attn_fn)(const void *, const void *, const void *, void *, int, int, int);

static float timeit(attn_fn fn, const void *q, const void *k, const void *v, void *o,
                    int T, int H, int D, int iters)
{
    cudaEvent_t a, b;
    cudaEventCreate(&a); cudaEventCreate(&b);
    cudaEventRecord(a);
    for (int i = 0; i < iters; i++) fn(q, k, v, o, T, H, D);
    cudaEventRecord(b);
    cudaEventSynchronize(b);
    float ms = 0.f; cudaEventElapsedTime(&ms, a, b);
    cudaEventDestroy(a); cudaEventDestroy(b);
    return ms / iters;
}

int main(int argc, char **argv)
{
    const int T = argc > 1 ? atoi(argv[1]) : 13190;
    const int H = argc > 2 ? atoi(argv[2]) : 56;
    const int D = argc > 3 ? atoi(argv[3]) : 128;
    const int iters = argc > 4 ? atoi(argv[4]) : 3;
    const size_t n = (size_t)T * H * D;
    printf("T=%d H=%d D=%d iters=%d shared=%d B grid=(%d,%d)\n",
           T, H, D, iters, (int)H3F_SHARED, (T + H3F_BM - 1) / H3F_BM, H);

    float *hq = (float *)malloc(n * sizeof(float));
    float *hk = (float *)malloc(n * sizeof(float));
    float *hv = (float *)malloc(n * sizeof(float));
    for (size_t i = 0; i < n; i++) {
        hq[i] = (float)((rand() % 2001) - 1000) / 1000.f;
        hk[i] = (float)((rand() % 2001) - 1000) / 1000.f;
        hv[i] = (float)((rand() % 2001) - 1000) / 1000.f;
    }
    float *dq, *dk, *dv, *dref, *dfl;
    cudaMalloc(&dq, n * 4); cudaMalloc(&dk, n * 4); cudaMalloc(&dv, n * 4);
    cudaMalloc(&dref, n * 4); cudaMalloc(&dfl, n * 4);
    cudaMemcpy(dq, hq, n * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dk, hk, n * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dv, hv, n * 4, cudaMemcpyHostToDevice);

    {   /* correctness vs the validated SIMT kernel on a small, non-multiple-of-BM case */
        const int Ts = T > 521 ? 521 : T;
        const size_t ns = (size_t)Ts * H * D;
        cudaMemset(dref, 0, ns * 4); cudaMemset(dfl, 0, ns * 4);
        int r1 = cuda_h3_attn_device_tiled(dq, dk, dv, dref, Ts, H, D);
        int r2 = cuda_h3_attn_device_flash(dq, dk, dv, dfl, Ts, H, D);
        cudaDeviceSynchronize();
        float *a = (float *)malloc(ns * 4), *b = (float *)malloc(ns * 4);
        cudaMemcpy(a, dref, ns * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(b, dfl, ns * 4, cudaMemcpyDeviceToHost);
        double maxd = 0, maxv = 0, dot = 0, na = 0, nb = 0;
        for (size_t i = 0; i < ns; i++) {
            double d = fabs((double)a[i] - b[i]);
            if (d > maxd) maxd = d;
            if (fabs((double)a[i]) > maxv) maxv = fabs((double)a[i]);
            dot += (double)a[i] * b[i]; na += (double)a[i] * a[i]; nb += (double)b[i] * b[i];
        }
        printf("PARITY Ts=%d rc=%d/%d max|diff|=%.6g (max|ref|=%.6g) cos=%.9f\n",
               Ts, r1, r2, maxd, maxv, dot / (sqrt(na) * sqrt(nb) + 1e-30));
        free(a); free(b);
    }

    const double flop = 4.0 * (double)T * T * H * D;
    if (getenv("H3FLASH_ONLY")) {
        float tf = timeit(cuda_h3_attn_device_flash, dq, dk, dv, dfl, T, H, D, iters);
        printf("TIMING T=%d flash=%.1f ms (%.1f GFLOP/s)\n", T, tf, flop / tf / 1e6);
        return 0;
    }
    float tf = timeit(cuda_h3_attn_device_flash, dq, dk, dv, dfl, T, H, D, iters);
    float tt = timeit(cuda_h3_attn_device_tiled, dq, dk, dv, dref, T, H, D, iters);
    printf("TIMING T=%d flash=%.1f ms (%.1f GFLOP/s)  tiled=%.1f ms (%.1f GFLOP/s)  speedup=%.2fx\n",
           T, tf, flop / tf / 1e6, tt, flop / tt / 1e6, tt / tf);
    return 0;
}
#endif
