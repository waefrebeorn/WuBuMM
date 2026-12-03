/* cuda_h3_attn_flash.cu — tensor-core (wmma) flash attention for the H3 DiT.
 *
 * WHY THIS EXISTS
 * ---------------
 * cuda_h3_attn_tiled.cu is a SIMT f32 kernel: one warp per query row, one score per lane,
 * scalar dot products. Measured on the a15 engine at LATENT_T=107 (T=13190 tokens,
 * HEADS=56, HDIM=128) it costs 33,017 ms per attention call — ~150 GFLOP/s on a card that
 * does tens of TFLOP/s of f16 tensor-core work. QK^T and P*V are exactly what mma is for.
 *
 * DESIGN (FlashAttention-2 shape, sm_75)
 *   grid = (ceil(T/BM), HEADS);  block = 128 threads = 4 warps
 *   each warp owns 16 query rows => BM = 64;  BN = 64 keys per iteration
 *   S = Q(16x128) x K^T(128xBN): 8 k-steps x 4 n-steps of m16n16k16 (f16 operands, f32 acc)
 *   online softmax in f32, P written to shared as f16, then O = O*alpha + P x V
 *
 * Global buffers stay f32 — same signature as cuda_h3_attn_device_tiled, so this is a
 * drop-in replacement and needs no extra conversion pass.
 *
 * BUILD (bench, no checkpoint, no 37 GB load):
 *   nvcc -O3 -arch=sm_75 -DH3FLASH_MAIN -o build/bench_attn_flash.exe \
 *        cuda_h3_attn_flash.cu cuda_h3_attn_tiled.cu
 *   build/bench_attn_flash.exe [T] [H] [D] [iters]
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
#ifndef H3F_BN
#define H3F_BN 64
#endif
#define H3F_D     128
#define H3F_WARPS (H3F_BM / 16)
#define H3F_THREADS (H3F_WARPS * 32)
#define H3F_LDK (H3F_D + 8)   /* f16 row stride: 136 halfs = 16B aligned, shifts banks by 4 */
#define H3F_LDV (H3F_D + 8)

#define H3F_QSZ (H3F_BM * H3F_D)   /* halfs */
#define H3F_SSZ (H3F_BM * H3F_BN)  /* floats */
#define H3F_KSZ (H3F_BN * H3F_LDK)
#define H3F_VSZ (H3F_BN * H3F_LDV)
#define H3F_PSZ (H3F_BM * H3F_BN)

/* Qs (half, BM*D) and Ss (float, BM*BN) occupy the SAME 16 KiB: Q fragments are pulled into
 * registers before the first score tile needs that memory. */
#define H3F_SQ (H3F_QSZ * 2)
#define H3F_SS (H3F_SSZ * 4)
#define H3F_BASE (H3F_SQ > H3F_SS ? H3F_SQ : H3F_SS)
#define H3F_STATE (H3F_WARPS * 16 * 3)  /* ms, ls, als */
#define H3F_SHARED (H3F_BASE + H3F_KSZ * 2 + H3F_VSZ * 2 + H3F_PSZ * 2 + H3F_STATE * 4)

/* fp32 accumulator element -> row of the 16x16 tile (wmma m16n16k16 layout). */
__device__ __forceinline__ int h3f_acc_row(int e, int lane)
{
    return (lane >> 2) + ((e & 2) ? 8 : 0);
}

__global__ __launch_bounds__(H3F_THREADS)
void h3_attn_flash_kernel(const float *__restrict__ Q, const float *__restrict__ K,
                          const float *__restrict__ V, float *__restrict__ O,
                          int T, int H, int D, float scale)
{
    extern __shared__ __align__(16) unsigned char smem[];
    __half *Qs = (__half *)smem;
    float  *Ss = (float *)smem;
    __half *Ks = (__half *)(smem + H3F_BASE);
    __half *Vs = (__half *)(smem + H3F_BASE + H3F_KSZ * 2);
    __half *Ps = (__half *)(smem + H3F_BASE + H3F_KSZ * 2 + H3F_VSZ * 2);
    float  *ms = (float *)(smem + H3F_BASE + H3F_KSZ * 2 + H3F_VSZ * 2 + H3F_PSZ * 2);
    float  *ls = ms + H3F_WARPS * 16;
    float  *als = ls + H3F_WARPS * 16;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int q0 = blockIdx.x * H3F_BM;
    const int h = blockIdx.y;
    const int stride = H * D;
    const int hoff = h * D;

    /* ---- stage Q once, f32 global -> f16 shared ---- */
    for (int idx = tid; idx < H3F_BM * H3F_D; idx += H3F_THREADS) {
        const int r = idx / H3F_D, d = idx - r * H3F_D;
        const int row = q0 + r;
        Qs[idx] = (row < T) ? __float2half(Q[(size_t)row * stride + hoff + d]) : __float2half(0.f);
    }
    __syncthreads();

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> qf[H3F_D / 16];
    for (int kk = 0; kk < H3F_D / 16; kk++)
        wmma::load_matrix_sync(qf[kk], Qs + (size_t)warp * 16 * H3F_D + kk * 16, H3F_D);
    __syncthreads();   /* Qs is dead from here on: Ss aliases it */

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> of[H3F_D / 16];
    for (int i = 0; i < H3F_D / 16; i++) wmma::fill_fragment(of[i], 0.f);

    if (lane < 16) {
        ms[warp * 16 + lane] = -CUDART_INF_F;
        ls[warp * 16 + lane] = 0.f;
        als[warp * 16 + lane] = 0.f;
    }
    __syncthreads();

    const int nseg = H3F_BN / 16;
    const int kseg = H3F_D / 16;

    for (int k0 = 0; k0 < T; k0 += H3F_BN) {
        for (int idx = tid; idx < H3F_BN * H3F_D; idx += H3F_THREADS) {
            const int j = idx / H3F_D, d = idx - j * H3F_D;
            const int kk = k0 + j;
            const bool ok = kk < T;
            Ks[j * H3F_LDK + d] = ok ? __float2half(K[(size_t)kk * stride + hoff + d]) : __float2half(0.f);
            Vs[j * H3F_LDV + d] = ok ? __float2half(V[(size_t)kk * stride + hoff + d]) : __float2half(0.f);
        }
        __syncthreads();

        /* ---- S = Q x K^T ---- */
        for (int ns = 0; ns < nseg; ns++) {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> sf;
            wmma::fill_fragment(sf, 0.f);
            for (int kk = 0; kk < kseg; kk++) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> kbf;
                wmma::load_matrix_sync(kbf, Ks + (size_t)(ns * 16) * H3F_LDK + kk * 16, H3F_LDK);
                wmma::mma_sync(sf, qf[kk], kbf, sf);
            }
            wmma::store_matrix_sync(Ss + (size_t)warp * 16 * H3F_BN + ns * 16, sf, H3F_BN,
                                    wmma::mem_row_major);
        }
        __syncwarp();

        /* ---- online softmax (one row per lane<16) ---- */
        if (lane < 16) {
            const int row = warp * 16 + lane;
            float *s = Ss + (size_t)row * H3F_BN;
            const int last = T - k0;                 /* keys actually present in this tile */
            float tmax = -CUDART_INF_F;
            for (int i = 0; i < H3F_BN; i++) {
                float v = (i < last) ? s[i] * scale : -CUDART_INF_F;
                s[i] = v;
                tmax = fmaxf(tmax, v);
            }
            const float m_old = ms[row];
            const float m_new = fmaxf(m_old, tmax);
            const float a = __expf(m_old - m_new);   /* m_old = -inf on the first tile -> 0 */
            ms[row] = m_new;
            als[row] = a;
            ls[row] *= a;
            __half *p = Ps + (size_t)row * H3F_BN;
            float sum = 0.f;
            for (int i = 0; i < H3F_BN; i++) {
                const float e = __expf(s[i] - m_new);
                p[i] = __float2half(e);
                sum += e;
            }
            ls[row] += sum;
        }
        __syncwarp();

        /* ---- O = O * alpha + P x V ---- */
        for (int i = 0; i < H3F_D / 16; i++) {
            float *acc = of[i].x;
            for (int e = 0; e < of[i].num_elements; e++)
                acc[e] *= als[warp * 16 + h3f_acc_row(e, lane)];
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
        __syncthreads();
    }

    /* ---- epilogue: divide by l, write f32, 64 columns per pass ---- */
    for (int pass = 0; pass < H3F_D / 64; pass++) {
        for (int i = 0; i < 4; i++)
            wmma::store_matrix_sync(Ss + (size_t)warp * 16 * 64 + i * 16,
                                    of[pass * 4 + i], 64, wmma::mem_row_major);
        __syncwarp();
        for (int idx = lane; idx < 16 * 64; idx += 32) {
            const int r = idx / 64, d = idx - r * 64;
            const int row = q0 + warp * 16 + r;
            if (row < T) {
                const float l = ls[warp * 16 + r];
                O[(size_t)row * stride + hoff + pass * 64 + d] =
                    Ss[(size_t)(warp * 16 + r) * 64 + d] / (l > 0.f ? l : 1.f);
            }
        }
        __syncwarp();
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
    return 0;
}

/* ---------------------------------------------------------------------------------------
 * PHASE PROFILER — clock64() per phase, summed across every block, printed per call.
 * Exists because the kernel is ~600x off the mma roofline and guessing which phase eats the
 * cycles is exactly the kind of theorising that hides the real defect.
 * ------------------------------------------------------------------------------------- */
extern "C" void *g_flash_prof = 0;   /* double[5]: stage, qk, softmax, pv, total */

__global__ __launch_bounds__(H3F_THREADS)
void h3_attn_flash_prof_kernel(const float *__restrict__ Q, const float *__restrict__ K,
                               const float *__restrict__ V, float *__restrict__ O,
                               int T, int H, int D, float scale, double *prof)
{
    extern __shared__ __align__(16) unsigned char smem[];
    __half *Qs = (__half *)smem;
    float  *Ss = (float *)smem;
    __half *Ks = (__half *)(smem + H3F_BASE);
    __half *Vs = (__half *)(smem + H3F_BASE + H3F_KSZ * 2);
    __half *Ps = (__half *)(smem + H3F_BASE + H3F_KSZ * 2 + H3F_VSZ * 2);
    float  *ms = (float *)(smem + H3F_BASE + H3F_KSZ * 2 + H3F_VSZ * 2 + H3F_PSZ * 2);
    float  *ls = ms + H3F_WARPS * 16;
    float  *als = ls + H3F_WARPS * 16;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int q0 = blockIdx.x * H3F_BM;
    const int h = blockIdx.y;
    const int stride = H * D;
    const int hoff = h * D;
    double t_stage = 0, t_qk = 0, t_sm = 0, t_pv = 0;
    long long c0;

    for (int idx = tid; idx < H3F_BM * H3F_D; idx += H3F_THREADS) {
        const int r = idx / H3F_D, d = idx - r * H3F_D;
        const int row = q0 + r;
        Qs[idx] = (row < T) ? __float2half(Q[(size_t)row * stride + hoff + d]) : __float2half(0.f);
    }
    __syncthreads();

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> qf[H3F_D / 16];
    for (int kk = 0; kk < H3F_D / 16; kk++)
        wmma::load_matrix_sync(qf[kk], Qs + (size_t)warp * 16 * H3F_D + kk * 16, H3F_D);
    __syncthreads();

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> of[H3F_D / 16];
    for (int i = 0; i < H3F_D / 16; i++) wmma::fill_fragment(of[i], 0.f);
    if (lane < 16) {
        ms[warp * 16 + lane] = -CUDART_INF_F;
        ls[warp * 16 + lane] = 0.f;
        als[warp * 16 + lane] = 0.f;
    }
    __syncthreads();

    const int nseg = H3F_BN / 16;
    const int kseg = H3F_D / 16;

    for (int k0 = 0; k0 < T; k0 += H3F_BN) {
        c0 = clock64();
        for (int idx = tid; idx < H3F_BN * H3F_D; idx += H3F_THREADS) {
            const int j = idx / H3F_D, d = idx - j * H3F_D;
            const int kk = k0 + j;
            const bool ok = kk < T;
            Ks[j * H3F_LDK + d] = ok ? __float2half(K[(size_t)kk * stride + hoff + d]) : __float2half(0.f);
            Vs[j * H3F_LDV + d] = ok ? __float2half(V[(size_t)kk * stride + hoff + d]) : __float2half(0.f);
        }
        __syncthreads();
        if (tid == 0) t_stage += (double)(clock64() - c0);

        c0 = clock64();
        for (int ns = 0; ns < nseg; ns++) {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> sf;
            wmma::fill_fragment(sf, 0.f);
            for (int kk = 0; kk < kseg; kk++) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> kbf;
                wmma::load_matrix_sync(kbf, Ks + (size_t)(ns * 16) * H3F_LDK + kk * 16, H3F_LDK);
                wmma::mma_sync(sf, qf[kk], kbf, sf);
            }
            wmma::store_matrix_sync(Ss + (size_t)warp * 16 * H3F_BN + ns * 16, sf, H3F_BN,
                                    wmma::mem_row_major);
        }
        __syncwarp();
        if (tid == 0) t_qk += (double)(clock64() - c0);

        c0 = clock64();
        if (lane < 16) {
            const int row = warp * 16 + lane;
            float *s = Ss + (size_t)row * H3F_BN;
            const int last = T - k0;
            float tmax = -CUDART_INF_F;
            for (int i = 0; i < H3F_BN; i++) {
                float v = (i < last) ? s[i] * scale : -CUDART_INF_F;
                s[i] = v;
                tmax = fmaxf(tmax, v);
            }
            const float m_old = ms[row];
            const float m_new = fmaxf(m_old, tmax);
            const float a = __expf(m_old - m_new);
            ms[row] = m_new;
            als[row] = a;
            ls[row] *= a;
            __half *p = Ps + (size_t)row * H3F_BN;
            float sum = 0.f;
            for (int i = 0; i < H3F_BN; i++) {
                const float e = __expf(s[i] - m_new);
                p[i] = __float2half(e);
                sum += e;
            }
            ls[row] += sum;
        }
        __syncwarp();
        if (tid == 0) t_sm += (double)(clock64() - c0);

        c0 = clock64();
        for (int i = 0; i < H3F_D / 16; i++) {
            float *acc = of[i].x;
            for (int e = 0; e < of[i].num_elements; e++)
                acc[e] *= als[warp * 16 + h3f_acc_row(e, lane)];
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
        __syncthreads();
        if (tid == 0) t_pv += (double)(clock64() - c0);
    }

    for (int pass = 0; pass < H3F_D / 64; pass++) {
        for (int i = 0; i < 4; i++)
            wmma::store_matrix_sync(Ss + (size_t)warp * 16 * 64 + i * 16,
                                    of[pass * 4 + i], 64, wmma::mem_row_major);
        __syncwarp();
        for (int idx = lane; idx < 16 * 64; idx += 32) {
            const int r = idx / 64, d = idx - r * 64;
            const int row = q0 + warp * 16 + r;
            if (row < T) {
                const float l = ls[warp * 16 + r];
                O[(size_t)row * stride + hoff + pass * 64 + d] =
                    Ss[(size_t)(warp * 16 + r) * 64 + d] / (l > 0.f ? l : 1.f);
            }
        }
        __syncwarp();
    }
    if (tid == 0) {
        atomicAdd((unsigned long long *)&prof[0], (unsigned long long)t_stage);
        atomicAdd((unsigned long long *)&prof[1], (unsigned long long)t_qk);
        atomicAdd((unsigned long long *)&prof[2], (unsigned long long)t_sm);
        atomicAdd((unsigned long long *)&prof[3], (unsigned long long)t_pv);
    }
}

extern "C" int cuda_h3_attn_device_flash_prof(const void *Q, const void *K, const void *V, void *O,
                                              int tokens, int heads, int dim)
{
    cudaFuncSetAttribute(h3_attn_flash_prof_kernel,
                         cudaFuncAttributeMaxDynamicSharedMemorySize, H3F_SHARED);
    double *prof = (double *)g_flash_prof;
    if (!prof) return 1;
    cudaMemset(prof, 0, 5 * sizeof(double));
    dim3 grid((tokens + H3F_BM - 1) / H3F_BM, heads);
    const float scale = 1.0f / sqrtf((float)dim);
    h3_attn_flash_prof_kernel<<<grid, H3F_THREADS, H3F_SHARED>>>(
        (const float *)Q, (const float *)K, (const float *)V, (float *)O, tokens, heads, dim, scale, prof);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { fprintf(stderr, "flashprof: launch: %s\n", cudaGetErrorString(e)); return 1; }
    e = cudaDeviceSynchronize();
    if (e != cudaSuccess) { fprintf(stderr, "flashprof: sync: %s\n", cudaGetErrorString(e)); return 1; }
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

    {   /* correctness vs the validated SIMT kernel on a small case */
        const int Ts = T > 512 ? 512 : T;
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
    if (getenv("H3FLASH_PROF")) {
        void *pp = 0;
        cudaMalloc(&pp, 5 * sizeof(double));
        g_flash_prof = pp;
        cuda_h3_attn_device_flash_prof(dq, dk, dv, dfl, T, H, D);
        double h[5] = {0, 0, 0, 0, 0};
        cudaMemcpy(h, pp, 5 * sizeof(double), cudaMemcpyDeviceToHost);
        const double tot = h[0] + h[1] + h[2] + h[3];
        printf("PROF blocks=%d  stage=%.1f%% qk=%.1f%% softmax=%.1f%% pv=%.1f%%  cycles/block=%.3g\n",
               ((T + H3F_BM - 1) / H3F_BM) * H,
               100.0 * h[0] / tot, 100.0 * h[1] / tot, 100.0 * h[2] / tot, 100.0 * h[3] / tot,
               tot / (double)(((T + H3F_BM - 1) / H3F_BM) * H));
        cudaFree(pp);
        g_flash_prof = 0;
        return 0;
    }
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
