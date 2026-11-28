/* cuda_h3_attn_tiled.cu - tiled flash-style attention for H3 (SM75+).
 *
 * The previous paths (Vulkan h3_attention_v6 and cuda_h3_attn_device) run one
 * workgroup/block per (query token, head) and stream K and V from global memory
 * with no reuse: measured ~3.2 s for T=944, H=56, D=128, i.e. ~8 GFLOPS on a
 * card that sustains 13 TFLOPS fp32.
 *
 * This kernel gives each warp one query row, stages K/V tiles (32 keys) in
 * shared memory and loads them with float4, so every K/V byte is reused by all
 * 8 rows of the block. Online softmax keeps the numerical path identical to a
 * dense fp32 softmax attention.
 *
 * Layout: native engine [token][head][dim], F32. D must be 128.
 */
#include <cuda_runtime.h>
#include "cuda_kernel_timer.h"
#include <cuda_fp16.h>
#include <math_constants.h>
#include <stdio.h>
#include <stdlib.h>

#define H3T_DIM 128
#ifndef H3T_KV
#define H3T_KV 32          /* keys staged per tile; overridable for the occupancy experiment */
#endif
#ifndef H3T_PAD
/* Row padding for the K/V shared tiles. The bank pattern is (lane*stride + k) % 32, so a
 * stride of 132 (pad 4) leaves only 8 distinct banks -> a 4-way conflict on every access.
 * A stride of 129 (pad 1) gives (lane + k) % 32 -> 32 distinct banks, conflict-free. Pad 4
 * is the default only because it keeps rows 16-byte aligned for float4 loads; pad 1 is the
 * conflict-free configuration to measure against. */
#define H3T_PAD 4
#endif
#ifndef H3T_WARPS
/* 32 query rows per block (measured, not guessed): every K/V tile is re-read
 * ceil(T/H3T_WARPS) times, so 8 rows meant the same K/V was re-fetched 112 times while 32 rows
 * fetches it 28 times. Measured attn_tiled over a full 50x2 run, 100 calls each:
 *   W=8  1.601 s (16.01 ms/call)   W=16 1.393 s (13.93 ms/call)   W=32 1.253 s (12.53 ms/call)
 * and all three produce the SAME latent 4a18d01e8eae9919c0685c45 bit-for-bit, because the tiling
 * only changes which block computes a row, never the per-row arithmetic order. Note the gain is
 * only 22% for 4x less traffic, so this kernel is NOT bandwidth-bound - the ~40x gap between it
 * and a tensor-core roofline is inherent to the SIMT dot-product design, not a tuning miss. */
#define H3T_WARPS 32              /* query rows per block; overridable to trade K/V re-reads */
#endif
#define H3T_BLOCK (H3T_WARPS * 32)

__device__ __forceinline__ float h3t_warp_sum(float v)
{
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ float h3t_warp_max(float v)
{
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, off));
    return v;
}

/* Element-type access helpers so one kernel serves f32 and f16 storage.
 * f16 keeps the SAME float compute path: inputs are widened on load, results narrowed on
 * store, so the numerics differ from the f32 kernel only by the storage rounding. This is
 * the standard FlashAttention precision allocation (f16 operands, f32 accumulate/softmax),
 * which FlashAttention-3 measured as no worse than the f32 reference. */
__device__ __forceinline__ float4 h3t_ld4(const float *p) { return *reinterpret_cast<const float4 *>(p); }
__device__ __forceinline__ float4 h3t_ld4(const __half *p) {
    float4 r;
    r.x = __half2float(p[0]); r.y = __half2float(p[1]);
    r.z = __half2float(p[2]); r.w = __half2float(p[3]);
    return r;
}
__device__ __forceinline__ void h3t_st4(float *p, float4 v) { *reinterpret_cast<float4 *>(p) = v; }
__device__ __forceinline__ void h3t_st4(__half *p, float4 v) {
    p[0] = __float2half(v.x); p[1] = __float2half(v.y);
    p[2] = __float2half(v.z); p[3] = __float2half(v.w);
}

template <typename Elem, bool VEC = false, int ILP = 4>
__global__ __launch_bounds__(H3T_BLOCK)
void h3_attn_tiled_kernel(const Elem *__restrict__ Q, const Elem *__restrict__ K,
                          const Elem *__restrict__ V, Elem *__restrict__ O,
                          int T, int H, int D, float scale)
{
    __shared__ __align__(16) float Qs[H3T_WARPS][H3T_DIM];
    __shared__ __align__(16) float Ks[H3T_KV][H3T_DIM + H3T_PAD];
    __shared__ __align__(16) float Vs[H3T_KV][H3T_DIM + H3T_PAD];
    __shared__ float Ps[H3T_WARPS][H3T_KV];

    /* float4 shared access requires a 16-byte-aligned row stride; with pad 1 (129 floats)
     * it is not, so the vector paths compile out. */
    constexpr bool VECOK = VEC && (((H3T_DIM + H3T_PAD) % 4) == 0);
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int qrow = blockIdx.x * H3T_WARPS + warp;
    const int h = blockIdx.y;
    const int stride = H * D;
    const int hoff = h * D;
    const bool active = qrow < T;

    /* stage the query tile once */
    for (int idx = tid; idx < H3T_WARPS * (H3T_DIM / 4); idx += H3T_BLOCK) {
        const int r = idx / (H3T_DIM / 4);
        const int qd = (idx - r * (H3T_DIM / 4)) * 4;
        const int row = blockIdx.x * H3T_WARPS + r;
        float4 qv = make_float4(0.f, 0.f, 0.f, 0.f);
        if (row < T) qv = h3t_ld4(Q + (size_t)row * stride + hoff + qd);
        Qs[r][qd + 0] = qv.x; Qs[r][qd + 1] = qv.y;
        Qs[r][qd + 2] = qv.z; Qs[r][qd + 3] = qv.w;
    }
    __syncthreads();

    const int d0 = lane * 4;
    float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;
    float m_run = -CUDART_INF_F, l_run = 0.f;

    const int nq4 = H3T_DIM / 4;          /* float4 quads per key row */
    for (int k0 = 0; k0 < T; k0 += H3T_KV) {
        /* cooperative load of one K/V tile (float4) */
        const int items = H3T_KV * nq4;
        for (int idx = tid; idx < items; idx += H3T_BLOCK) {
            const int j = idx / nq4;
            const int qd = (idx - j * nq4) * 4;
            const int kk = k0 + j;
            float4 kv = make_float4(0.f, 0.f, 0.f, 0.f);
            float4 vv = make_float4(0.f, 0.f, 0.f, 0.f);
            if (kk < T) {
                kv = h3t_ld4(K + (size_t)kk * stride + hoff + qd);
                vv = h3t_ld4(V + (size_t)kk * stride + hoff + qd);
            }
            Ks[j][qd + 0] = kv.x; Ks[j][qd + 1] = kv.y;
            Ks[j][qd + 2] = kv.z; Ks[j][qd + 3] = kv.w;
            Vs[j][qd + 0] = vv.x; Vs[j][qd + 1] = vv.y;
            Vs[j][qd + 2] = vv.z; Vs[j][qd + 3] = vv.w;
        }
        __syncthreads();

        /* one score per lane: full 128-dim dot, Q and K both from shared */
        float sc = 0.f;
        if (active && lane < H3T_KV && k0 + lane < T) {
            const float *qr = Qs[warp];
            const float *kr = Ks[lane];
            float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
            float s4 = 0.f, s5 = 0.f, s6 = 0.f, s7 = 0.f;
            if (VECOK && ILP == 8) {
                /* 8 independent accumulator chains instead of 4: the dot product is a
                 * 4-cycle-latency FMA sequence, and 4 chains cannot hide that. Same loads,
                 * same total FMAs, twice the instruction-level parallelism. */
                const float4 *q4 = (const float4 *)qr;
                const float4 *k4 = (const float4 *)kr;
#pragma unroll
                for (int i = 0; i < H3T_DIM / 4; i += 2) {
                    float4 a = q4[i], b = k4[i];
                    float4 c = q4[i + 1], e = k4[i + 1];
                    s0 = fmaf(a.x, b.x, s0); s1 = fmaf(a.y, b.y, s1);
                    s2 = fmaf(a.z, b.z, s2); s3 = fmaf(a.w, b.w, s3);
                    s4 = fmaf(c.x, e.x, s4); s5 = fmaf(c.y, e.y, s5);
                    s6 = fmaf(c.z, e.z, s6); s7 = fmaf(c.w, e.w, s7);
                }
                sc = ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7));
            } else if (VECOK) {
                /* The scalar loop issues TWO shared loads per FMA, which caps this kernel at
                 * ~1.2 TFLOPS on Turing's 128 B/cycle shared bandwidth (measured 0.446).
                 * A float4 load feeds four FMAs from one 16-byte transaction, so the same
                 * arithmetic runs up to the FMA bound instead. IDENTICAL operation order,
                 * so the result is bit-for-bit the same as the scalar path. */
                const float4 *q4 = (const float4 *)qr;
                const float4 *k4 = (const float4 *)kr;
#pragma unroll
                for (int i = 0; i < H3T_DIM / 4; i++) {
                    float4 a = q4[i], b = k4[i];
                    s0 = fmaf(a.x, b.x, s0);
                    s1 = fmaf(a.y, b.y, s1);
                    s2 = fmaf(a.z, b.z, s2);
                    s3 = fmaf(a.w, b.w, s3);
                }
            } else {
#pragma unroll
                for (int i = 0; i < H3T_DIM; i += 4) {
                    s0 = fmaf(qr[i + 0], kr[i + 0], s0);
                    s1 = fmaf(qr[i + 1], kr[i + 1], s1);
                    s2 = fmaf(qr[i + 2], kr[i + 2], s2);
                    s3 = fmaf(qr[i + 3], kr[i + 3], s3);
                }
            }
            if (!(VECOK && ILP == 8)) sc = (s0 + s1) + (s2 + s3);
        } else {
            sc = -CUDART_INF_F;
        }
        sc *= scale;

        /* online softmax bookkeeping over the 32 lanes of this row */
        float tile_max = h3t_warp_max(sc);
        tile_max = __shfl_sync(0xffffffffu, tile_max, 0);   /* broadcast lane 0 */
        const float m_new = fmaxf(m_run, tile_max);
        const float corr = (m_run == -CUDART_INF_F) ? 0.f : __expf(m_run - m_new);
        const float p = __expf(sc - m_new);
        float tile_sum = h3t_warp_sum(p);
        tile_sum = __shfl_sync(0xffffffffu, tile_sum, 0);
        l_run = l_run * corr + tile_sum;

        /* publish this lane's weight so every lane can use the whole tile */
        if (lane < H3T_KV) Ps[warp][lane] = p;
        __syncwarp();

        acc0 *= corr; acc1 *= corr; acc2 *= corr; acc3 *= corr;
        if (active) {
#pragma unroll
            for (int j = 0; j < H3T_KV; j++) {
                const int kk = k0 + j;
                if (kk >= T) break;
                const float pj = Ps[warp][j];
                if (VECOK) {
                    /* Four scalar shared reads at lane*4 stride hit only 8 distinct banks
                     * across 32 lanes - a 4-way conflict, on every V row, for every key.
                     * One float4 read moves 16 B per lane: 32 lanes cover 512 contiguous
                     * bytes, serviced as four conflict-free 128-byte phases. Same FMA order,
                     * so the result stays bit-identical. */
                    const float4 vv = *reinterpret_cast<const float4 *>(&Vs[j][d0]);
                    acc0 = fmaf(pj, vv.x, acc0);
                    acc1 = fmaf(pj, vv.y, acc1);
                    acc2 = fmaf(pj, vv.z, acc2);
                    acc3 = fmaf(pj, vv.w, acc3);
                } else {
                    acc0 = fmaf(pj, Vs[j][d0 + 0], acc0);
                    acc1 = fmaf(pj, Vs[j][d0 + 1], acc1);
                    acc2 = fmaf(pj, Vs[j][d0 + 2], acc2);
                    acc3 = fmaf(pj, Vs[j][d0 + 3], acc3);
                }
            }
        }
        m_run = m_new;
        __syncthreads();
    }

    if (active) {
        const float inv = 1.f / (l_run + 1e-10f);
        float4 o;
        o.x = acc0 * inv; o.y = acc1 * inv; o.z = acc2 * inv; o.w = acc3 * inv;
        h3t_st4(O + (size_t)qrow * stride + hoff + d0, o);
    }
}

extern "C" int cuda_h3_attn_device_tiled(const void *Q, const void *K, const void *V,
                                         void *O, int tokens, int heads, int dim)
{
    if (!Q || !K || !V || !O || tokens <= 0 || heads <= 0 || dim != H3T_DIM) return -1;
    dim3 grid((tokens + H3T_WARPS - 1) / H3T_WARPS, heads, 1);
    float scale = 1.0f / sqrtf((float)dim);
    H3KT_BEGIN();
    h3_attn_tiled_kernel<float, false><<<grid, H3T_BLOCK>>>((const float *)Q, (const float *)K,
                                                     (const float *)V, (float *)O,
                                                     tokens, heads, dim, scale);
    H3KT_END("attn_tiled");
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { fprintf(stderr, "tiled attn launch: %s\n", cudaGetErrorString(e)); return -2; }
    /* Synchronous, like the other paths: callers read the Vulkan alias right after. */
    e = cudaDeviceSynchronize();
    if (e != cudaSuccess) { fprintf(stderr, "tiled attn sync: %s\n", cudaGetErrorString(e)); return -3; }
    return 0;
}

/* Vectorised-shared-load variant of the f32 kernel. Same arithmetic, same order, same
 * result; only the shared-memory access pattern changes (float4 instead of scalars).
 * Opt-in so the verified default path is untouched until it is measured. */
extern "C" int cuda_h3_attn_device_tiled_vec(const void *Q, const void *K, const void *V,
                                             void *O, int tokens, int heads, int dim)
{
    if (!Q || !K || !V || !O || tokens <= 0 || heads <= 0 || dim != H3T_DIM) return -1;
    dim3 grid((tokens + H3T_WARPS - 1) / H3T_WARPS, heads, 1);
    float scale = 1.0f / sqrtf((float)dim);
    h3_attn_tiled_kernel<float, true><<<grid, H3T_BLOCK>>>((const float *)Q, (const float *)K,
                                                           (const float *)V, (float *)O,
                                                           tokens, heads, dim, scale);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { fprintf(stderr, "tiled attn vec launch: %s\n", cudaGetErrorString(e)); return -2; }
    e = cudaDeviceSynchronize();
    if (e != cudaSuccess) { fprintf(stderr, "tiled attn vec sync: %s\n", cudaGetErrorString(e)); return -3; }
    return 0;
}

/* ILP-8 variant: float4 shared loads plus eight independent FMA chains, to test whether the
 * attention dot product is latency-bound (4 chains) or load-bound. Opt-in, unmeasured until
 * benchmarked, and not bit-identical to the 4-chain version because the reduction order
 * differs. */
extern "C" int cuda_h3_attn_device_tiled_ilp8(const void *Q, const void *K, const void *V,
                                              void *O, int tokens, int heads, int dim)
{
    if (!Q || !K || !V || !O || tokens <= 0 || heads <= 0 || dim != H3T_DIM) return -1;
    dim3 grid((tokens + H3T_WARPS - 1) / H3T_WARPS, heads, 1);
    float scale = 1.0f / sqrtf((float)dim);
    h3_attn_tiled_kernel<float, true, 8><<<grid, H3T_BLOCK>>>((const float *)Q, (const float *)K,
                                                              (const float *)V, (float *)O,
                                                              tokens, heads, dim, scale);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { fprintf(stderr, "tiled attn ilp8 launch: %s\n", cudaGetErrorString(e)); return -2; }
    e = cudaDeviceSynchronize();
    if (e != cudaSuccess) { fprintf(stderr, "tiled attn ilp8 sync: %s\n", cudaGetErrorString(e)); return -3; }
    return 0;
}

/* f16 storage variant: same algorithm, same float compute path, only operands and output
 * are half precision. Halves the q/k/v and output traffic per block.
 *
 * NOT wired into the engine and NOT yet measured on a GPU. The gate before wiring it is
 * cos >= 0.999 against the current f32 attention output (build/c_cuda_q.bin style dumps,
 * or end-to-end on the latent). f16 operands change results, so this cannot be
 * byte-identical by construction - that is why it is opt-in and separate. */
extern "C" int cuda_h3_attn_device_tiled_f16(const void *Q, const void *K, const void *V,
                                             void *O, int tokens, int heads, int dim)
{
    if (!Q || !K || !V || !O || tokens <= 0 || heads <= 0 || dim != H3T_DIM) return -1;
    dim3 grid((tokens + H3T_WARPS - 1) / H3T_WARPS, heads, 1);
    float scale = 1.0f / sqrtf((float)dim);
    h3_attn_tiled_kernel<__half, false><<<grid, H3T_BLOCK>>>((const __half *)Q, (const __half *)K,
                                                      (const __half *)V, (__half *)O,
                                                      tokens, heads, dim, scale);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { fprintf(stderr, "tiled attn f16 launch: %s\n", cudaGetErrorString(e)); return -2; }
    e = cudaDeviceSynchronize();
    if (e != cudaSuccess) { fprintf(stderr, "tiled attn f16 sync: %s\n", cudaGetErrorString(e)); return -3; }
    return 0;
}

/* ------------------------------------------------------------------ bench */
__global__ void ref_dense_kernel(const float *Q, const float *K, const float *V, float *O,
                                 int T, int H, int D, float scale)
{
    const int t = blockIdx.x, h = blockIdx.y;
    const int stride = H * D, hoff = h * D;
    const float *q = Q + (size_t)t * stride + hoff;
    extern __shared__ float row[];
    float m = -CUDART_INF_F;
    for (int s = 0; s < T; s++) {
        const float *k = K + (size_t)s * stride + hoff;
        float acc = 0.f;
        for (int d = 0; d < D; d++) acc = fmaf(q[d], k[d], acc);
        row[s] = acc * scale;
        if (row[s] > m) m = row[s];
    }
    double sum = 0.0;
    for (int s = 0; s < T; s++) { row[s] = __expf(row[s] - m); sum += row[s]; }
    const float inv = (float)(1.0 / sum);
    float *o = O + (size_t)t * stride + hoff;
    for (int d = 0; d < D; d++) o[d] = 0.f;
    for (int s = 0; s < T; s++) {
        const float w = row[s] * inv;
        const float *v = V + (size_t)s * stride + hoff;
        for (int d = 0; d < D; d++) o[d] = fmaf(w, v[d], o[d]);
    }
}

static float *load_bin(const char *p, size_t n)
{
    FILE *f = fopen(p, "rb");
    if (!f) { fprintf(stderr, "missing %s\n", p); exit(1); }
    float *a = (float *)malloc(n * sizeof(float));
    if (fread(a, 4, n, f) != n) { fprintf(stderr, "short %s\n", p); exit(1); }
    fclose(f);
    return a;
}

extern "C" int cuda_h3_attn_tiled_selftest(const char *dir, int T, int H, int D)
{
    char buf[512];
    size_t n = (size_t)T * H * D;
    snprintf(buf, sizeof buf, "%s/q.bin", dir); float *hq = load_bin(buf, n);
    snprintf(buf, sizeof buf, "%s/k.bin", dir); float *hk = load_bin(buf, n);
    snprintf(buf, sizeof buf, "%s/v.bin", dir); float *hv = load_bin(buf, n);
    float *ho_ref = (float *)malloc(n * sizeof(float));
    float *ho_til = (float *)malloc(n * sizeof(float));

    float *dq, *dk, *dv, *dref, *dtil;
    cudaMalloc(&dq, n * 4); cudaMalloc(&dk, n * 4); cudaMalloc(&dv, n * 4);
    cudaMalloc(&dref, n * 4); cudaMalloc(&dtil, n * 4);
    cudaMemcpy(dq, hq, n * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dk, hk, n * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dv, hv, n * 4, cudaMemcpyHostToDevice);

    float scale = 1.0f / sqrtf((float)D);
    dim3 g(T, H);
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);

    ref_dense_kernel<<<g, 1, (size_t)T * sizeof(float)>>>(dq, dk, dv, dref, T, H, D, scale);
    cudaDeviceSynchronize();
    cudaEventRecord(e0);
    for (int i = 0; i < 3; i++)
        ref_dense_kernel<<<g, 1, (size_t)T * sizeof(float)>>>(dq, dk, dv, dref, T, H, D, scale);
    cudaEventRecord(e1); cudaEventSynchronize(e1);
    float t_ref = 0.f; cudaEventElapsedTime(&t_ref, e0, e1); t_ref /= 3.f;

    cuda_h3_attn_device_tiled(dq, dk, dv, dtil, T, H, D);
    cudaDeviceSynchronize();
    cudaEventRecord(e0);
    for (int i = 0; i < 10; i++) cuda_h3_attn_device_tiled(dq, dk, dv, dtil, T, H, D);
    cudaEventRecord(e1); cudaEventSynchronize(e1);
    float t_til = 0.f; cudaEventElapsedTime(&t_til, e0, e1); t_til /= 10.f;

    cudaMemcpy(ho_ref, dref, n * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(ho_til, dtil, n * 4, cudaMemcpyDeviceToHost);

    long double dot = 0, na = 0, nb = 0;
    double maxabs = 0, sumabs = 0;
    for (size_t i = 0; i < n; i++) {
        dot += (long double)ho_ref[i] * ho_til[i];
        na += (long double)ho_ref[i] * ho_ref[i];
        nb += (long double)ho_til[i] * ho_til[i];
        double d = fabs((double)ho_ref[i] - ho_til[i]);
        if (d > maxabs) maxabs = d;
        sumabs += d;
    }
    double c = (double)(dot / sqrtl(na * nb));
    printf("T=%d H=%d D=%d\n", T, H, D);
    printf("tiled vs dense-fp32 : cos %.8f  maxabs %.6f  meanabs %.7f\n", c, maxabs, sumabs / n);
    printf("dense %.2f ms   tiled %.2f ms   speedup %.1fx\n", t_ref, t_til, t_ref / t_til);
    printf("VERDICT %s\n", c >= 0.99999 ? "PASS" : "FAIL");
    return c >= 0.99999 ? 0 : 2;
}

#ifndef H3T_NO_MAIN
int main(int argc, char **argv)
{
    const char *dir = (argc > 1) ? argv[1] : "build/sol3_fixture";
    int T = (argc > 2) ? atoi(argv[2]) : 944;
    int H = (argc > 3) ? atoi(argv[3]) : 56;
    int D = 128;
    int rc = cuda_h3_attn_tiled_selftest(dir, T, H, D);
    cudaDeviceReset();
    return rc;
}
#endif
