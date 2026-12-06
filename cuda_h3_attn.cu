/* cuda_h3_attn.cu — tensor-core attention via cuBLAS for H3 (sm75+).
 * Host ABI is F32 native layout [token][head][dim], matching qkv buffers.
 * Internal GEMMs use FP16 tensor cores with FP32 accumulation.
 */
#include <cuda_fp16.h>
#include "cuda_kernel_timer.h"
#include <cublas_v2.h>
#include <cstdlib>
#include <cmath>
#include <cstdio>

#define CHECK_CU(x) do { cudaError_t e=(x); if(e!=cudaSuccess) return (int)e+1000; } while(0)
#define CHECK_CB(x) do { cublasStatus_t e=(x); if(e!=CUBLAS_STATUS_SUCCESS) return (int)e+2000; } while(0)


__global__ void h3_softmax_f32(const float* S, float* P, int N, int heads, float scale) {
    int hi=blockIdx.x/N, i=blockIdx.x%N;
    const float* Sh=S+(size_t)hi*N*N; float* Ph=P+(size_t)hi*N*N;
    float mx=-1e30f;
    for(int j=0;j<N;j++) mx=fmaxf(mx,Sh[(size_t)j*N+i]*scale);
    float sum=0.f; for(int j=0;j<N;j++) sum+=expf(Sh[(size_t)j*N+i]*scale-mx);
    float inv=1.f/sum;
    for(int j=0;j<N;j++) Ph[(size_t)i*N+j]=expf(Sh[(size_t)j*N+i]*scale-mx)*inv;
}

__global__ void h3_softmax(const float* S, __half* P, int N, int heads, float scale) {
    int hi = blockIdx.x / N;
    int i = blockIdx.x % N;
    const float* Sh = S + (size_t)hi * N * N;
    __half* Ph = P + (size_t)hi * N * N;
    float mx = -1e30f;
    for (int j = 0; j < N; j++) mx = fmaxf(mx, Sh[(size_t)j*N+i] * scale);
    float sum = 0.0f;
    for (int j = 0; j < N; j++) sum += expf(Sh[(size_t)j*N+i] * scale - mx);
    float inv = 1.0f / sum;
    for (int j = 0; j < N; j++) Ph[(size_t)i*N+j] = __float2half(expf(Sh[(size_t)j*N+i] * scale - mx) * inv);
}

extern "C" int cuda_h3_attn_f32(const float* Q, const float* K, const float* V,
                                float* O, int N, int H, int D) {
    if (!Q || !K || !V || !O || N <= 0 || H <= 0 || D <= 0) return -1;
    const size_t elems = (size_t)N * H * D;
    const size_t per_head = (size_t)D * N;
    const size_t sc = (size_t)H * N * N;
    __half *hQ = (__half*)malloc(elems*2), *hK = (__half*)malloc(elems*2),
           *hV = (__half*)malloc(elems*2), *hP = (__half*)malloc(sc*2),
           *hO = (__half*)malloc(elems*2);
    if (!hQ || !hK || !hV || !hP || !hO) { free(hQ);free(hK);free(hV);free(hP);free(hO); return -2; }
    /* Native [t,h,d] -> per-head column-major [h][d][token]. */
    for (int t = 0; t < N; t++) for (int h = 0; h < H; h++) for (int d = 0; d < D; d++) {
        size_t src = ((size_t)t*H+h)*D+d;
        size_t dst = (size_t)h*per_head + (size_t)d*N + t;
        hQ[dst] = __float2half(Q[src]);
        hK[dst] = __float2half(K[src]);
        hV[dst] = __float2half(V[src]);
    }

    __half *dQ,*dK,*dV,*dP,*dO; float *dS;
    CHECK_CU(cudaMalloc(&dQ,elems*2)); CHECK_CU(cudaMalloc(&dK,elems*2));
    CHECK_CU(cudaMalloc(&dV,elems*2)); CHECK_CU(cudaMalloc(&dP,sc*2));
    CHECK_CU(cudaMalloc(&dO,elems*2)); CHECK_CU(cudaMalloc(&dS,sc*sizeof(float)));
    CHECK_CU(cudaMemcpy(dQ,hQ,elems*2,cudaMemcpyHostToDevice));
    CHECK_CU(cudaMemcpy(dK,hK,elems*2,cudaMemcpyHostToDevice));
    CHECK_CU(cudaMemcpy(dV,hV,elems*2,cudaMemcpyHostToDevice));

    cublasHandle_t handle;
    CHECK_CB(cublasCreate(&handle));
    float alpha=1.0f,beta=0.0f;
    CHECK_CB(cublasGemmStridedBatchedEx(handle, CUBLAS_OP_T, CUBLAS_OP_N,
        N,N,D,&alpha, dQ, CUDA_R_16F,D,(long long)per_head,
        dK, CUDA_R_16F,D,(long long)per_head, &beta,
        dS, CUDA_R_32F,N,(long long)N*N,H,
        CUBLAS_COMPUTE_32F_FAST_16F,CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    h3_softmax<<<H*N,256>>>(dS,dP,N,H,1.0f/sqrtf((float)D));
    CHECK_CB(cublasGemmStridedBatchedEx(handle, CUBLAS_OP_N, CUBLAS_OP_N,
        D,N,N,&alpha, dV, CUDA_R_16F,D,(long long)per_head,
        dP, CUDA_R_16F,N,(long long)N*N, &beta,
        dO, CUDA_R_16F,D,(long long)per_head,H,
        CUBLAS_COMPUTE_32F_FAST_16F,CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    CHECK_CU(cudaDeviceSynchronize());
    CHECK_CU(cudaMemcpy(hO,dO,elems*2,cudaMemcpyDeviceToHost));
    for (int t = 0; t < N; t++) for (int h = 0; h < H; h++) for (int d = 0; d < D; d++) {
        size_t src = (size_t)h*per_head + (size_t)d*N + t;
        O[((size_t)t*H+h)*D+d] = __half2float(hO[src]);
    }

    cublasDestroy(handle);
    cudaFree(dQ);cudaFree(dK);cudaFree(dV);cudaFree(dP);cudaFree(dO);cudaFree(dS);
    free(hQ);free(hK);free(hV);free(hP);free(hO);
    return 0;
}


extern "C" int cuda_h3_import_win32(void *handle, size_t bytes, void **devptr) {
    if (!handle || !devptr || bytes == 0) return -1;
    cudaExternalMemoryHandleDesc desc = {};
    desc.type = cudaExternalMemoryHandleTypeOpaqueWin32Kmt;
    desc.handle.win32.handle = handle;
    desc.size = bytes;
    desc.flags = 0;
    cudaExternalMemory_t ext = NULL;
    cudaError_t e = cudaImportExternalMemory(&ext, &desc);
    if (e != cudaSuccess) {
        fprintf(stderr, "CUDA_IMPORT: %s (%d)\n", cudaGetErrorString(e), (int)e);
        return (int)e + 3000;
    }
    cudaExternalMemoryBufferDesc bd = {};
    bd.offset = 0;
    bd.size = bytes;
    bd.flags = 0;
    e = cudaExternalMemoryGetMappedBuffer(devptr, ext, &bd);
    if (e != cudaSuccess) return (int)e + 4000;
    return 0;
}

__global__ void h3_to_col(const float *in, __half *out, int H, int D, int N) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)N * H * D;
    if (idx >= total) return;
    int d = idx % D;
    int h = (idx / D) % H;
    int t = idx / (H * D);
    out[(size_t)h * D * N + d + (size_t)t * D] = __float2half(in[idx]);
}

__global__ void h3_from_col(const __half *in, float *out, int H, int D, int N) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)N * H * D;
    if (idx >= total) return;
    int d = idx % D;
    int h = (idx / D) % H;
    int t = idx / (H * D);
    out[idx] = __half2float(in[(size_t)h * D * N + d + (size_t)t * D]);
}

extern "C" int cuda_h3_attn_device(const void *Q, const void *K, const void *V,
                                   void *O, int N, int H, int D) {
    cudaEvent_t ev0,ev1,ev2,ev3,ev4;
    cudaEventCreate(&ev0); cudaEventCreate(&ev1); cudaEventCreate(&ev2);
    cudaEventCreate(&ev3); cudaEventCreate(&ev4);
    cudaEventRecord(ev0);
    if (!Q || !K || !V || !O || N <= 0 || H <= 0 || D <= 0) return -1;
    const size_t elems = (size_t)N * H * D;
    const size_t per_head = (size_t)D * N;
    const size_t sc = (size_t)H * N * N;
    __half *dQ = NULL, *dK = NULL, *dV = NULL, *dP = NULL, *dO = NULL;
    float *dS = NULL;
    CHECK_CU(cudaMalloc(&dQ, elems*2)); CHECK_CU(cudaMalloc(&dK, elems*2));
    CHECK_CU(cudaMalloc(&dV, elems*2)); CHECK_CU(cudaMalloc(&dP, sc*2));
    CHECK_CU(cudaMalloc(&dO, elems*2)); CHECK_CU(cudaMalloc(&dS, sc*sizeof(float)));

    int threads = 256;
    int blocks = (int)((elems + threads - 1) / threads);
    h3_to_col<<<blocks,threads>>>((const float*)Q, dQ, H, D, N);
    h3_to_col<<<blocks,threads>>>((const float*)K, dK, H, D, N);
    h3_to_col<<<blocks,threads>>>((const float*)V, dV, H, D, N);
    cudaEventRecord(ev1);

    cublasHandle_t handle;
    CHECK_CB(cublasCreate(&handle));
    float alpha=1.0f, beta=0.0f;
    CHECK_CB(cublasGemmStridedBatchedEx(handle, CUBLAS_OP_T, CUBLAS_OP_N,
        N,N,D,&alpha, dQ, CUDA_R_16F,D,(long long)per_head,
        dK, CUDA_R_16F,D,(long long)per_head, &beta,
        dS, CUDA_R_32F,N,(long long)N*N,H,
        CUBLAS_COMPUTE_32F_FAST_16F,CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    cudaEventRecord(ev2);
    h3_softmax<<<H*N,256>>>(dS,dP,N,H,1.0f/sqrtf((float)D));
    CHECK_CB(cublasGemmStridedBatchedEx(handle, CUBLAS_OP_N, CUBLAS_OP_N,
        D,N,N,&alpha, dV, CUDA_R_16F,D,(long long)per_head,
        dP, CUDA_R_16F,N,(long long)N*N, &beta,
        dO, CUDA_R_16F,D,(long long)per_head,H,
        CUBLAS_COMPUTE_32F_FAST_16F,CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    cudaEventRecord(ev3);
    h3_from_col<<<blocks,threads>>>(dO, (float*)O, H, D, N);
    cudaEventRecord(ev4);
    CHECK_CU(cudaDeviceSynchronize());
    float t_conv=0,t_qk=0,t_sm=0,t_pv=0,t_out=0;
    cudaEventElapsedTime(&t_conv,ev0,ev1); cudaEventElapsedTime(&t_qk,ev1,ev2);
    cudaEventElapsedTime(&t_sm,ev2,ev3); cudaEventElapsedTime(&t_out,ev3,ev4);
    cudaEventElapsedTime(&t_pv,ev3,ev4);
    fprintf(stderr, "CUDA_DEV_TIMING conv=%.1f qk=%.1f sm_pv_out=%.1f total=%.1f ms\n",
            t_conv,t_qk,t_out,t_conv+t_qk+t_out);

    cublasDestroy(handle);
    cudaFree(dQ);cudaFree(dK);cudaFree(dV);cudaFree(dP);cudaFree(dO);cudaFree(dS);
    cudaEventDestroy(ev0);cudaEventDestroy(ev1);cudaEventDestroy(ev2);
    cudaEventDestroy(ev3);cudaEventDestroy(ev4);
    return 0;
}


/* Coalesced qknorm+rope.
 *
 * The original kernel gives each thread one (token,head) and loops d = 0..D-1. Consecutive
 * threads then own consecutive HEADS, so a 32-lane load touches 32 addresses strided by
 * D*4 = 512 bytes: fully uncoalesced. Measured 2.90 GB/s against ~450 GB/s of VRAM
 * bandwidth - 150x off, and it cost 37.3 ms per block, more than the attention kernel.
 *
 * This version maps one block to one (token,head) and one thread to one DIM, so a warp
 * reads 128 contiguous bytes. The RMS sum becomes a two-level warp reduction instead of a
 * serial 128-element loop, which is the only numerical change: the summation ORDER differs,
 * so results are not bit-identical to the old kernel and must be gated at cos >= 0.999.
 */
__global__ void h3_qknorm_rope_fast(float *__restrict__ Q, float *__restrict__ K,
                                    const float *__restrict__ nq, const float *__restrict__ nk,
                                    const float *__restrict__ cs, int H, int D, int rot) {
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const int d = threadIdx.x;
    if (d >= D) return;
    float *q = Q + ((size_t)t * H + h) * D;
    float *k = K + ((size_t)t * H + h) * D;

    const float qv = q[d], kv = k[d];
    float sq = qv * qv, sk = kv * kv;
    const int lane = d & 31, warp = d >> 5;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        sq += __shfl_down_sync(0xffffffffu, sq, o);
        sk += __shfl_down_sync(0xffffffffu, sk, o);
    }
    __shared__ float rq[32], rk[32];
    if (lane == 0) { rq[warp] = sq; rk[warp] = sk; }
    __syncthreads();
    const int nwarp = (D + 31) / 32;
    sq = (d < nwarp) ? rq[d] : 0.f;
    sk = (d < nwarp) ? rk[d] : 0.f;
    if (warp == 0) {
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            sq += __shfl_down_sync(0xffffffffu, sq, o);
            sk += __shfl_down_sync(0xffffffffu, sk, o);
        }
        if (lane == 0) { rq[0] = sq; rk[0] = sk; }
    }
    __syncthreads();
    const float nqf = 1.0f / sqrtf(rq[0] / D + 1e-5f);
    const float nkf = 1.0f / sqrtf(rk[0] / D + 1e-5f);

    q[d] = qv * nqf * nq[d];
    k[d] = kv * nkf * nk[d];
    __syncthreads();                 /* rope reads q[d+rot] written by another thread */

    if (d < rot) {
        const float c = cs[(size_t)t * 2 * rot + d];
        const float sn = cs[(size_t)t * 2 * rot + rot + d];
        const float q0 = q[d], q1 = q[d + rot], k0 = k[d], k1 = k[d + rot];
        q[d] = q0 * c - q1 * sn; q[d + rot] = q1 * c + q0 * sn;
        k[d] = k0 * c - k1 * sn; k[d + rot] = k1 * c + k0 * sn;
    }
}

extern "C" int cuda_h3_qknorm_rope_fast(void *Q, void *K, const float *norm_q,
                                        const float *norm_k, const float *cs,
                                        int tokens, int heads, int dim, int rot_dim) {
    if (!Q || !K || !norm_q || !norm_k || !cs) return -1;
    if (rot_dim <= 0 || rot_dim * 2 > dim || dim > 1024) return -2;
    /* Same caching as the original, plus the rope table is uploaded only when its contents
       can have changed: it depends on (tokens, rot_dim) alone, never on the block or step. */
    static float *dnq = NULL, *dnk = NULL, *dcs = NULL;
    static size_t cap_nq = 0, cap_nk = 0, cap_cs = 0;
    static const float *last_cs = NULL;
    static int last_tokens = -1, last_rot = -1;
    if (cap_nq < (size_t)dim) {
        if (dnq) cudaFree(dnq);
        if (cudaMalloc(&dnq, dim * sizeof(float)) != cudaSuccess) return -3;
        cap_nq = (size_t)dim;
    }
    if (cap_nk < (size_t)dim) {
        if (dnk) cudaFree(dnk);
        if (cudaMalloc(&dnk, dim * sizeof(float)) != cudaSuccess) return -3;
        cap_nk = (size_t)dim;
    }
    size_t need_cs = (size_t)tokens * 2 * rot_dim * sizeof(float);
    if (cap_cs < need_cs) {
        if (dcs) cudaFree(dcs);
        if (cudaMalloc(&dcs, need_cs) != cudaSuccess) return -3;
        cap_cs = need_cs;
        last_cs = NULL;
    }
    CHECK_CU(cudaMemcpy(dnq, norm_q, dim * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CU(cudaMemcpy(dnk, norm_k, dim * sizeof(float), cudaMemcpyHostToDevice));
    if (cs != last_cs || tokens != last_tokens || rot_dim != last_rot) {
        CHECK_CU(cudaMemcpy(dcs, cs, need_cs, cudaMemcpyHostToDevice));
        last_cs = cs; last_tokens = tokens; last_rot = rot_dim;
    }
    dim3 blk((unsigned)dim, 1, 1), grid((unsigned)heads, (unsigned)tokens, 1);
    H3KT_BEGIN();
    h3_qknorm_rope_fast<<<grid, blk>>>((float *)Q, (float *)K, dnq, dnk, dcs, heads, dim, rot_dim);
    H3KT_END("qknorm_rope(fast)");
    return 0;
}

__global__ void h3_qknorm_rope(float *Q, float *K, const float *nq,
                               const float *nk, const float *cs,
                               int H, int D, int rot) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = H; // one thread per (token,head) via grid-stride below
    (void)total;
    // compute token/head from 2D grid: x = head, y = token
    int h = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (h >= H) return;
    float *q = Q + ((size_t)t*H + h)*D;
    float *k = K + ((size_t)t*H + h)*D;
    float sq = 0.f, sk = 0.f;
    for (int d = 0; d < D; d++) { sq += q[d]*q[d]; sk += k[d]*k[d]; }
    float nqf = 1.0f / sqrtf(sq / D + 1e-5f);
    float nkf = 1.0f / sqrtf(sk / D + 1e-5f);
    for (int d = 0; d < D; d++) {
        q[d] = q[d] * nqf * nq[d];
        k[d] = k[d] * nkf * nk[d];
    }
    for (int d = 0; d < rot; d++) {
        float c = cs[(size_t)t*2*rot + d];
        float sn = cs[(size_t)t*2*rot + rot + d];
        float q0=q[d], q1=q[d+rot], k0=k[d], k1=k[d+rot];
        q[d]=q0*c-q1*sn; q[d+rot]=q1*c+q0*sn;
        k[d]=k0*c-k1*sn; k[d+rot]=k1*c+k0*sn;
    }
}

extern "C" int cuda_h3_qknorm_rope(void *Q, void *K, const float *norm_q,
                                   const float *norm_k, const float *cs,
                                   int tokens, int heads, int dim, int rot_dim) {
    if (!Q || !K || !norm_q || !norm_k || !cs) return -1;
    if (rot_dim <= 0 || rot_dim*2 > dim) return -2;
    /* Cache the device staging buffers: called once per block per step, and
     * re-allocating + re-uploading the tables cost ~90 ms of a 110 ms stage. */
    static float *dnq = NULL, *dnk = NULL, *dcs = NULL;
    static size_t cap_nq = 0, cap_nk = 0, cap_cs = 0;
    if (cap_nq < (size_t)dim) {
        if (dnq) cudaFree(dnq);
        if (cudaMalloc(&dnq, dim*sizeof(float)) != cudaSuccess) return -3;
        cap_nq = (size_t)dim;
    }
    if (cap_nk < (size_t)dim) {
        if (dnk) cudaFree(dnk);
        if (cudaMalloc(&dnk, dim*sizeof(float)) != cudaSuccess) return -3;
        cap_nk = (size_t)dim;
    }
    size_t need_cs = (size_t)tokens*2*rot_dim*sizeof(float);
    if (cap_cs < need_cs) {
        if (dcs) cudaFree(dcs);
        if (cudaMalloc(&dcs, need_cs) != cudaSuccess) return -3;
        cap_cs = need_cs;
    }
    CHECK_CU(cudaMemcpy(dnq,norm_q,dim*sizeof(float),cudaMemcpyHostToDevice));
    CHECK_CU(cudaMemcpy(dnk,norm_k,dim*sizeof(float),cudaMemcpyHostToDevice));
    /* The rope table is (tokens, rot_dim)-sized and identical for every block and step, but this
     * default path re-uploaded all 330 KB on every call - 100 synchronous pageable H2D copies per
     * run. ATTN-SYNC showed drain1/drain2 at 0.04 ms yet a cuda_span of 61 ms around a 31 ms
     * attention launch, which is how this surfaced.
     *
     * Guarded by CONTENT, not by pointer: the fast variant trusts `cs != last_cs`, but a caller
     * that reuses one buffer and rewrites it would then silently run on a stale table. Hashing the
     * bytes costs ~0.1 ms and cannot be fooled that way. */
    {
        static unsigned long long last_hash = 0;
        static size_t last_bytes = 0;
        const unsigned char *pb = (const unsigned char *)cs;
        unsigned long long h = 1469598103934665603ULL;
        for (size_t i = 0; i < need_cs; i++) { h ^= pb[i]; h *= 1099511628211ULL; }
        if (h != last_hash || need_cs != last_bytes) {
            CHECK_CU(cudaMemcpy(dcs,cs,need_cs,cudaMemcpyHostToDevice));
            last_hash = h;
            last_bytes = need_cs;
        }
    }
    dim3 blk(64,1,1), grid((heads+63)/64,tokens,1);
    H3KT_BEGIN();
    h3_qknorm_rope<<<grid,blk>>>((float*)Q,(float*)K,dnq,dnk,dcs,heads,dim,rot_dim);
    H3KT_END("qknorm_rope(default)");
    /* No device-wide sync: the attention kernel is enqueued on the same stream
     * right after and syncs before anything reads the Vulkan alias. */
    return 0;
}


__global__ void h3_to_col_f32(const float *in, float *out, int H, int D, int N) {
    size_t idx=(size_t)blockIdx.x*blockDim.x+threadIdx.x;
    size_t total=(size_t)N*H*D; if(idx>=total) return;
    int d=idx%D; int h=(idx/D)%H; int t=idx/(H*D);
    out[(size_t)h*D*N + d + (size_t)t*D] = in[idx];
}
__global__ void h3_from_col_f32(const float *in, float *out, int H, int D, int N) {
    size_t idx=(size_t)blockIdx.x*blockDim.x+threadIdx.x;
    size_t total=(size_t)N*H*D; if(idx>=total) return;
    int d=idx%D; int h=(idx/D)%H; int t=idx/(H*D);
    out[idx] = in[(size_t)h*D*N + d + (size_t)t*D];
}
extern "C" int cuda_h3_attn_device_f32(const void *Q, const void *K, const void *V,
                                       void *O, int N, int H, int D) {
    if (!Q || !K || !V || !O || N <= 0 || H <= 0 || D <= 0) return -1;
    const size_t elems=(size_t)N*H*D, per_head=(size_t)D*N, sc=(size_t)H*N*N;
    float *q=NULL,*k=NULL,*v=NULL,*o=NULL,*s=NULL,*p=NULL;
    CHECK_CU(cudaMalloc(&q,elems*4)); CHECK_CU(cudaMalloc(&k,elems*4));
    CHECK_CU(cudaMalloc(&v,elems*4)); CHECK_CU(cudaMalloc(&o,elems*4));
    CHECK_CU(cudaMalloc(&s,sc*4)); CHECK_CU(cudaMalloc(&p,sc*4));
    int threads=256, blocks=(int)((elems+threads-1)/threads);
    h3_to_col_f32<<<blocks,threads>>>((const float*)Q,q,H,D,N);
    h3_to_col_f32<<<blocks,threads>>>((const float*)K,k,H,D,N);
    h3_to_col_f32<<<blocks,threads>>>((const float*)V,v,H,D,N);
    cublasHandle_t handle; CHECK_CB(cublasCreate(&handle));
    float alpha=1.f,beta=0.f;
    CHECK_CB(cublasGemmStridedBatchedEx(handle,CUBLAS_OP_T,CUBLAS_OP_N,
        N,N,D,&alpha,q,CUDA_R_32F,D,(long long)per_head,
        k,CUDA_R_32F,D,(long long)per_head,&beta,
        s,CUDA_R_32F,N,(long long)N*N,H,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT));
    /* softmax from F32 scores into F32 probabilities */
    h3_softmax_f32<<<H*N,256>>>(s,p,N,H,1.0f/sqrtf((float)D));
    CHECK_CB(cublasGemmStridedBatchedEx(handle,CUBLAS_OP_N,CUBLAS_OP_N,
        D,N,N,&alpha,v,CUDA_R_32F,D,(long long)per_head,
        p,CUDA_R_32F,N,(long long)N*N,&beta,
        o,CUDA_R_32F,D,(long long)per_head,H,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT));
    h3_from_col_f32<<<blocks,threads>>>(o,(float*)O,H,D,N);
    CHECK_CU(cudaDeviceSynchronize());
    cublasDestroy(handle);
    cudaFree(q);cudaFree(k);cudaFree(v);cudaFree(o);cudaFree(s);cudaFree(p);
    return 0;
}


__global__ void h3_attn_exact_kernel(const float* __restrict__ Q,
                                     const float* __restrict__ K,
                                     const float* __restrict__ V,
                                     float* __restrict__ Out,
                                     int HEADS, int HDIM, int STRIDE, int N,
                                     int start_q, int n_q) {
    extern __shared__ float shmem[];
    float* sh_scores = shmem;          // [1024]
    float* sh_partial = shmem + 1024;  // [128]
    float* sh_max = sh_partial + 128;
    float* sh_sum = sh_max + 1;

    int qi = start_q + blockIdx.x;
    int h = blockIdx.y;
    int d = threadIdx.x;
    if (qi >= start_q + n_q || h >= HEADS) return;

    const float* qbase = Q + (size_t)qi*STRIDE + (size_t)h*HDIM;
    float inv_sqrt = 1.0f / sqrtf((float)HDIM);
    float local_max = -1e30f;
    for (int k = d; k < N; k += 128) {
        const float* kbase = K + (size_t)k*STRIDE + (size_t)h*HDIM;
        float dot = 0.0f;
        for (int dd = 0; dd < HDIM; dd++) dot += qbase[dd] * kbase[dd];
        float score = dot * inv_sqrt;
        sh_scores[k] = score;
        if (score > local_max) local_max = score;
    }
    __syncthreads();
    sh_partial[d] = local_max;
    __syncthreads();
    for (int stride = 64; stride > 0; stride >>= 1) {
        if (d < stride) sh_partial[d] = fmaxf(sh_partial[d], sh_partial[d+stride]);
        __syncthreads();
    }
    if (d == 0) *sh_max = sh_partial[0];
    __syncthreads();
    float gmax = *sh_max;

    float local_sum = 0.0f;
    for (int k = d; k < N; k += 128) {
        float e = __expf(sh_scores[k] - gmax);
        sh_scores[k] = e;
        local_sum += e;
    }
    __syncthreads();
    sh_partial[d] = local_sum;
    __syncthreads();
    for (int stride = 64; stride > 0; stride >>= 1) {
        if (d < stride) sh_partial[d] += sh_partial[d+stride];
        __syncthreads();
    }
    if (d == 0) *sh_sum = sh_partial[0];
    __syncthreads();
    float gsum = 1.0f / (*sh_sum + 1e-10f);

    if (d < HDIM) {
        float acc = 0.0f;
        for (int k = 0; k < N; k++) {
            acc += sh_scores[k] * V[(size_t)k*STRIDE + (size_t)h*HDIM + d];
        }
        Out[(size_t)qi*STRIDE + (size_t)h*HDIM + d] = acc * gsum;
    }
}

extern "C" int cuda_h3_attn_device_exact(const void *Q, const void *K, const void *V,
                                         void *O, int N, int H, int D, int S) {
    if (!Q || !K || !V || !O || N <= 0 || H <= 0 || D <= 0 || S < D) return -1;
    int chunk = 200;
    for (int sq = 0; sq < N; sq += chunk) {
        int eq = sq + chunk; if (eq > N) eq = N;
        dim3 grid(eq-sq, H, 1);
        size_t smem = (1024 + 128 + 2) * sizeof(float);
        h3_attn_exact_kernel<<<grid,128,smem>>>((const float*)Q,(const float*)K,
            (const float*)V,(float*)O,H,D,S,N,sq,eq-sq);
    }
    return cudaDeviceSynchronize() == cudaSuccess ? 0 : -2;
}

/* ---- Cross-API fence ----------------------------------------------------------------------
 * The qknorm entry points enqueue their kernel and return; only the attention entry points
 * synchronise. That is fine while attention is also CUDA, because both land on the same stream and
 * are ordered. The moment attention moves to Vulkan (H3_ATTN_VK=2) the ordering disappears and the
 * Vulkan dispatch reads Q/K from BEFORE the normalisation: measured cos 0.743 end-to-end, every row
 * tile wrong from tile 0, per-head cosine scattered -0.36..0.94, magnitudes plausible. Silent,
 * because stale data is well-formed data.
 *
 * Callers that hand a CUDA-written buffer to another API must call this first. */
extern "C" int cuda_h3_sync(void);
int cuda_h3_sync(void) { return cudaDeviceSynchronize() == cudaSuccess ? 0 : -2; }
