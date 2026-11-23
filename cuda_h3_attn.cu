/* cuda_h3_attn.cu — tensor-core attention via cuBLAS for H3 (sm75+).
 * Host ABI is F32 native layout [token][head][dim], matching qkv buffers.
 * Internal GEMMs use FP16 tensor cores with FP32 accumulation.
 */
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include <cstdlib>
#include <cmath>
#include <cstdio>

#define CHECK_CU(x) do { cudaError_t e=(x); if(e!=cudaSuccess) return (int)e+1000; } while(0)
#define CHECK_CB(x) do { cublasStatus_t e=(x); if(e!=CUBLAS_STATUS_SUCCESS) return (int)e+2000; } while(0)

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
    float *dnq=NULL,*dnk=NULL,*dcs=NULL;
    CHECK_CU(cudaMalloc(&dnq,dim*sizeof(float)));
    CHECK_CU(cudaMalloc(&dnk,dim*sizeof(float)));
    CHECK_CU(cudaMalloc(&dcs,(size_t)tokens*2*rot_dim*sizeof(float)));
    CHECK_CU(cudaMemcpy(dnq,norm_q,dim*sizeof(float),cudaMemcpyHostToDevice));
    CHECK_CU(cudaMemcpy(dnk,norm_k,dim*sizeof(float),cudaMemcpyHostToDevice));
    CHECK_CU(cudaMemcpy(dcs,cs,(size_t)tokens*2*rot_dim*sizeof(float),cudaMemcpyHostToDevice));
    dim3 blk(64,1,1), grid((heads+63)/64,tokens,1);
    h3_qknorm_rope<<<grid,blk>>>((float*)Q,(float*)K,dnq,dnk,dcs,heads,dim,rot_dim);
    CHECK_CU(cudaDeviceSynchronize());
    cudaFree(dnq);cudaFree(dnk);cudaFree(dcs);
    return 0;
}
