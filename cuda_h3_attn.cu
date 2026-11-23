/* cuda_h3_attn.cu — tensor-core attention via cuBLAS for H3 (sm75+).
 * Host ABI is F32 native layout [token][head][dim], matching qkv buffers.
 * Internal GEMMs use FP16 tensor cores with FP32 accumulation.
 */
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include <cstdlib>
#include <cmath>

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
