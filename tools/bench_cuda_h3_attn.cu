// Benchmark tensor-core H3 attention via cuBLAS strided-batched GEMMs.
// Shape: N=800 tokens, HEADS=56, D=128. Timing only on this machine.
#include <cstdio>
#include <cstdlib>
#include <cuda_fp16.h>
#include <cublas_v2.h>

#ifndef BN
#define BN 800
#endif
#ifndef BH
#define BH 56
#endif
#ifndef BD
#define BD 128
#endif
#define CHECK(x) do { auto e=(x); if(e!=cudaSuccess){printf("CUDA ERR %s %d\n",cudaGetErrorString(e),__LINE__);exit(1);} } while(0)
#define CBCHECK(x) do { auto e=(x); if(e!=CUBLAS_STATUS_SUCCESS){printf("CUBLAS ERR %d line %d\n",(int)e,__LINE__);exit(1);} } while(0)

__global__ void softmax_kernel(const float* S, __half* P, int N, float scale) {
    int hi = blockIdx.x / N;
    int i = blockIdx.x % N;
    const float* Sh = S + (size_t)hi * N * N;
    __half* Ph = P + (size_t)hi * N * N;
    // simple two-pass (timing benchmark; no warp-specialization)
    float mx = -1e30f;
    for (int j = 0; j < N; j++) mx = fmaxf(mx, Sh[(size_t)j*N+i] * scale);
    float sum = 0.0f;
    for (int j = 0; j < N; j++) sum += expf(Sh[(size_t)j*N+i] * scale - mx);
    float inv = 1.0f / sum;
    for (int j = 0; j < N; j++) Ph[(size_t)i*N+j] = __float2half(expf(Sh[(size_t)j*N+i] * scale - mx) * inv);
}

__global__ void naive_attn(const __half* Q, const __half* K, const __half* V,
                           __half* O, int N, int H, int D, float scale) {
    int tok = blockIdx.x, h = blockIdx.y;
    int d = threadIdx.x;
    if (d >= D) return;
    const size_t hbase = (size_t)h * D * N;
    float q = __half2float(Q[hbase + d + (size_t)tok * D]);
    float mx = -1e30f;
    for (int j = 0; j < N; j++) {
        float dot = 0.0f;
        for (int k = 0; k < D; k++)
            dot += q * __half2float(K[hbase + k + (size_t)j * D]);
        mx = fmaxf(mx, dot * scale);
    }
    float num = 0.0f, den = 0.0f;
    for (int j = 0; j < N; j++) {
        float dot = 0.0f;
        for (int k = 0; k < D; k++)
            dot += q * __half2float(K[hbase + k + (size_t)j * D]);
        float e = expf(dot * scale - mx);
        num += e * __half2float(V[hbase + d + (size_t)j * D]);
        den += e;
    }
    O[hbase + d + (size_t)tok * D] = __float2half(num / (den + 1e-10f));
}

int main() {
    const int N = BN, H = BH, D = BD;
    size_t qkv = (size_t)H * D * N;
    size_t scores = (size_t)H * N * N;
    __half *hQ = (__half*)malloc(qkv*2), *hK = (__half*)malloc(qkv*2), *hV = (__half*)malloc(qkv*2);
    for (int h=0;h<H;h++) for (int d=0;d<D;d++) for (int i=0;i<N;i++) {
        __half v = __float2half((rand()/(float)RAND_MAX)-0.5f);
        hQ[(size_t)h*D*N + d + (size_t)i*D] = v;
        hK[(size_t)h*D*N + d + (size_t)i*D] = v;
        hV[(size_t)h*D*N + d + (size_t)i*D] = v;
    }
    __half *dQ,*dK,*dV,*dP,*dO,*dNaive; float *dS;
    CHECK(cudaMalloc(&dQ,qkv*2)); CHECK(cudaMalloc(&dK,qkv*2)); CHECK(cudaMalloc(&dV,qkv*2));
    CHECK(cudaMalloc(&dS,scores*sizeof(float))); CHECK(cudaMalloc(&dP,scores*2)); CHECK(cudaMalloc(&dO,qkv*2));
    CHECK(cudaMalloc(&dNaive,qkv*2));
    CHECK(cudaMemcpy(dQ,hQ,qkv*2,cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(dK,hK,qkv*2,cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(dV,hV,qkv*2,cudaMemcpyHostToDevice));

    cublasHandle_t h; CBCHECK(cublasCreate(&h));
    float alpha=1.0f, beta=0.0f;
    cudaEvent_t t0,t1; CHECK(cudaEventCreate(&t0)); CHECK(cudaEventCreate(&t1));
    CHECK(cudaEventRecord(t0));
    // S[h] = Q[h]^T * K[h], column-major: m=N,n=N,k=D
    CBCHECK(cublasGemmStridedBatchedEx(h, CUBLAS_OP_T, CUBLAS_OP_N,
        N, N, D, &alpha,
        dQ, CUDA_R_16F, D, (long long)D*N,
        dK, CUDA_R_16F, D, (long long)D*N,
        &beta, dS, CUDA_R_32F, N, (long long)N*N, H,
        CUBLAS_COMPUTE_32F_FAST_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    softmax_kernel<<<H*N,256>>>(dS,dP,N,1.0f/sqrtf((float)D));
    // O[h] = V[h] * P[h]^T, column-major: m=D,n=N,k=N
    CBCHECK(cublasGemmStridedBatchedEx(h, CUBLAS_OP_N, CUBLAS_OP_N,
        D, N, N, &alpha,
        dV, CUDA_R_16F, D, (long long)D*N,
        dP, CUDA_R_16F, N, (long long)N*N,
        &beta, dO, CUDA_R_16F, D, (long long)D*N, H,
        CUBLAS_COMPUTE_32F_FAST_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    CHECK(cudaEventRecord(t1)); CHECK(cudaEventSynchronize(t1));
    float ms=0; CHECK(cudaEventElapsedTime(&ms,t0,t1));
    printf("CUDA_H3_ATTN_BENCH: %.2fms (dense Vulkan baseline ~3190ms)\n", ms);

    float *hS=(float*)malloc(scores*sizeof(float));
    CHECK(cudaMemcpy(hS,dS,scores*sizeof(float),cudaMemcpyDeviceToHost));
    for (int i = 0; i < 16 && scores > 16; i++) printf("  S[%d]=%.4f\n", i, hS[i]);
    {
        printf("  Expected S[i,j]:\n");
        for (int i = 0; i < (N < 8 ? N : 2); i++) {
            for (int j = 0; j < (N < 8 ? N : 2); j++) {
                float v=0; for(int d=0;d<D;d++) v += __half2float(hQ[d+i*D]) * __half2float(hK[d+j*D]);
                printf("    i=%d j=%d got=%.4f exp=%.4f\n", i,j,hS[j*N+i],v);
            }
        }
    }
    free(hS);
    naive_attn<<<dim3(N,H),128>>>(dQ,dK,dV,dNaive,N,H,D,1.0f/sqrtf((float)D));
    CHECK(cudaDeviceSynchronize());
    __half *hO=(__half*)malloc(qkv*2), *hN=(__half*)malloc(qkv*2);
    CHECK(cudaMemcpy(hO,dO,qkv*2,cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(hN,dNaive,qkv*2,cudaMemcpyDeviceToHost));
    double dot=0,na=0,nb=0; float maxd=0;
    for (size_t i=0;i<qkv;i++) {
        float a=__half2float(hO[i]), b=__half2float(hN[i]);
        dot+=a*b; na+=a*a; nb+=b*b; float d=fabsf(a-b); if(d>maxd) maxd=d;
    }
    printf("CUDA_H3_ATTN_ORACLE: cos=%.6f maxdiff=%.6f\n", dot/(sqrt(na*nb)), maxd);
    for (int i = 0; i < 8; i++) printf("  O[%d]=%.5f naive=%.5f\n", i, __half2float(hO[i]), __half2float(hN[i]));
    free(hO); free(hN);

    cublasDestroy(h);
    cudaFree(dQ);cudaFree(dK);cudaFree(dV);cudaFree(dS);cudaFree(dP);cudaFree(dO);cudaFree(dNaive);
    free(hQ);free(hK);free(hV);
    return 0;
}
