// test_gemm_layout.cu — unit test the row-major -> cuBLAS column-major convention.
// A (2x4) row-major, B (3x4) row-major, want C(i,j) = sum_k A[i][k]*B[j][k].
#include <cstdio>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#define M 2
#define N 3
#define K 4
int main() {
    float hA[M*K] = { 1, 2, 3, 4,
                      5, 6, 7, 8 };
    float hB[N*K] = { 1, 0, 0, 0,
                      0, 1, 0, 0,
                      1, 1, 1, 1 };
    double exp_[M*N];
    for (int i = 0; i < M; i++) for (int j = 0; j < N; j++) {
        double s = 0; for (int k = 0; k < K; k++) s += (double)hA[i*K+k] * hB[j*K+k];
        exp_[i*N+j] = s;
    }
    printf("expected C (row-major MxN):\n");
    for (int i = 0; i < M; i++) { for (int j = 0; j < N; j++) printf(" %8.2f", exp_[i*N+j]); printf("\n"); }

    float *dA, *dB, *dC;
    cudaMalloc(&dA, M*K*4); cudaMalloc(&dB, N*K*4); cudaMalloc(&dC, M*N*4);
    cudaMemcpy(dA, hA, M*K*4, cudaMemcpyHostToDevice);
    cudaMemcpy(dB, hB, N*K*4, cudaMemcpyHostToDevice);
    cublasHandle_t h; cublasCreate(&h);
    float one = 1.f, zero = 0.f;
    // variant A: op=T,op=T  m=N n=M k=K  lda=K ldb=K ldc=N
    cublasStatus_t s = cublasSgemm(h, CUBLAS_OP_T, CUBLAS_OP_T, N, M, K, &one, dB, K, dA, K, &zero, dC, N);
    cudaDeviceSynchronize();
    float r[M*N]; cudaMemcpy(r, dC, M*N*4, cudaMemcpyDeviceToHost);
    printf("variant T,T (lda=K,ldb=K): status=%d  C_cm(j + i*N) =>\n", (int)s);
    for (int i = 0; i < M; i++) { for (int j = 0; j < N; j++) printf(" %8.2f", r[j + i*N]); printf("\n"); }

    // variant B: op=N,op=T with lda=N ldb=M (the first attempt)
    s = cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_T, N, M, K, &one, dB, N, dA, M, &zero, dC, N);
    cudaDeviceSynchronize();
    cudaMemcpy(r, dC, M*N*4, cudaMemcpyDeviceToHost);
    printf("variant N,T (lda=N,ldb=M): status=%d  C_cm(j + i*N) =>\n", (int)s);
    for (int i = 0; i < M; i++) { for (int j = 0; j < N; j++) printf(" %8.2f", r[j + i*N]); printf("\n"); }
    // variant C: op=N,op=N with lda=N ldb=K (row-major buffer viewed as column-major)
    s = cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &one, dB, N, dA, M, &zero, dC, N);
    cudaDeviceSynchronize();
    cudaMemcpy(r, dC, M*N*4, cudaMemcpyDeviceToHost);
    printf("variant N,N (lda=N,ldb=M): status=%d  C_cm(j + i*N) =>\n", (int)s);
    for (int i = 0; i < M; i++) { for (int j = 0; j < N; j++) printf(" %8.2f", r[j + i*N]); printf("\n"); }

    // variant D: op=N,op=N with lda=N ldb=K
    s = cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &one, dB, N, dA, K, &zero, dC, N);
    cudaDeviceSynchronize();
    cudaMemcpy(r, dC, M*N*4, cudaMemcpyDeviceToHost);
    printf("variant N,N (lda=N,ldb=K): status=%d  C_cm(j + i*N) =>\n", (int)s);
    for (int i = 0; i < M; i++) { for (int j = 0; j < N; j++) printf(" %8.2f", r[j + i*N]); printf("\n"); }
    // variant E: op=T,op=N with lda=K ldb=K -- the canonical row-major A@B^T recipe
    s = cublasSgemm(h, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &one, dB, K, dA, K, &zero, dC, N);
    cudaDeviceSynchronize();
    cudaMemcpy(r, dC, M*N*4, cudaMemcpyDeviceToHost);
    printf("variant T,N (lda=K,ldb=K): status=%d  C_cm(j + i*N) =>\n", (int)s);
    for (int i = 0; i < M; i++) { for (int j = 0; j < N; j++) printf(" %8.2f", r[j + i*N]); printf("\n"); }
    return 0;
}
