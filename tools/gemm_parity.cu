// gemm_parity.cu — does H3's qkv GEMM survive FP16 tensor cores?
// A = real RMSNorm output dumped from the engine (784 x 5376, F32)
// B = real blocks.0.attn.qkv_proj.weight from the ckpt (21504 x 5376, F16)
// ref: FP32 SGEMM (what the FP32 path computes)
// test: FP16 operands, FP32 accumulate (Turing tensor cores)
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>

#define M 784
#define N 21504
#define K 5376

#define CK(x) do{ cudaError_t e=(x); if(e!=cudaSuccess){printf("CUDA ERR %s @%d\n",cudaGetErrorString(e),__LINE__);exit(1);} }while(0)
#define CB(x) do{ cublasStatus_t s=(x); if(s!=CUBLAS_STATUS_SUCCESS){printf("CUBLAS ERR %d @%d\n",(int)s,__LINE__);exit(1);} }while(0)

static float* read_f32(const char* p, size_t n, const char* what) {
    FILE* f = fopen(p, "rb"); if (!f) { printf("cannot open %s\n", p); exit(1); }
    float* d = (float*)malloc(n * 4);
    if (fread(d, 4, n, f) != n) { printf("%s short read\n", what); exit(1); }
    fclose(f); return d;
}
static __half* read_f16(const char* p, size_t n) {
    FILE* f = fopen(p, "rb"); if (!f) { printf("cannot open %s\n", p); exit(1); }
    __half* d = (__half*)malloc(n * 2);
    if (fread(d, 2, n, f) != n) { printf("weights short read\n"); exit(1); }
    fclose(f); return d;
}

int main() {
    printf("GEMM parity: A(%d x %d, real RMSNorm out) x B(%d x %d, real ckpt weight)^T\n", M, K, N, K);
    float* hA = read_f32("C:/Users/eman5/WuBuMM/build/c_rmsnorm_output.bin", (size_t)M * K, "A");
    __half* hB16 = read_f16("qkv_w.f16", (size_t)N * K);
    float* hB = (float*)malloc((size_t)N * K * 4);
    for (size_t i = 0; i < (size_t)N * K; i++) hB[i] = __half2float(hB16[i]);

    float amax = 0, armssum = 0; __half amin_h = hB16[0], amax_h = hB16[0];
    for (size_t i = 0; i < (size_t)M * K; i++) { float v = fabsf(hA[i]); if (v > amax) amax = v; armssum += (double)hA[i] * hA[i]; }
    printf("activation: max|x|=%.4f rms=%.4f  (FP16 max is 65504)\n", amax, sqrt(armssum / ((double)M * K)));

    float *dA32, *dB32, *dC_ref, *dC_tc, *dC_cpu;
    __half *dA16, *dB16;
    CK(cudaMalloc(&dA32, (size_t)M * K * 4)); CK(cudaMalloc(&dB32, (size_t)N * K * 4));
    CK(cudaMalloc(&dA16, (size_t)M * K * 2)); CK(cudaMalloc(&dB16, (size_t)N * K * 2));
    CK(cudaMalloc(&dC_ref, (size_t)M * N * 4)); CK(cudaMalloc(&dC_tc, (size_t)M * N * 4));
    CK(cudaMalloc(&dC_cpu, (size_t)M * N * 4));
    CK(cudaMemcpy(dA32, hA, (size_t)M * K * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dB32, hB, (size_t)N * K * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dB16, hB16, (size_t)N * K * 2, cudaMemcpyHostToDevice));
    {   __half* hA16 = (__half*)malloc((size_t)M * K * 2);
        for (size_t i = 0; i < (size_t)M * K; i++) hA16[i] = __float2half(hA[i]);
        /* round-trip error of the activation cast, before any GEMM */
        double se = 0, smax = 0;
        for (size_t i = 0; i < (size_t)M * K; i++) { double d = fabs((double)hA[i] - (double)__half2float(hA16[i])); se += d * d; if (d > smax) smax = d; }
        printf("activation cast to FP16: rms err %.3e, max err %.3e\n", sqrt(se / ((double)M * K)), smax);
        CK(cudaMemcpy(dA16, hA16, (size_t)M * K * 2, cudaMemcpyHostToDevice));
        free(hA16);
    }

    cublasHandle_t h; CB(cublasCreate(&h));
    float one = 1.0f, zero = 0.0f;
    cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    // C_cm(N,M) = B(N,K) * A(M,K)^T
    CB(cublasSgemm(h, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &one, dB32, K, dA32, K, &zero, dC_ref, N));
    CK(cudaDeviceSynchronize());
    CB(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &one, dB16, CUDA_R_16F, K,
                    dA16, CUDA_R_16F, K, &zero, dC_tc, CUDA_R_32F, N,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    CK(cudaDeviceSynchronize());

    // timing: FP32 SIMT vs FP16 tensor core
    int it = 10;
    CK(cudaEventRecord(e0));
    for (int i = 0; i < it; i++) CB(cublasSgemm(h, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &one, dB32, K, dA32, K, &zero, dC_ref, N));
    CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
    float ms32 = 0; CK(cudaEventElapsedTime(&ms32, e0, e1));
    CK(cudaEventRecord(e0));
    for (int i = 0; i < it; i++) CB(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &one, dB16, CUDA_R_16F, K,
                    dA16, CUDA_R_16F, K, &zero, dC_tc, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
    float ms16 = 0; CK(cudaEventElapsedTime(&ms16, e0, e1));
    double fl = 2.0 * (double)M * N * K;
    printf("\nFP32 SGEMM : %7.2f ms  %6.2f TFLOPS\n", ms32 / it, fl * it / (ms32 * 1e-3) / 1e12);
    printf("FP16 tensor: %7.2f ms  %6.2f TFLOPS   (%.1fx faster)\n", ms16 / it, fl * it / (ms16 * 1e-3) / 1e12, ms32 / ms16);

    // pull both results back
    float* rref = (float*)malloc((size_t)M * N * 4);
    float* rtc  = (float*)malloc((size_t)M * N * 4);
    CK(cudaMemcpy(rref, dC_ref, (size_t)M * N * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(rtc,  dC_tc,  (size_t)M * N * 4, cudaMemcpyDeviceToHost));

    // ---- verify the reference ITSELF against a CPU double dot (layout guard) ----
    { FILE* f = fopen("C_ref.bin", "wb"); fwrite(rref, 4, (size_t)M * N, f); fclose(f); }
    int bad_layout = 0;
    for (int t = 0; t < 5; t++) {
        int i = (t * 157) % M, j = (t * 997) % N;
        double acc = 0.0;
        for (int k = 0; k < K; k++) acc += (double)hA[(size_t)i * K + k] * (double)hB[(size_t)j * K + k];
        double got1 = rref[(size_t)j + (size_t)i * N];   // hypothesis 1: col-major N x M
        double got2 = rref[(size_t)i + (size_t)j * M];   // hypothesis 2: row-major M x N
        double r1 = fabs(acc - got1) / (fabs(acc) + 1e-12);
        double r2 = fabs(acc - got2) / (fabs(acc) + 1e-12);
        printf("cpu-check (%d,%d): double=%.6e  idx[j+i*N]=%.6e (rel %.2e)  idx[i+j*M]=%.6e (rel %.2e)\n",
               i, j, acc, got1, r1, got2, r2);
        if (!(r1 < 1e-4) && !(r2 < 1e-4)) bad_layout++;
    }

    // ---- FP32 vs FP16 comparison, same layout ----
    double dot = 0, na = 0, nb = 0, se = 0, mx = 0, smax_rel = 0;
    for (size_t i = 0; i < (size_t)M * N; i++) {
        double a = rref[i], b = rtc[i];
        dot += a * b; na += a * a; nb += b * b;
        double d = fabs(a - b); se += d * d; if (d > mx) mx = d;
        double r = d / (fabs(a) + 1e-9); if (r > smax_rel) smax_rel = r;
    }
    double cos = dot / (sqrt(na) * sqrt(nb));
    printf("\n*** qkv GEMM, FP16 tensor cores vs FP32 reference ***\n");
    printf("cos        = %.9f   (gate: >= 0.999)\n", cos);
    printf("rms |diff| = %.6e\n", sqrt(se / ((double)M * N)));
    printf("max |diff| = %.6e\n", mx);
    printf("max rel    = %.6e\n", smax_rel);
    printf("VERDICT: %s%s\n", (cos >= 0.999 ? "PASS" : "FAIL"), bad_layout ? " (but reference layout unverified!)" : "");
    return 0;
}
