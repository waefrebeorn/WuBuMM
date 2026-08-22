/* test_gpu.c — Test the GPU dispatch layer. */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "wubumm_gpu.h"

int main() {
    printf("=== WuBuMM GPU Layer Test ===\n\n");
    
    wubumm_gpu_t *g = wubumm_gpu_create();
    if (!g) { printf("FAIL: create\n"); return 1; }
    
    if (!wubumm_gpu_available(g)) {
        printf("No GPU available, skipping tests\n");
        wubumm_gpu_destroy(g);
        return 0;
    }
    
    /* Test GEMV */
    printf("[1] GEMV test (256x256)...\n");
    {
        int M = 256, K = 256;
        float W[M*K], x[K], y[M], y_ref[M];
        for (int i = 0; i < M*K; i++) W[i] = (float)(i % 7) * 0.01f;
        for (int i = 0; i < K; i++) x[i] = (float)(i % 5) * 0.1f;
        
        /* CPU reference */
        for (int m = 0; m < M; m++) {
            float s = 0;
            for (int k = 0; k < K; k++) s += W[m*K+k] * x[k];
            y_ref[m] = s;
        }
        
        wubumm_gpu_gemv(g, W, x, y, M, K);
        
        double maxdiff = 0;
        for (int i = 0; i < M; i++) {
            double d = fabs(y[i] - y_ref[i]);
            if (d > maxdiff) maxdiff = d;
        }
        printf("    Max diff: %e\n", maxdiff);
        printf("    %s\n", maxdiff < 0.01 ? "PASS" : "FAIL");
    }
    
    /* Test GEMM */
    printf("[2] GEMM test (64x128x64)...\n");
    {
        int M = 64, N = 128, K = 64;
        float A[M*N], B[N*K], C[M*K], C_ref[M*K];
        for (int i = 0; i < M*N; i++) A[i] = (float)(i % 7) * 0.01f;
        for (int i = 0; i < N*K; i++) B[i] = (float)(i % 5) * 0.01f;
        
        for (int m = 0; m < M; m++)
            for (int k = 0; k < K; k++) {
                double s = 0;
                for (int n = 0; n < N; n++) s += A[m*N+n] * B[n*K+k];
                C_ref[m*K+k] = (float)s;
            }
        
        wubumm_gpu_gemm(g, A, B, C, M, N, K);
        
        double maxdiff = 0;
        for (int i = 0; i < M*K; i++) {
            double d = fabs(C[i] - C_ref[i]);
            if (d > maxdiff) maxdiff = d;
        }
        printf("    Max diff: %e\n", maxdiff);
        printf("    %s\n", maxdiff < 0.01 ? "PASS" : "FAIL");
    }
    
    /* Test Attention */
    printf("[3] Attention test (16 tokens, 4 heads, 32 dim)...\n");
    {
        int len = 16, heads = 4, hd = 32;
        int total = heads * hd;
        float Q[len*total], K[len*total], V[len*total], O[len*total], O_ref[len*total];
        
        for (int i = 0; i < len*total; i++) {
            Q[i] = (float)(i % 10) * 0.01f;
            K[i] = (float)(i % 7) * 0.01f;
            V[i] = (float)(i % 5) * 0.01f;
        }
        
        /* CPU reference */
        float scale = 1.0f / sqrtf((float)hd);
        for (int h = 0; h < heads; h++) {
            for (int t = 0; t < len; t++) {
                /* Compute scores */
                float scores[64];
                float mx = -1e30f;
                for (int s = 0; s < len; s++) {
                    float dot = 0;
                    for (int d = 0; d < hd; d++)
                        dot += Q[t*total + h*hd + d] * K[s*total + h*hd + d];
                    scores[s] = dot * scale;
                    if (scores[s] > mx) mx = scores[s];
                }
                /* Softmax */
                float sum = 0;
                for (int s = 0; s < len; s++) {
                    scores[s] = expf(scores[s] - mx);
                    sum += scores[s];
                }
                float inv = 1.0f / sum;
                /* Weighted sum of V */
                for (int d = 0; d < hd; d++) {
                    float s = 0;
                    for (int tt = 0; tt < len; tt++)
                        s += scores[tt] * inv * V[tt*total + h*hd + d];
                    O_ref[t*total + h*hd + d] = s;
                }
            }
        }
        
        wubumm_gpu_attention(g, Q, K, V, O, len, heads, hd);
        
        double maxdiff = 0;
        for (int i = 0; i < len*total; i++) {
            double d = fabs(O[i] - O_ref[i]);
            if (d > maxdiff) maxdiff = d;
        }
        printf("    Max diff: %e\n", maxdiff);
        printf("    %s\n", maxdiff < 0.01 ? "PASS" : "FAIL");
    }
    
    printf("\n=== GPU LAYER TESTS COMPLETE ===\n");
    wubumm_gpu_destroy(g);
    return 0;
}
