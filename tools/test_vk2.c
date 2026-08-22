/* test_vk2.c — comprehensive Vulkan shader test for WuBuMM.
 * Exercises ALL compute shaders via the wubumm_gpu abstraction layer.
 * Each test compares GPU output against a CPU reference.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include "wubumm_gpu.h"
#include "wubumm_vk2.h"

static int check(const float *gpu, const float *cpu, int n, const char *name, float tol){
    double maxdiff = 0, rmsdiff = 0;
    for (int i = 0; i < n; i++){
        double d = fabs((double)gpu[i] - (double)cpu[i]);
        if (d > maxdiff) maxdiff = d;
        rmsdiff += d*d;
    }
    rmsdiff = sqrt(rmsdiff / n);
    int pass = (maxdiff < tol);
    printf("  %-20s maxdiff=%.6f rmsdiff=%.6f  %s\n", name, maxdiff, rmsdiff, pass ? "PASS" : "FAIL");
    return pass;
}

static int check_finite(const float *data, int n, const char *name){
    for (int i = 0; i < n; i++){
        if (isnan(data[i]) || isinf(data[i])){
            printf("  %-20s FAIL (NaN/Inf at %d)\n", name, i);
            return 0;
        }
    }
    printf("  %-20s PASS (all finite)\n", name);
    return 1;
}

/* ---- CPU references ---- */

static void cpu_gemm(const float *A, const float *B, float *C, int M, int N, int K){
    for (int m = 0; m < M; m++) for (int k = 0; k < K; k++){
        float sum = 0;
        for (int n = 0; n < N; n++) sum += A[m*N+n] * B[n*K+k];
        C[m*K+k] = sum;
    }
}

static void cpu_gemv(const float *W, const float *x, float *y, int M, int K){
    for (int m = 0; m < M; m++){
        float sum = 0;
        for (int k = 0; k < K; k++) sum += W[m*K+k] * x[k];
        y[m] = sum;
    }
}

static void cpu_rmsnorm(const float *X, const float *W, float *Y, int rows, int D, float eps){
    for (int r = 0; r < rows; r++){
        float sum_sq = 0;
        for (int i = 0; i < D; i++){ float xv = X[r*D+i]; sum_sq += xv*xv; }
        float inv_rms = 1.0f / sqrtf(sum_sq / D + eps);
        for (int i = 0; i < D; i++) Y[r*D+i] = X[r*D+i] * W[i] * inv_rms;
    }
}

static void cpu_silu(const float *X, float *Y, int n){
    for (int i = 0; i < n; i++) Y[i] = X[i] / (1.0f + expf(-X[i]));
}

static void cpu_snake(const float *X, float alpha, float *Y, int n){
    for (int i = 0; i < n; i++){
        float sa = sinf(alpha * X[i]);
        Y[i] = X[i] + (1.0f / (alpha + 1e-9f)) * sa * sa;
    }
}

static void cpu_softmax(const float *X, float *Y, int rows, int L){
    for (int r = 0; r < rows; r++){
        float mx = -1e30f;
        for (int i = 0; i < L; i++) if (X[r*L+i] > mx) mx = X[r*L+i];
        float sum = 0;
        for (int i = 0; i < L; i++){ Y[r*L+i] = expf(X[r*L+i] - mx); sum += Y[r*L+i]; }
        float inv = 1.0f / sum;
        for (int i = 0; i < L; i++) Y[r*L+i] *= inv;
    }
}

static void cpu_mul(const float *A, const float *B, float *Y, int n){
    for (int i = 0; i < n; i++) Y[i] = A[i] * B[i];
}

static void cpu_add_bias(const float *X, const float *Bias, float *Y, int num_elements, int channels){
    int stride = num_elements / channels;
    for (int i = 0; i < num_elements; i++){
        int ch = i / stride;
        Y[i] = X[i] + Bias[ch];
    }
}

static void cpu_conv1d(const float *X, const float *W, const float *B, float *Y,
                      int out_ch, int in_ch, int T, int k_size){
    int half_k = k_size / 2;
    for (int oc = 0; oc < out_ch; oc++) for (int t = 0; t < T; t++){
        float sum = B[oc];
        for (int ic = 0; ic < in_ch; ic++) for (int ki = 0; ki < k_size; ki++){
            int xt = t + ki - half_k;
            if (xt >= 0 && xt < T) sum += X[ic*T+xt] * W[(oc*in_ch+ic)*k_size+ki];
        }
        Y[oc*T+t] = sum;
    }
}

static void cpu_attention(const float *Q, const float *K, const float *V, float *O,
                          int len, int heads, int head_dim){
    float scale = 1.0f / sqrtf((float)head_dim);
    int total_hd = heads * head_dim;
    for (int h = 0; h < heads; h++) for (int q = 0; q < len; q++){
        /* scores = Q @ K^T * scale */
        float scores[256]; /* max len */
        float mx = -1e30f;
        for (int ki = 0; ki < len; ki++){
            float dot = 0;
            for (int d = 0; d < head_dim; d++)
                dot += Q[q*total_hd+h*head_dim+d] * K[ki*total_hd+h*head_dim+d];
            scores[ki] = dot * scale;
            if (scores[ki] > mx) mx = scores[ki];
        }
        /* softmax */
        float sum = 0;
        for (int ki = 0; ki < len; ki++){ scores[ki] = expf(scores[ki] - mx); sum += scores[ki]; }
        float inv = 1.0f / sum;
        /* weighted sum of V */
        for (int d = 0; d < head_dim; d++){
            float s = 0;
            for (int ki = 0; ki < len; ki++)
                s += scores[ki] * inv * V[ki*total_hd+h*head_dim+d];
            O[q*total_hd+h*head_dim+d] = s;
        }
    }
}

int main(void){
    printf("=== WuBuMM Vulkan2 Shader Test ===\n");
    wubumm_gpu_t *g = wubumm_gpu_create();
    if (!g){ printf("FAIL: no GPU context\n"); return 1; }
    if (!wubumm_gpu_available(g)){ printf("FAIL: no Vulkan device\n"); wubumm_gpu_destroy(g); return 1; }
    printf("Device: %s\n\n", wubumm_vk_device_name(wubumm_gpu_get_vk(g)));

    int all_pass = 1;
    srand(42);

    /* ---- Test 1: GEMM ---- */
    printf("--- GEMM ---\n");
    {
        int M = 64, N = 48, K = 80;
        float *A = malloc((size_t)M*N * sizeof(float));
        float *B = malloc((size_t)N*K * sizeof(float));
        float *C_gpu = calloc((size_t)M*K, sizeof(float));
        float *C_cpu = calloc((size_t)M*K, sizeof(float));
        for (int i = 0; i < M*N; i++) A[i] = (rand()%200-100)/100.0f;
        for (int i = 0; i < N*K; i++) B[i] = (rand()%200-100)/100.0f;
        cpu_gemm(A, B, C_cpu, M, N, K);
        wubumm_gpu_gemm(g, A, B, C_gpu, M, N, K);
        all_pass &= check(C_gpu, C_cpu, M*K, "GEMM", 0.5f);
        free(A); free(B); free(C_gpu); free(C_cpu);
    }

    /* ---- Test 2: GEMV ---- */
    printf("\n--- GEMV ---\n");
    {
        int M = 128, K = 64;
        float *W = malloc((size_t)M*K * sizeof(float));
        float *x = malloc((size_t)K * sizeof(float));
        float *y_gpu = calloc(M, sizeof(float));
        float *y_cpu = calloc(M, sizeof(float));
        for (int i = 0; i < M*K; i++) W[i] = (rand()%200-100)/100.0f;
        for (int i = 0; i < K; i++) x[i] = (rand()%200-100)/100.0f;
        cpu_gemv(W, x, y_cpu, M, K);
        wubumm_gpu_gemv(g, W, x, y_gpu, M, K);
        all_pass &= check(y_gpu, y_cpu, M, "GEMV", 0.1f);
        free(W); free(x); free(y_gpu); free(y_cpu);
    }

    /* ---- Test 3: RMSNorm ---- */
    printf("\n--- RMSNorm ---\n");
    {
        int rows = 8, D = 64;
        float *X = malloc((size_t)rows*D * sizeof(float));
        float *Wgt = malloc((size_t)D * sizeof(float));
        float *Y_gpu = calloc((size_t)rows*D, sizeof(float));
        float *Y_cpu = calloc((size_t)rows*D, sizeof(float));
        for (int i = 0; i < rows*D; i++) X[i] = (rand()%200-100)/100.0f;
        for (int i = 0; i < D; i++) Wgt[i] = (rand()%100+50)/100.0f;
        cpu_rmsnorm(X, Wgt, Y_cpu, rows, D, 1e-5f);
        wubumm_gpu_rmsnorm(g, X, Wgt, Y_gpu, rows, D, 1e-5f);
        all_pass &= check(Y_gpu, Y_cpu, rows*D, "RMSNorm", 1e-3f);
        free(X); free(Wgt); free(Y_gpu); free(Y_cpu);
    }

    /* ---- Test 4: SiLU ---- */
    printf("\n--- SiLU ---\n");
    {
        int n = 1024;
        float *X = malloc((size_t)n * sizeof(float));
        float *Y_gpu = calloc(n, sizeof(float));
        float *Y_cpu = calloc(n, sizeof(float));
        for (int i = 0; i < n; i++) X[i] = (rand()%200-100)/50.0f;
        cpu_silu(X, Y_cpu, n);
        wubumm_gpu_silu(g, X, Y_gpu, n);
        all_pass &= check(Y_gpu, Y_cpu, n, "SiLU", 1e-5f);
        free(X); free(Y_gpu); free(Y_cpu);
    }

    /* ---- Test 5: Snake ---- */
    printf("\n--- Snake ---\n");
    {
        int n = 512;
        float alpha = 0.15f;
        float *X = malloc((size_t)n * sizeof(float));
        float *Y_gpu = calloc(n, sizeof(float));
        float *Y_cpu = calloc(n, sizeof(float));
        for (int i = 0; i < n; i++) X[i] = (rand()%200-100)/50.0f;
        cpu_snake(X, alpha, Y_cpu, n);
        wubumm_gpu_snake(g, X, alpha, Y_gpu, n);
        all_pass &= check(Y_gpu, Y_cpu, n, "Snake", 1e-4f);
        free(X); free(Y_gpu); free(Y_cpu);
    }

    /* ---- Test 6: Softmax ---- */
    printf("\n--- Softmax ---\n");
    {
        int rows = 4, L = 128;
        float *X = malloc((size_t)rows*L * sizeof(float));
        float *Y_gpu = calloc((size_t)rows*L, sizeof(float));
        float *Y_cpu = calloc((size_t)rows*L, sizeof(float));
        for (int i = 0; i < rows*L; i++) X[i] = (rand()%200-100)/20.0f;
        cpu_softmax(X, Y_cpu, rows, L);
        wubumm_gpu_softmax(g, X, Y_gpu, rows, L);
        all_pass &= check(Y_gpu, Y_cpu, rows*L, "Softmax", 1e-5f);
        free(X); free(Y_gpu); free(Y_cpu);
    }

    /* ---- Test 7: Elementwise Mul ---- */
    printf("\n--- Elementwise Mul ---\n");
    {
        int n = 1024;
        float *A = malloc((size_t)n * sizeof(float));
        float *B = malloc((size_t)n * sizeof(float));
        float *Y_gpu = calloc(n, sizeof(float));
        float *Y_cpu = calloc(n, sizeof(float));
        for (int i = 0; i < n; i++){ A[i] = (rand()%200-100)/50.0f; B[i] = (rand()%200-100)/50.0f; }
        cpu_mul(A, B, Y_cpu, n);
        wubumm_gpu_mul(g, A, B, Y_gpu, n);
        all_pass &= check(Y_gpu, Y_cpu, n, "Mul", 1e-6f);
        free(A); free(B); free(Y_gpu); free(Y_cpu);
    }

    /* ---- Test 8: AddBias ---- */
    printf("\n--- AddBias ---\n");
    {
        int channels = 16, Tsize = 32;
        int n = channels * Tsize;
        float *X = malloc((size_t)n * sizeof(float));
        float *Bias = malloc((size_t)channels * sizeof(float));
        float *Y_gpu = calloc(n, sizeof(float));
        float *Y_cpu = calloc(n, sizeof(float));
        for (int i = 0; i < n; i++) X[i] = (rand()%200-100)/50.0f;
        for (int i = 0; i < channels; i++) Bias[i] = (rand()%100-50)/50.0f;
        cpu_add_bias(X, Bias, Y_cpu, n, channels);

        /* Direct dispatch: add_bias shader */
        struct wubumm_vk_ctx *vk = wubumm_gpu_get_vk(g);
        wubumm_vk_buf_t *x_buf = wubumm_vk_buf_create(vk, (size_t)n * sizeof(float), 0);
        wubumm_vk_buf_t *b_buf = wubumm_vk_buf_create(vk, (size_t)channels * sizeof(float), 0);
        wubumm_vk_buf_t *y_buf = wubumm_vk_buf_create(vk, (size_t)n * sizeof(float), 0);
        wubumm_vk_buf_upload(vk, x_buf, X, (size_t)n * sizeof(float));
        wubumm_vk_buf_upload(vk, b_buf, Bias, (size_t)channels * sizeof(float));
        wubumm_vk_buf_t *bufs[] = {x_buf, b_buf, y_buf};
        uint32_t push[] = {(uint32_t)n, (uint32_t)channels, 0, 0};
        wubumm_vk_dispatch(vk, VK_SHADER_ADD_BIAS, bufs, 3, push, 4, (n+255)/256, 1, 1);
        wubumm_vk_buf_download(vk, y_buf, Y_gpu, (size_t)n * sizeof(float));
        all_pass &= check(Y_gpu, Y_cpu, n, "AddBias", 1e-5f);
        wubumm_vk_buf_destroy(vk, x_buf);
        wubumm_vk_buf_destroy(vk, b_buf);
        wubumm_vk_buf_destroy(vk, y_buf);
        free(X); free(Bias); free(Y_gpu); free(Y_cpu);
    }

    /* ---- Test 9: Conv1D ---- */
    printf("\n--- Conv1D ---\n");
    {
        int out_ch = 8, in_ch = 4, T = 32, k_size = 3;
        float *X = malloc((size_t)in_ch*T * sizeof(float));
        float *W = malloc((size_t)out_ch*in_ch*k_size * sizeof(float));
        float *B = malloc((size_t)out_ch * sizeof(float));
        float *Y_gpu = calloc((size_t)out_ch*T, sizeof(float));
        float *Y_cpu = calloc((size_t)out_ch*T, sizeof(float));
        for (int i = 0; i < in_ch*T; i++) X[i] = (rand()%200-100)/50.0f;
        for (int i = 0; i < out_ch*in_ch*k_size; i++) W[i] = (rand()%200-100)/50.0f;
        for (int i = 0; i < out_ch; i++) B[i] = (rand()%100-50)/100.0f;
        cpu_conv1d(X, W, B, Y_cpu, out_ch, in_ch, T, k_size);
        wubumm_gpu_conv1d(g, X, W, B, Y_gpu, out_ch, in_ch, T, k_size, 0);
        all_pass &= check(Y_gpu, Y_cpu, out_ch*T, "Conv1D", 0.1f);
        free(X); free(W); free(B); free(Y_gpu); free(Y_cpu);
    }

    /* ---- Test 10: Attention (finite check + compare) ---- */
    printf("\n--- Attention ---\n");
    {
        int len = 16, heads = 4, head_dim = 32;
        int total = heads * head_dim;
        float *Q = malloc((size_t)len*total * sizeof(float));
        float *K = malloc((size_t)len*total * sizeof(float));
        float *V = malloc((size_t)len*total * sizeof(float));
        float *O_gpu = calloc((size_t)len*total, sizeof(float));
        float *O_cpu = calloc((size_t)len*total, sizeof(float));
        for (int i = 0; i < len*total; i++){
            Q[i] = (rand()%200-100)/50.0f;
            K[i] = (rand()%200-100)/50.0f;
            V[i] = (rand()%200-100)/50.0f;
        }
        cpu_attention(Q, K, V, O_cpu, len, heads, head_dim);
        wubumm_gpu_attention(g, Q, K, V, O_gpu, len, heads, head_dim);
        all_pass &= check_finite(O_gpu, len*total, "Attention_finite");
        all_pass &= check(O_gpu, O_cpu, len*total, "Attention", 0.2f);
        free(Q); free(K); free(V); free(O_gpu); free(O_cpu);
    }

    printf("\n=== %s ===\n", all_pass ? "ALL PASSED" : "SOME FAILED");
    wubumm_gpu_destroy(g);
    return all_pass ? 0 : 1;
}
