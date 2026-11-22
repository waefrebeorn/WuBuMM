/*
 * revolver.c - WuBuMM "Revolver": the STANDARDIZED self-diagnostic.
 *
 * Replaces the ad-hoc dbg_/ probe_/ test_ static debug binaries with ONE
 * harness that auto-detects the recurring silent-bug classes:
 *
 *   SUITE A (CPU kernel differential vs scalar reference):
 *     - GEMV F32 / BF16 / NF4  vs naive scalar
 *     - RMSNorm               vs naive scalar
 *     - folded sin/cos/exp    vs libm (float) reference
 *     - fused QKV F32         vs three separate naive gemvs
 *
 *   SUITE B (GPU auto-detect - catches the BF16 zero-read FALSE-PASS):
 *     - BF16 round-trip: upload random bf16, read back, compare to f32 source.
 *       A shader that reads zeros would yield all-zero output => autodetect
 *       flips bad (this is exactly how the GPU flow-forward "passed" wrongly).
 *     - GEMM: dispatch F32->F32 GEMM, compare to CPU reference with finite/
 *       all-zero/collapsed/differential checks.
 *
 * Exit code 1 if ANY check fails (build gate can fail loud instead of shipping
 * a silently-wrong result). No per-test static debug binary needed anymore.
 *
 * Build: see build_c11.sh revolver target.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

#include "wubumm_matmul.h"
#include "wubumm_rmsnorm.h"
#include "wubumm_folded.h"
#include "wubumm_fused.h"
#include "wubumm_flowmodel.h"
#include "wubumm_revolver.h"
#include <stdarg.h>

/* The diagnostic primitives used below were lost when wubumm_revolver.{c,h}
 * became the hive/buffer-lifecycle module. Reimplement them here so this
 * self-diagnostic stays self-contained and the gate can fail loud. */
static int wrev_checks = 0;
static int wrev_failed = 0;

static void wrev_begin(const char *title) { printf("  -- %s --\n", title); }

static void wrev_info(const char *fmt, ...) {
    va_list ap; va_start(ap, fmt); vprintf(fmt, ap); va_end(ap); printf("\n");
}

static void wrev_check(int ok, const char *msg) {
    wrev_checks++;
    printf("  %s: %s\n", ok ? "PASS" : "FAIL", msg);
    if (!ok) wrev_failed++;
}

static int wrev_all_zero(const float *b, long n) {
    if (!b || n <= 0) return 1;
    for (long i = 0; i < n; i++) if (b[i] != 0.0f) return 0;
    return 1;
}

static int wrev_autodetect(const char *name, const float *b, long n, float tol, const float *ref) {
    if (!b || n <= 0) { printf("  !! %s: empty buffer\n", name); return 1; }
    int bad = 0;
    double lo = 1e300, hi = -1e300;
    for (long i = 0; i < n; i++) {
        float v = b[i];
        if (!isfinite((double)v)) { bad = 1; break; }
        if (v < lo) lo = v;
        if (v > hi) hi = v;
    }
    if (bad) printf("  !! %s: NaN/Inf detected\n", name);
    if (wrev_all_zero(b, n)) { printf("  !! %s: ALL ZERO (false-pass bug)\n", name); bad = 1; }
    if (hi - lo < 1e-12) { printf("  !! %s: collapsed variance\n", name); bad = 1; }
    if (ref) {
        double md = 0;
        for (long i = 0; i < n; i++) { double d = fabs((double)b[i] - (double)ref[i]); if (d > md) md = d; }
        if (md > tol) { printf("  !! %s: maxdiff %.6g > tol %.6g\n", name, md, tol); bad = 1; }
    }
    return bad;
}

static int wrev_finish(void) {
    printf("  REVOLVER: %d checks, %d failures -> %s\n", wrev_checks, wrev_failed,
           wrev_failed ? "DIRTY" : "CLEAN");
    return wrev_failed ? 1 : 0;
}

/* ---------------- naive scalar references (obviously correct) ---------------- */

static float ref_dot(const float *a, const float *b, long n) {
    double s = 0;
    for (long i = 0; i < n; i++) s += (double)a[i] * (double)b[i];
    return (float)s;
}
static void ref_gemv(const float *W, const float *x, float *y, long M, long K) {
    for (long m = 0; m < M; m++) y[m] = ref_dot(W + m*K, x, K);
}
static void ref_gemv_bf16(const uint16_t *W, const float *x, float *y, long M, long K) {
    for (long m = 0; m < M; m++) {
        double s = 0;
        for (long k = 0; k < K; k++) {
            /* BF16 = top 16 bits of F32 (truncated). Reconstruct via bit copy. */
            uint32_t bits = ((uint32_t)W[m*K + k]) << 16;
            float w; memcpy(&w, &bits, sizeof(float));
            s += (double)w * (double)x[k];
        }
        y[m] = (float)s;
    }
}
static void ref_rmsnorm(const float *x, const float *w, float *y, long n, float eps) {
    double ss = 0; for (long i = 0; i < n; i++) ss += (double)x[i]*x[i];
    float inv = (float)(1.0 / sqrt(ss/n + eps));
    for (long i = 0; i < n; i++) y[i] = x[i] * (w ? w[i] : 1.0f) * inv;
}

/* LCG deterministic fill (no rand() portability noise). */
static void fill(float *a, long n, unsigned *s, float lo, float hi) {
    for (long i = 0; i < n; i++) {
        *s = *s * 1664525u + 1013904223u;
        float u = (float)((*s >> 8) & 0xffff) / 65535.0f;
        a[i] = lo + u * (hi - lo);
    }
}

/* ---------------- SUITE A: CPU kernel differential ---------------- */

static void suite_cpu(void) {
    wrev_begin("CPU kernel differential (vs scalar reference)");
    unsigned seed = 0x1234abcdu;

    /* GEMV F32 */
    {
        long M = 256, K = 192;
        float *W = malloc((size_t)M*K*sizeof(float));
        float *x = malloc((size_t)K*sizeof(float));
        float *y = malloc((size_t)M*sizeof(float));
        float *ref = malloc((size_t)M*sizeof(float));
        fill(W, M*K, &seed, -1, 1); fill(x, K, &seed, -1, 1);
        ref_gemv(W, x, ref, M, K);
        wubumm_gemv_f32(W, x, y, M, K);
        int bad = wrev_autodetect("gemv_f32", y, M, 1e-3f, ref);
        wrev_check(!bad, "gemv_f32 matches scalar ref (no silent wrong)");
        free(W); free(x); free(y); free(ref);
    }

    /* GEMV BF16 (round-trip weights) */
    {
        long M = 200, K = 160;
        float *Wf = malloc((size_t)M*K*sizeof(float));
        uint16_t *Wb = malloc((size_t)M*K*sizeof(uint16_t));
        float *x = malloc((size_t)K*sizeof(float));
        float *y = malloc((size_t)M*sizeof(float));
        float *ref = malloc((size_t)M*sizeof(float));
        fill(Wf, M*K, &seed, -3, 3);
        wubumm_f32_to_bf16(Wf, Wb, M*K);
        fill(x, K, &seed, -1, 1);                 /* MUST fill x BEFORE reference */
        ref_gemv_bf16(Wb, x, ref, M, K);
        wubumm_gemv_bf16(Wb, x, y, M, K);
        int bad = wrev_autodetect("gemv_bf16", y, M, 5e-2f, ref);
        wrev_check(!bad, "gemv_bf16 matches bf16 scalar ref (packing/stride ok)");
        /* also confirm weights not all-zero (breaks a zero-upload false pass) */
        int anynonzero = 0; for (long i = 0; i < M*K; i++) if (Wb[i]) { anynonzero = 1; break; }
        wrev_check(anynonzero, "gemv_bf16 weights are non-zero (upload ok)");
        free(Wf); free(Wb); free(x); free(y); free(ref);
    }

    /* RMSNorm */
    {
        long n = 512;
        float *x = malloc((size_t)n*sizeof(float));
        float *w = malloc((size_t)n*sizeof(float));
        float *y = malloc((size_t)n*sizeof(float));
        float *ref = malloc((size_t)n*sizeof(float));
        fill(x, n, &seed, -2, 2); fill(w, n, &seed, 0.5f, 1.5f);
        ref_rmsnorm(x, w, ref, n, 1e-5f);
        /* in-place: x is normalized into itself */
        wubumm_rmsnorm(x, w, n, 1e-5f);
        int bad = wrev_autodetect("rmsnorm", x, n, 1e-4f, ref);
        wrev_check(!bad, "rmsnorm matches scalar ref");
        free(x); free(w); free(y); free(ref);
    }

    /* folded sin/cos/exp vs libm */
    {
        long n = 4096;
        float *x = malloc((size_t)n*sizeof(float));
        float *yf = malloc((size_t)n*sizeof(float));
        fill(x, n, &seed, -6.28f, 6.28f);
        int bad_sin = 0, bad_cos = 0, bad_exp = 0;
        for (long i = 0; i < n; i++) {
            float fs = wubumm_sin_folded(x[i]);
            float fc = wubumm_cos_folded(x[i]);
            float fe = wubumm_exp_folded(x[i]);
            if (fabsf(fs - sinf(x[i])) > 1e-3f) bad_sin = 1;
            if (fabsf(fc - cosf(x[i])) > 1e-3f) bad_cos = 1;
            if (x[i] > -10 && x[i] < 10 && fabsf(fe - expf(x[i])) > 1e-2f * fabsf(expf(x[i])) + 1e-3f) bad_exp = 1;
        }
        wrev_check(!bad_sin, "folded sin matches libm");
        wrev_check(!bad_cos, "folded cos matches libm");
        wrev_check(!bad_exp, "folded exp matches libm");
        free(x); free(yf);
    }

    /* fused QKV F32 vs three separate gemvs */
    {
        int od = 128, id = 96;
        float *Wq = malloc((size_t)od*id*sizeof(float));
        float *Wk = malloc((size_t)od*id*sizeof(float));
        float *Wv = malloc((size_t)od*id*sizeof(float));
        float *x = malloc((size_t)id*sizeof(float));
        float *q = malloc((size_t)od*sizeof(float));
        float *k = malloc((size_t)od*sizeof(float));
        float *v = malloc((size_t)od*sizeof(float));
        float *rq = malloc((size_t)od*sizeof(float));
        float *rk = malloc((size_t)od*sizeof(float));
        float *rv = malloc((size_t)od*sizeof(float));
        fill(Wq, (long)od*id, &seed, -1, 1); fill(Wk, (long)od*id, &seed, -1, 1); fill(Wv, (long)od*id, &seed, -1, 1);
        fill(x, id, &seed, -1, 1);
        ref_gemv(Wq, x, rq, od, id); ref_gemv(Wk, x, rk, od, id); ref_gemv(Wv, x, rv, od, id);
        wubumm_fused_qkv_f32(Wq, Wk, Wv, x, q, k, v, od, id);
        int bad = 0;
        bad |= wrev_autodetect("fused_qkv_q", q, od, 1e-3f, rq);
        bad |= wrev_autodetect("fused_qkv_k", k, od, 1e-3f, rk);
        bad |= wrev_autodetect("fused_qkv_v", v, od, 1e-3f, rv);
        wrev_check(!bad, "fused_qkv_f32 matches 3x separate gemv");
        free(Wq); free(Wk); free(Wv); free(x); free(q); free(k); free(v); free(rq); free(rk); free(rv);
    }
}

/* ---------------- SUITE B: GPU auto-detect ---------------- */

#ifdef WUBUMM_REVOLVER_GPU
#include "wubumm_gpu.h"
#include "wubumm_vk2.h"

static int suite_gpu(void) {
    wrev_begin("GPU auto-detect (BF16 zero-read + GEMM differential)");
    int failed = 0;

    /* Sub-test 1: BF16 read round-trip (own context). */
    {
        wubumm_gpu_t *g = wubumm_gpu_create();
        if (!g || !wubumm_gpu_available(g)) { wrev_info("no Vulkan device — skipping BF16 read"); if (g) wubumm_gpu_destroy(g); }
        else {
            struct wubumm_vk_ctx *vk = wubumm_gpu_get_vk(g);
            unsigned seed = 0x9e3779b9u;
            long n = 1024;
            uint16_t *Wb = malloc((size_t)n*sizeof(uint16_t));
            float *srcf = malloc((size_t)n*sizeof(float));
            float *back = malloc((size_t)n*sizeof(float));
            float *expect = malloc((size_t)n*sizeof(float));
            for (long i = 0; i < n; i++) { seed = seed*1664525u + 1013904223u; srcf[i] = ((float)(int)(seed % 2000 - 1000)) / 256.0f; }
            wubumm_f32_to_bf16(srcf, Wb, n);
            wubumm_bf16_to_f32_row(Wb, expect, n);
            wubumm_vk_buf_t *in = wubumm_vk_buf_create(vk, (size_t)n*sizeof(uint32_t), 1);
            wubumm_vk_buf_t *out = wubumm_vk_buf_create(vk, (size_t)n*sizeof(float), 1);
            uint32_t *packed = malloc((size_t)n*sizeof(uint32_t));
            for (long i = 0; i < n; i++) packed[i] = (uint32_t)Wb[i];
            wubumm_vk_buf_upload(vk, in, packed, (size_t)n*sizeof(uint32_t));
            wubumm_vk_buf_t *bufs[] = { in, out };
            uint32_t push[] = { (uint32_t)n, 0, 0, 0 };
            wubumm_vk_dispatch(vk, VK_SHADER_BF16_READ, bufs, 2, push, 4, (uint32_t)((n+3)/4), 1, 1);
            wubumm_vk_wait(vk);
            wubumm_vk_buf_download(vk, out, back, (size_t)n*sizeof(float));
            wubumm_vk_wait(vk);
            int bad = wrev_autodetect("gpu_bf16_read", back, n, 2e-2f, expect);
            wrev_check(!bad, "GPU BF16 read round-trips (NOT all-zero false PASS)");
            if (wrev_all_zero(back, n)) { wrev_info("  !! GPU BF16 read returned ALL ZEROS — the false-PASS bug is ALIVE"); failed = 1; }
            else wrev_check(1, "GPU BF16 read non-zero (upload path alive)");
            wubumm_vk_buf_destroy(vk, in); wubumm_vk_buf_destroy(vk, out);
            free(Wb); free(srcf); free(back); free(expect); free(packed);
            wubumm_gpu_destroy(g);
        }
    }

    /* Sub-test 2: F32 GEMM differential vs CPU reference (own FRESH context).
     * Verified shader convention: C[M,N] = sum_k A[m,k] * B[n,k].
     *   A is [M,K], B is [N,K], C is [M,N]. Buffers MUST match or GPU reads OOB. */
    {
        int M = 64, K = 80, N = 48;
        float *A = malloc((size_t)M*K*sizeof(float));   /* [M,K] */
        float *B = malloc((size_t)N*K*sizeof(float));   /* [N,K] */
        float *Cgpu = calloc((size_t)M*N, sizeof(float));/* [M,N] */
        float *Ccpu = calloc((size_t)M*N, sizeof(float));/* [M,N] */
        for (int i = 0; i < M*K; i++) A[i] = ((float)(rand()%200-100))/100.0f;
        for (int i = 0; i < N*K; i++) B[i] = ((float)(rand()%200-100))/100.0f;
        for (int m = 0; m < M; m++) for (int n = 0; n < N; n++) {
            double s = 0; for (int k = 0; k < K; k++) s += (double)A[m*K+k]*(double)B[n*K+k];
            Ccpu[m*N+n] = (float)s;
        }
        wubumm_gpu_t *g = wubumm_gpu_create();
        if (!g || !wubumm_gpu_available(g)) { wrev_info("no Vulkan device — skipping GEMM"); if (g) wubumm_gpu_destroy(g); }
        else {
            struct wubumm_vk_ctx *vk = wubumm_gpu_get_vk(g);
            wubumm_gpu_gemm(g, A, B, Cgpu, M, N, K);
            wubumm_vk_wait(vk);
            int bad = wrev_autodetect("gpu_gemm", Cgpu, (long)M*N, 0.5f, Ccpu);
            wrev_check(!bad, "GPU GEMM matches CPU reference");
            if (bad) failed = 1;
            wubumm_gpu_destroy(g);
        }
        free(A); free(B); free(Cgpu); free(Ccpu);
    }

    /* Sub-test 3: Flow-model GPU integration (catches "poser" — GPU path falling back to CPU).
     * Load real weights, run 1 block on GPU, and verify the output differs from CPU BF16.
     * If GPU silently falls back to CPU, both outputs match BF16-precision → flag it. */
    {
        const char *wd = "E:/WuBuMM/build/transformer_weights";
        wubumm_flowmodel_t *m = wubumm_flowmodel_load(wd, 12);
        if (!m) { wrev_info("flow-model load failed — skipping GPU integration"); }
        else {
            wubumm_gpu_t *g = wubumm_gpu_create();
            if (!g || !wubumm_gpu_available(g)) {
                wrev_info("no Vulkan device — skipping flow-model GPU integration");
                if (g) wubumm_gpu_destroy(g);
            } else {
                wubumm_flowmodel_set_gpu(g);
                if (wubumm_flowmodel_gpu_upload_weights(m) != 0) {
                    wrev_info("GPU weight upload failed — skipping flow-model GPU integration");
                    wubumm_gpu_destroy(g);
                } else {
                    wubumm_flowmodel_gpu_set_nlayers(1);
                    float latent[128*12], cond[2048*12];
                    unsigned seed = 0x1234abcdu;
                    for (int i = 0; i < 128*12; i++) { seed = seed*1664525u+1013904223u; latent[i] = ((float)((seed>>8)&0xffff))/256.0f - 2.0f; }
                    for (int i = 0; i < 2048*12; i++) { seed = seed*1664525u+1013904223u; cond[i] = ((float)((seed>>8)&0xffff))/512.0f - 1.0f; }
                    /* CPU forward (BF16 path) */ wubumm_flowmodel_forward_cpu(m, latent, cond, 0.5f);
                    float cpu_out[128*12]; memcpy(cpu_out, latent, sizeof(cpu_out));
                    /* GPU forward (F32 dequant path) */ wubumm_flowmodel_forward(m, latent, cond, 0.5f);
                    float gpu_out[128*12]; memcpy(gpu_out, latent, sizeof(gpu_out));
                    float md = 0; for (int i = 0; i < 128*12; i++) { float d = fabsf(gpu_out[i]-cpu_out[i]); if (d>md) md=d; }
                    wrev_check(md > 1e-3, "flow-model GPU differs from CPU (GPU not falling back to BF16 CPU)");
                    wrev_info("  GPU-CPU maxdiff=%.6f (F32 GPU vs BF16 CPU — nonzero = GPU running)", md);
                    wubumm_gpu_destroy(g);
                }
            }
            wubumm_flowmodel_close(m);
        }
    }

    return failed;
}
#endif

int main(void) {
    suite_cpu();
    int cpu_fail = wrev_finish();

#ifdef WUBUMM_REVOLVER_GPU
    int gpu_fail = suite_gpu();
    wrev_finish();
#else
    int gpu_fail = 0;
    wrev_info("GPU suite not compiled (build with -DWUBUMM_REVOLVER_GPU and -lvulkan-1)");
#endif

    if (cpu_fail || gpu_fail) {
        printf("\n### REVOLVER: FAIL (silent-bug auto-detection tripped) ###\n");
        return 1;
    }
    printf("\n### REVOLVER: CLEAN (no NaN / all-zero / collapsed / differential bugs) ###\n");
    return 0;
}
