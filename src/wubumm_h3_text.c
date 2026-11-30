/* wubumm_h3_text.c — see wubumm_h3_text.h.
 *
 * Pure CPU (the text sequence is ~100 rows, so this runs once per generation and
 * never touches the step loop). Weights are BF16 in the checkpoint; each is
 * loaded to F32, used, and freed so peak host memory stays ~1.6 GB.
 */
#include "wubumm_h3_text.h"
#include "h3_linear.h"

#include <math.h>
#include <time.h>
#include <immintrin.h>
#include <stdlib.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static double h3_now(void) {
    struct timespec ts;
    timespec_get(&ts, TIME_UTC);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}
/* Split of the refiner's cost, so the next optimisation targets the thing that actually
 * dominates instead of the thing that looks expensive. Print with H3_TEXT_PROFILE=1. */
static double g_t_load = 0.0, g_t_lin = 0.0;
static long g_n_load = 0, g_n_lin = 0;

static float *load_bf16(wubumm_st_t *st, const char *name, int64_t n) {
    const double t0 = h3_now();
    float *buf = (float *)malloc((size_t)n * sizeof(float));
    if (!buf) { fprintf(stderr, "text_refiner: malloc %lld failed for %s\n", (long long)n, name); return NULL; }
    if (wubumm_st_get_bf16_as_f32(st, name, buf, n) != 0) {
        fprintf(stderr, "text_refiner: missing/!BF16 tensor %s\n", name);
        free(buf);
        return NULL;
    }
    g_t_load += h3_now() - t0;
    g_n_load++;
    return buf;
}

/* out[M,N] = x[M,K] @ w[N,K]^T
 * NOTE: inner indices are declared INSIDE the parallel loop so they are private
 * (OpenMP only privatizes the loop index; function-level locals stay shared). */
/* MB tokens share each weight load.
 *
 * The plain loop below re-streams the entire weight matrix once per token: for the ffn-up shape
 * (N=14336, K=5376, M=76) that is 23 GB of reads per call at ~13 GB/s. That is why adding AVX2
 * alone bought only 1.2-1.3x - the loop is DRAM-bound, not FLOP-bound. Benchmarked on this
 * machine (tools/bench_linear_t.c, the refiner's exact shapes):
 *     naive 2.7-3.0 GFLOPS | AVX2 only 1.2-1.3x | MB=4 3.6-4.9x | MB=8 6.7-7.4x | MB=16 mixed
 * so MB=8 is the default fast path.
 *
 * This DOES reorder the summation (8-wide FMA lanes plus a horizontal add), so results differ at
 * ~1e-6 relative rather than being bit-identical. That makes it a precision change: it is opt-in
 * (H3_TEXT_FAST=1) until the conditioning cosine gate is run against the naive path. */
static int linear_fast_enabled(void) {
    static int cached = -1;
    if (cached < 0) {
        /* Parse the VALUE, not just presence: this engine's convention is H3_X=0 disables
         * (e.g. H3_VK_F16=0 selects the golden path), so treating a set-but-zero variable as
         * "on" would make every A/B silently compare the fast path against itself. */
        /* DEFAULT ON, gated at full depth (50 blocks x 2 steps) against the naive path:
         * cosine 0.999986231327, max|diff| 2.20e-01 over 75264 latent elements. PASSES the
         * cos >= 0.999 bar but is NOT bit-identical.
         *
         * Correction: an earlier full-depth run showed a perfect 0.000e+00 match, but that run had
         * H3_TEXT_CACHE=1 and was replaying a c_text_refined.bin written by a NAIVE-path run, so it
         * was comparing the naive path against itself. Always gate text-precision changes with the
         * cache OFF - otherwise the cache hides the very difference being measured.
         *
         * H3_TEXT_FAST=0 restores the naive path. */
        const char *env = getenv("H3_TEXT_FAST");
        cached = (env && env[0] == '0' && env[1] == '\0') ? 0 : 1;
        /* one line so an A/B cannot be silently ambiguous: bit-identical output would otherwise
         * mean either "no gain" or "flag never seen", which are different conclusions. */
        fprintf(stderr, "LINEAR_FAST: %s\n", cached ? "ON (blocked8)" : "off (naive)");
    }
    return cached;
}

/* BF16 weights read directly in the matmul (H3_TEXT_BF16=1).
 *
 * Same blocking and the same 8-wide FMA order as linear_blocked8, but the weights are converted
 * from bf16 in the inner loop instead of being pre-materialised into f32. Two effects:
 *   - weight traffic in the blocked loop halves (this loop re-reads weights M/MB times);
 *   - the 1.7 GB f32 staging buffer disappears, along with its page faults.
 * Because bf16->f32 widening is an exact bit shift, the arithmetic is IDENTICAL to
 * linear_blocked8 on the same weights - the gate is bit-equality, not a cosine. */
static int use_bf16_weights(void) {
    static int cached = -1;
    if (cached < 0) {
        /* DEFAULT ON. bf16->f32 widening is an exact bit shift so this is bit-equal to the f32
         * copy BY CONSTRUCTION; what is not bit-equal is H3_TEXT_FAST beside it (cos 0.999986 at
         * full depth, measured with the text cache OFF). H3_TEXT_BF16=0 restores the f32 staging. */
        const char *e = getenv("H3_TEXT_BF16");
        cached = (e && e[0] == '0' && e[1] == '\0') ? 0 : 1;
        fprintf(stderr, "TEXT_BF16: %s\n", cached ? "ON (bf16 weights in matmul)" : "off (f32 copy)");
    }
    return cached;
}

/* out[M,N] = x[M,K] @ W[name]^T. Returns 0 on success. */
static int gemm_bf16_named(wubumm_st_t *st, const char *name, float *out, const float *x,
                           int M, int N, int K) {
    int64_t have = 0;
    const uint16_t *w = wubumm_st_get_bf16_raw(st, name, &have);
    if (!w || have < (int64_t)N * (int64_t)K) {
        fprintf(stderr, "text_refiner: bf16 raw %s short (%lld < %lld)\n", name, (long long)have,
                (long long)((int64_t)N * K));
        return -1;
    }
    h3_linear_bf16(out, x, w, M, N, K);
    return 0;
}

static void linear_t(float *out, const float *x, const float *w, int M, int N, int K) {
    const double t0 = h3_now();
    g_n_lin++;
    if (linear_fast_enabled()) { h3_linear_blocked8(out, x, w, M, N, K); g_t_lin += h3_now() - t0; return; }
    h3_linear_naive(out, x, w, M, N, K);
    g_t_lin += h3_now() - t0;
}

/* out = x * w / rms(x)  (per row, n = hidden) */
static void rmsnorm_t(float *out, const float *x, const float *w, int rows, int n, float eps) {
    int r;
    #pragma omp parallel for schedule(static)
    for (r = 0; r < rows; r++) {
        const float *xr = x + (size_t)r * n;
        float *orow = out + (size_t)r * n;
        float ss = 0.0f;
        for (int i = 0; i < n; i++) ss += xr[i] * xr[i];
        const float inv = 1.0f / sqrtf(ss / (float)n + eps);
        if (w) for (int i = 0; i < n; i++) orow[i] = xr[i] * inv * w[i];
        else   for (int i = 0; i < n; i++) orow[i] = xr[i] * inv;
    }
}

static float silu_t(float x) { return x / (1.0f + expf(-x)); }

/* qkv[T, heads, 3*hd] -> out[T, heads*hd]; full self-attention over T, no rope. */
/* qkv layout: THREE CONTIGUOUS BLOCKS per row, not interleaved per head.
 *
 * ComfyUI's reference is unambiguous - comfy/ldm/minimax/model.py, Attention.forward:
 *     q, k, v = self.qkv_proj(x).split(self.heads * self.head_dim, dim=-1)
 * i.e. q = qkv[:, :inner], k = qkv[:, inner:2*inner], v = qkv[:, 2*inner:3*inner], with
 * inner = heads * head_dim. This function (and the qk-norm loop that feeds it) indexed the
 * buffer as [head][q,k,v] instead, so q was read from part of k's block and v from whatever
 * followed - the refiner's attention then attended to the wrong vectors entirely. Nothing caught
 * it because the text path had no external reference at all: the only harness printed statistics.
 * The inner stride is now `inner` between blocks and `hd` between heads within a block. */
static void attn_t(float *out, const float *qkv, int T, int heads, int hd) {
    const float scale = 1.0f / sqrtf((float)hd);
    const size_t inner = (size_t)heads * hd;
    int h;
    #pragma omp parallel for schedule(static)
    for (h = 0; h < heads; h++) {
        float *scores = (float *)malloc((size_t)T * T * sizeof(float));
        if (!scores) continue;
        for (int i = 0; i < T; i++) {
            const float *qi = qkv + (size_t)i * 3 * inner + (size_t)h * hd;
            for (int j = 0; j < T; j++) {
                const float *kj = qkv + (size_t)j * 3 * inner + inner + (size_t)h * hd;
                float dot = 0.0f;
                for (int d = 0; d < hd; d++) dot += qi[d] * kj[d];
                scores[(size_t)i * T + j] = dot * scale;
            }
        }
        for (int i = 0; i < T; i++) {
            float *row = scores + (size_t)i * T;
            float mx = row[0];
            for (int j = 1; j < T; j++) if (row[j] > mx) mx = row[j];
            float sum = 0.0f;
            for (int j = 0; j < T; j++) { row[j] = expf(row[j] - mx); sum += row[j]; }
            const float inv = 1.0f / (sum + 1e-10f);
            for (int j = 0; j < T; j++) row[j] *= inv;
        }
        for (int i = 0; i < T; i++) {
            float *oi = out + ((size_t)i * heads + h) * hd;
            const float *sr = scores + (size_t)i * T;
            memset(oi, 0, (size_t)hd * sizeof(float));
            for (int j = 0; j < T; j++) {
                const float *vj = qkv + (size_t)j * 3 * inner + 2 * inner + (size_t)h * hd;
                const float wgt = sr[j];
                for (int d = 0; d < hd; d++) oi[d] += wgt * vj[d];
            }
        }
        free(scores);
    }
}

/* H3_REFINER_DEBUG=1: report the first stage of the text refiner where the values stop being
 * finite. This exists because the FL2VA base produced "refiner out rms=-nan(ind)" while the
 * pi-2step merge on the same input produced rms 2.2710, and a single end-of-function number cannot
 * say which of condition_proj / attention / mlp went bad. */
static void refdbg(const char *tag, const float *v, size_t n) {
    if (!v || !getenv("H3_REFINER_DEBUG")) return;
    double s = 0.0; size_t bad = 0;
    for (size_t i = 0; i < n; i++) {
        if (!isfinite(v[i])) bad++;
        else s += (double)v[i] * (double)v[i];
    }
    fprintf(stderr, "  REFDBG %-22s rms %.6g  nonfinite %zu/%zu\n",
            tag, sqrt(s / (double)(n ? n : 1)), bad, n);
    fflush(stderr);
}

float *wubumm_h3_text_refine(wubumm_st_t *st,
                             const float *raw, int tokens, int text_dim,
                             int hidden, int heads, int head_dim, int ffn,
                             float eps) {
    if (!st || !raw || tokens <= 0) return NULL;
    const int ih = heads * head_dim;
    float *x = NULL, *tmp = NULL, *w = NULL;

    /* 1. condition_proj: [text_dim] -> [hidden], with bias */
    {
        float *wp = load_bf16(st, "condition_proj.weight", (int64_t)hidden * text_dim);
        float *bp = load_bf16(st, "condition_proj.bias", hidden);
        if (!wp || !bp) { free(wp); free(bp); return NULL; }
        x = (float *)malloc((size_t)tokens * hidden * sizeof(float));
        if (!x) { free(wp); free(bp); return NULL; }
        if (use_bf16_weights()) {
            if (gemm_bf16_named(st, "condition_proj.weight", x, raw, tokens, hidden, text_dim) != 0) {
                free(wp); free(bp); free(x); return NULL;
            }
        } else {
            linear_t(x, raw, wp, tokens, hidden, text_dim);
        }
        for (int r = 0; r < tokens; r++)
            for (int i = 0; i < hidden; i++) x[(size_t)r * hidden + i] += bp[i];
        refdbg("after condition_proj", x, (size_t)tokens * hidden);
        refdbg("condition_proj.bias", bp, (size_t)hidden);
        free(wp); free(bp);
    }

    for (int blk = 0; blk < 2; blk++) {
        char name[256];
        float *n1 = (float *)malloc((size_t)tokens * hidden * sizeof(float));
        float *n2 = (float *)malloc((size_t)tokens * hidden * sizeof(float));
        float *o = (float *)malloc((size_t)tokens * hidden * sizeof(float));
        float *qkv = (float *)malloc((size_t)tokens * 3 * ih * sizeof(float));
        float *att = (float *)malloc((size_t)tokens * ih * sizeof(float));
        float *ff = (float *)malloc((size_t)tokens * 2 * ffn * sizeof(float));
        float *ffo = (float *)malloc((size_t)tokens * ffn * sizeof(float));
        float *qn = (float *)malloc((size_t)head_dim * sizeof(float));
        float *kn = (float *)malloc((size_t)head_dim * sizeof(float));
        float *nh = NULL;
        int ok = n1 && n2 && o && qkv && att && ff && ffo && qn && kn;
        if (!ok) { fprintf(stderr, "text_refiner: malloc failed in block %d\n", blk); goto cleanup; }

        /* norm1 */
        snprintf(name, sizeof(name), "token_refiner.blocks.%d.norm1.weight", blk);
        w = load_bf16(st, name, hidden);
        fprintf(stderr, "  refiner b%d: norm1 loaded\n", blk); fflush(stderr);
        if (!w) goto cleanup;
        rmsnorm_t(n1, x, w, tokens, hidden, eps);
        refdbg("norm1", n1, (size_t)tokens * hidden);
        free(w); w = NULL;

        /* qkv */
        snprintf(name, sizeof(name), "token_refiner.blocks.%d.attn.qkv_proj.weight", blk);
        if (use_bf16_weights()) {
            if (gemm_bf16_named(st, name, qkv, n1, tokens, 3 * ih, hidden) != 0) goto cleanup;
        } else {
            w = load_bf16(st, name, (int64_t)3 * ih * hidden);
                    if (!w) goto cleanup;
                    linear_t(qkv, n1, w, tokens, 3 * ih, hidden);
                    free(w); w = NULL;
        }
        fprintf(stderr, "  refiner b%d: qkv gemm done\n", blk); fflush(stderr);
        refdbg("qkv", qkv, (size_t)tokens * 3 * ih);

        /* per-head QK RMSNorm (affine), then attention (no rope) */
        snprintf(name, sizeof(name), "token_refiner.blocks.%d.attn.q_norm.weight", blk);
        nh = load_bf16(st, name, head_dim);
        if (!nh) goto cleanup;
        memcpy(qn, nh, (size_t)head_dim * sizeof(float));
        free(nh); nh = NULL;
        snprintf(name, sizeof(name), "token_refiner.blocks.%d.attn.k_norm.weight", blk);
        nh = load_bf16(st, name, head_dim);
        if (!nh) goto cleanup;
        memcpy(kn, nh, (size_t)head_dim * sizeof(float));
        free(nh); nh = NULL;

        for (int r = 0; r < tokens; r++) {
            const float *row = qkv + (size_t)r * 3 * ih;
            for (int hh = 0; hh < heads; hh++) {
                /* blocked layout, as in attn_t: q | k | v, each `ih` wide */
                float *q = (float *)row + (size_t)hh * head_dim;
                float *k = (float *)row + ih + (size_t)hh * head_dim;
                float ssq = 0.0f, ssk = 0.0f;
                for (int d = 0; d < head_dim; d++) { ssq += q[d] * q[d]; ssk += k[d] * k[d]; }
                const float iq = 1.0f / sqrtf(ssq / (float)head_dim + eps);
                const float ik = 1.0f / sqrtf(ssk / (float)head_dim + eps);
                for (int d = 0; d < head_dim; d++) { q[d] *= iq * qn[d]; k[d] *= ik * kn[d]; }
            }
        }
        attn_t(att, qkv, tokens, heads, head_dim);

        /* out_proj + residual */
        snprintf(name, sizeof(name), "token_refiner.blocks.%d.attn.out_proj.weight", blk);
        if (use_bf16_weights()) {
            if (gemm_bf16_named(st, name, o, att, tokens, hidden, ih) != 0) goto cleanup;
        } else {
            w = load_bf16(st, name, (int64_t)hidden * ih);
                    if (!w) goto cleanup;
                    linear_t(o, att, w, tokens, hidden, ih);
                    free(w); w = NULL;
        }
        for (size_t i = 0; i < (size_t)tokens * hidden; i++) x[i] += o[i];

        /* norm2 */
        snprintf(name, sizeof(name), "token_refiner.blocks.%d.norm2.weight", blk);
        w = load_bf16(st, name, hidden);
        if (!w) goto cleanup;
        rmsnorm_t(n2, x, w, tokens, hidden, eps);
        free(w); w = NULL;

        /* mlp: fc1 -> silu(gate)*up -> fc2 + residual */
        snprintf(name, sizeof(name), "token_refiner.blocks.%d.mlp.fc1.weight", blk);
        if (use_bf16_weights()) {
            if (gemm_bf16_named(st, name, ff, n2, tokens, 2 * ffn, hidden) != 0) goto cleanup;
        } else {
            w = load_bf16(st, name, (int64_t)2 * ffn * hidden);
                    if (!w) goto cleanup;
                    linear_t(ff, n2, w, tokens, 2 * ffn, hidden);
                    free(w); w = NULL;
        }
        for (int r = 0; r < tokens; r++) {
            const float *g = ff + (size_t)r * 2 * ffn;
            const float *u = g + ffn;
            float *dst = ffo + (size_t)r * ffn;
            for (int j = 0; j < ffn; j++) dst[j] = silu_t(g[j]) * u[j];
        }
        snprintf(name, sizeof(name), "token_refiner.blocks.%d.mlp.fc2.weight", blk);
        if (use_bf16_weights()) {
            if (gemm_bf16_named(st, name, o, ffo, tokens, hidden, ffn) != 0) goto cleanup;
        } else {
            w = load_bf16(st, name, (int64_t)hidden * ffn);
                    if (!w) goto cleanup;
                    linear_t(o, ffo, w, tokens, hidden, ffn);
                    free(w); w = NULL;
        }
        for (size_t i = 0; i < (size_t)tokens * hidden; i++) x[i] += o[i];

        /* no rope in the refiner (reference passes rope_cache=None) */
cleanup:
        free(n1); free(n2); free(o); free(qkv); free(att); free(ff); free(ffo);
        free(qn); free(kn); free(nh); free(w);
        if (!ok) { free(x); return NULL; }
    }

    /* final_norm */
    w = load_bf16(st, "token_refiner.final_norm.weight", hidden);
    if (!w) { free(x); return NULL; }
    tmp = (float *)malloc((size_t)tokens * hidden * sizeof(float));
    if (!tmp) { free(w); free(x); return NULL; }
    rmsnorm_t(tmp, x, w, tokens, hidden, eps);
    free(w); free(x);
    if (getenv("H3_TEXT_PROFILE"))
        fprintf(stderr, "TEXT PROFILE: load_bf16 %.3f s (%ld calls), linear_t %.3f s (%ld calls)\n",
                g_t_load, g_n_load, g_t_lin, g_n_lin);
    return tmp;
}
