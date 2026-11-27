/* tae_gpu.c — drive the whole TAE-H3 decoder chain on Vulkan.
 *
 * The CPU decoder in tae_decode.c is the oracle; this walks the same module list through
 * tae_get_step() and issues the kernels that were each verified individually. The sequencing
 * here is the part no per-kernel test could cover, which is why this exists as a comparison
 * against the CPU frame rather than as "the kernels passed, so we are done".
 *
 * Buffer discipline: three scratch planes (A, B, C) rotate, plus S which holds a block's skip
 * for the duration of that block. Every kernel writes to a buffer other than its input, so
 * there is no storage aliasing to reason about. The one exception is the ReLU immediately after
 * each block conv: it is applied in place, which is safe because the op shader reads a[i] and
 * writes o[i] for the same i with no cross-invocation dependence.
 *
 * Kernel choice per conv:
 *   ci%8==0 && co%8==0 && k==3  -> tiled8  (fastest, 852 GFLOPS measured)
 *   co%4==0 && k==3             -> tiled
 *   otherwise                   -> plain   (the final 64->3 layer and every 1x1 skip)
 */
#include "tae_gpu.h"

#include <stdint.h>

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define TAE_OP_RELU     0u
#define TAE_OP_CLAMP    1u
#define TAE_OP_UPSAMPLE 2u
#define TAE_OP_ADD      3u
#define TAE_OP_ADD_RELU 4u
#define TAE_OP_COPY     5u

static int fail(char *err, size_t errsz, const char *msg) {
    if (err && errsz) snprintf(err, errsz, "%s", msg);
    return -1;
}

/* Largest weight block any conv in the chain will need, and largest bias. */
static void chain_weight_sizes(const tae_t *t, size_t *wmax, size_t *bmax) {
    *wmax = 1; *bmax = 1;
    const int n = tae_num_steps(t);
    for (int i = 0; i < n; i++) {
        tae_step_t s;
        if (tae_get_step(t, i, &s) != 0) continue;
        if (s.kind == TAE_STEP_CONV) {
            const size_t w = (size_t)s.ci * (size_t)s.co * (size_t)s.k * (size_t)s.k;
            if (w > *wmax) *wmax = w;
            if ((size_t)s.co > *bmax) *bmax = (size_t)s.co;
        } else if (s.kind == TAE_STEP_BLOCK) {
            for (int j = 0; j < 3; j++) {
                const size_t w = (size_t)s.cci[j] * (size_t)s.cco[j] * 9u;
                if (w > *wmax) *wmax = w;
            }
            const size_t sk = (size_t)s.ci * (size_t)s.co;
            if (sk > *wmax) *wmax = sk;
            if ((size_t)s.co > *bmax) *bmax = (size_t)s.co;
        }
    }
}

static int conv_dispatch(wubumm_vk_ctx_t *ctx, wubumm_vk_buf_t *out, wubumm_vk_buf_t *in,
                         wubumm_vk_buf_t *wb, wubumm_vk_buf_t *bb, wubumm_vk_buf_t *dummy,
                         int ci, int co, int k, int h, int w, int has_bias) {
    const uint32_t uci = (uint32_t)ci, uco = (uint32_t)co, uk = (uint32_t)k;
    const uint32_t uh = (uint32_t)h, uw = (uint32_t)w, ub = has_bias ? 1u : 0u;
    wubumm_vk_buf_t *bias = has_bias ? bb : dummy;

    if (k == 3 && (ci % 8) == 0 && (co % 8) == 0)
        return wubumm_vk_conv2d_tae_tiled8(ctx, out, in, wb, bias, uci, uco, uk, uh, uw, ub);
    if (k == 3 && (co % 4) == 0)
        return wubumm_vk_conv2d_tae_tiled(ctx, out, in, wb, bias, uci, uco, uk, uh, uw, ub);
    return wubumm_vk_conv2d_tae(ctx, out, in, wb, bias, uci, uco, uk, uh, uw, ub);
}

int tae_gpu_decode(wubumm_vk_ctx_t *ctx, const tae_t *t,
                   const float *latent, int h, int w,
                   float *out, char *err, size_t errsz) {
    if (!ctx || !t || !latent || !out || h <= 0 || w <= 0)
        return fail(err, errsz, "bad arguments");

    const size_t cap = tae_scratch_elems(t, h, w);
    if (cap == 0) return fail(err, errsz, "could not size the scratch planes");

    size_t wmax = 1, bmax = 1;
    chain_weight_sizes(t, &wmax, &bmax);

    wubumm_vk_buf_t *A = wubumm_vk_buf_create(ctx, cap * sizeof(float), 0);
    wubumm_vk_buf_t *B = wubumm_vk_buf_create(ctx, cap * sizeof(float), 0);
    wubumm_vk_buf_t *C = wubumm_vk_buf_create(ctx, cap * sizeof(float), 0);
    wubumm_vk_buf_t *S = wubumm_vk_buf_create(ctx, cap * sizeof(float), 0);
    wubumm_vk_buf_t *WB = wubumm_vk_buf_create(ctx, wmax * sizeof(float), 0);
    wubumm_vk_buf_t *BB = wubumm_vk_buf_create(ctx, bmax * sizeof(float), 0);
    wubumm_vk_buf_t *DM = wubumm_vk_buf_create(ctx, sizeof(float), 0);
    if (!A || !B || !C || !S || !WB || !BB || !DM)
        return fail(err, errsz, "device buffer allocation failed");

    const float zero = 0.0f;
    wubumm_vk_buf_upload(ctx, DM, &zero, sizeof(zero));

    /* host scratch for repacking the block skip from [co][ci] to [tap][co] */
    float *skip_packed = NULL;

    /* TAE_TRACE mirrors the CPU's per-module checksums so the two sequences can be diffed to
     * find the first divergent step instead of guessing at the whole frame. */
    const int trace = getenv("TAE_TRACE") != NULL;
    float *tracebuf = trace ? malloc(cap * sizeof(float)) : NULL;

    int cur_ch = tae_in_channels(t);
    int cur_h = h, cur_w = w;
    wubumm_vk_buf_t *cur = A, *nxt = B, *third = C;

    /* upload/download are void in this API: there is no error to test, so failure shows up as
     * a wrong result at the comparison gate rather than as a return code here. */
    wubumm_vk_buf_upload(ctx, cur, latent,
                         (size_t)cur_ch * (size_t)h * (size_t)w * sizeof(float));

    const int n = tae_num_steps(t);
    for (int i = 0; i < n; i++) {
        tae_step_t s;
        if (tae_get_step(t, i, &s) != 0) {
            free(skip_packed);
            return fail(err, errsz, "could not read a chain step");
        }
        const size_t plane = (size_t)cur_h * (size_t)cur_w;
        const size_t nch = (size_t)cur_ch * plane;
        int rc = 0;

        switch (s.kind) {
        case TAE_STEP_CLAMP:
            rc = wubumm_vk_tae_op(ctx, nxt, cur, DM, TAE_OP_CLAMP,
                                  (uint32_t)nch, 0, 0, 0);
            if (rc == 0) { wubumm_vk_buf_t *q = cur; cur = nxt; nxt = q; }
            break;

        case TAE_STEP_RELU:
            rc = wubumm_vk_tae_op(ctx, nxt, cur, DM, TAE_OP_RELU,
                                  (uint32_t)nch, 0, 0, 0);
            if (rc == 0) { wubumm_vk_buf_t *q = cur; cur = nxt; nxt = q; }
            break;

        case TAE_STEP_UPSAMPLE:
            rc = wubumm_vk_tae_op(ctx, nxt, cur, DM, TAE_OP_UPSAMPLE, 0,
                                  (uint32_t)cur_ch, (uint32_t)cur_h, (uint32_t)cur_w);
            if (rc == 0) {
                cur_h *= 2; cur_w *= 2;
                wubumm_vk_buf_t *q = cur; cur = nxt; nxt = q;
            }
            break;

        case TAE_STEP_CONV: {
            const size_t wbytes = (size_t)s.ci * (size_t)s.co * (size_t)s.k * (size_t)s.k
                                * sizeof(float);
            wubumm_vk_buf_upload(ctx, WB, s.w[0], wbytes);
            if (s.b[0]) wubumm_vk_buf_upload(ctx, BB, s.b[0], (size_t)s.co * sizeof(float));
            rc = conv_dispatch(ctx, nxt, cur, WB, BB, DM, s.ci, s.co, s.k, cur_h, cur_w, s.b[0] != NULL);
            if (rc == 0) {
                cur_ch = s.co;
                wubumm_vk_buf_t *q = cur; cur = nxt; nxt = q;
            }
            break;
        }

        case TAE_STEP_BLOCK: {
            /* Skip first: the convs below rotate buffers and would destroy the block input. */
            if (s.skip) {
                if (!skip_packed) {
                    skip_packed = malloc((size_t)s.ci * (size_t)s.co * sizeof(float));
                    if (!skip_packed) {
                        return fail(err, errsz, "out of memory for the skip repack");
                    }
                }
                /* [co][ci] -> [tap][co] with a single tap: the 1x1 conv kernel's layout */
                for (int o = 0; o < s.co; o++)
                    for (int c = 0; c < s.ci; c++)
                        skip_packed[(size_t)c * (size_t)s.co + (size_t)o] =
                            s.skip[(size_t)o * (size_t)s.ci + (size_t)c];
                wubumm_vk_buf_upload(ctx, WB, skip_packed, (size_t)s.ci * (size_t)s.co * sizeof(float));
                rc = conv_dispatch(ctx, S, cur, WB, BB, DM, s.ci, s.co, 1, cur_h, cur_w, 0);
            } else {
                rc = wubumm_vk_tae_op(ctx, S, cur, DM, TAE_OP_COPY,
                                      (uint32_t)((size_t)s.co * plane), 0, 0, 0);
            }
            if (rc != 0) break;

            for (int j = 0; j < 3 && rc == 0; j++) {
                /* each conv has its own shape: conv 0 is ci->co, convs 1 and 2 are co->co */
                const size_t jw = (size_t)s.cci[j] * (size_t)s.cco[j] * 9u * sizeof(float);
                wubumm_vk_buf_upload(ctx, WB, s.w[j], jw);
                if (s.b[j]) wubumm_vk_buf_upload(ctx, BB, s.b[j], (size_t)s.cco[j] * sizeof(float));
                rc = conv_dispatch(ctx, nxt, cur, WB, BB, DM, s.cci[j], s.cco[j], 3,
                                   cur_h, cur_w, s.b[j] != NULL);
                if (rc != 0) break;
                { wubumm_vk_buf_t *q = cur; cur = nxt; nxt = q; }

                if (j < 2) {   /* ReLU after conv 1 and 2 only; conv 3 feeds the fuse */
                    rc = wubumm_vk_tae_op(ctx, cur, cur, DM, TAE_OP_RELU,
                                          (uint32_t)((size_t)s.co * plane), 0, 0, 0);
                }
            }
            if (rc != 0) break;

            /* fuse: relu(conv3_out + skip) */
            rc = wubumm_vk_tae_op(ctx, nxt, cur, S, TAE_OP_ADD_RELU,
                                  (uint32_t)((size_t)s.co * plane), 0, 0, 0);
            if (rc == 0) {
                cur_ch = s.co;
                wubumm_vk_buf_t *q = cur; cur = nxt; nxt = q;
            }
            break;
        }

        default:
            rc = -1;
            break;
        }

        if (trace && tracebuf) {
            wubumm_vk_wait(ctx);
            wubumm_vk_buf_download(ctx, cur, tracebuf, (size_t)cur_ch * plane * sizeof(float));
            double sum = 0.0, amax = 0.0;
            const size_t tn = (size_t)cur_ch * plane;
            for (size_t q = 0; q < tn; q++) {
                sum += tracebuf[q];
                if (fabs((double)tracebuf[q]) > amax) amax = fabs((double)tracebuf[q]);
            }
            fprintf(stderr, "GPU-TRACE %2d kind=%d %dx%d ch=%d n=%zu sum=%.6f absmax=%.6f\n",
                    i, s.kind, cur_w, cur_h, cur_ch, tn, sum, amax);
        }

        if (rc != 0) {
            free(tracebuf);
            free(skip_packed);
            char msg[160];
            snprintf(msg, sizeof(msg), "step %d (kind %d) failed with %d", i, s.kind, rc);
            return fail(err, errsz, msg);
        }
        (void)third;
    }

    wubumm_vk_wait(ctx);

    const int out_ch = tae_out_channels(t);
    const int ratio = tae_upsample_ratio(t);
    const size_t n_out = (size_t)out_ch * (size_t)(h * ratio) * (size_t)(w * ratio);
    const size_t expect = (size_t)cur_ch * (size_t)cur_h * (size_t)cur_w;

    if (cur_ch != out_ch || cur_h != h * ratio || cur_w != w * ratio) {
        char msg[200];
        snprintf(msg, sizeof(msg),
                 "chain ended at %dx%dx%d, expected %dx%dx%d (steps and buffer rotation disagree)",
                 cur_ch, cur_h, cur_w, out_ch, h * ratio, w * ratio);
        free(skip_packed);
        return fail(err, errsz, msg);
    }
    if (n_out != expect) {
        free(skip_packed);
        return fail(err, errsz, "output element count mismatch");
    }

    wubumm_vk_buf_download(ctx, cur, out, n_out * sizeof(float));
    free(tracebuf);
    free(skip_packed);
    return 0;
}
