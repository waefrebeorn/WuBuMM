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



/* ---- resident weight arena -------------------------------------------------------------
 * The first working version uploaded each conv's weights through its own staged submit, one
 * per conv, inside the step loop. Measured with the dispatch timers, that was the dominant
 * cost: 96.8 ms for a 128x128 frame of which ~30 ms was GPU wait and ~58 ms was weight
 * uploads. The whole TAE is 9.79 MB of weights, so it fits in one buffer many times over.
 *
 * So: pack every tensor once into a single arena, upload it in one pass before the loop, and
 * hand each conv a view (same VkBuffer, different offset/size - the buffer struct is public
 * precisely to allow this). Nothing is transferred during the step loop.
 */
typedef struct {
    size_t woff[3], boff[3], soff;
    size_t wbytes[3], bbytes[3], sbytes;
} resident_t;

static void plan_resident(const tae_t *t, resident_t *r, size_t *total) {
    size_t cur = 0;
    const int n = tae_num_steps(t);
    for (int i = 0; i < n; i++) {
        tae_step_t s2;
        resident_t *e = &r[i];
        memset(e, 0, sizeof(*e));
        e->soff = (size_t)-1;
        for (int j = 0; j < 3; j++) { e->woff[j] = (size_t)-1; e->boff[j] = (size_t)-1; }
        if (tae_get_step(t, i, &s2) != 0) continue;

        if (s2.kind == TAE_STEP_CONV) {
            e->wbytes[0] = (size_t)s2.ci * (size_t)s2.co * (size_t)s2.k * (size_t)s2.k * sizeof(float);
            if (e->wbytes[0]) { e->woff[0] = cur; cur += e->wbytes[0]; }
            if (s2.b[0]) { e->bbytes[0] = (size_t)s2.co * sizeof(float); e->boff[0] = cur; cur += e->bbytes[0]; }
        } else if (s2.kind == TAE_STEP_BLOCK) {
            for (int j = 0; j < 3; j++) {
                e->wbytes[j] = (size_t)s2.cci[j] * (size_t)s2.cco[j] * 9u * sizeof(float);
                if (e->wbytes[j]) { e->woff[j] = cur; cur += e->wbytes[j]; }
                if (s2.b[j]) { e->bbytes[j] = (size_t)s2.cco[j] * sizeof(float); e->boff[j] = cur; cur += e->bbytes[j]; }
            }
            if (s2.skip) {
                e->sbytes = (size_t)s2.ci * (size_t)s2.co * sizeof(float);
                e->soff = cur; cur += e->sbytes;
            }
        }
    }
    *total = cur;
}

static wubumm_vk_buf_t view_of(const wubumm_vk_buf_t *arena, size_t off, size_t bytes) {
    wubumm_vk_buf_t v = *arena;
    v.offset = off;
    v.size = bytes ? bytes : 4u;   /* a zero-size descriptor is invalid; 4 bytes is harmless */
    return v;
}

int tae_gpu_decode(wubumm_vk_ctx_t *ctx, const tae_t *t,
                   const float *latent, int h, int w,
                   float *out, char *err, size_t errsz) {
    if (!ctx || !t || !latent || !out || h <= 0 || w <= 0)
        return fail(err, errsz, "bad arguments");

    const size_t cap = tae_scratch_elems(t, h, w);
    if (cap == 0) return fail(err, errsz, "could not size the scratch planes");

    const int n_steps = tae_num_steps(t);

    wubumm_vk_buf_t *A = wubumm_vk_buf_create(ctx, cap * sizeof(float), 0);
    wubumm_vk_buf_t *B = wubumm_vk_buf_create(ctx, cap * sizeof(float), 0);
    wubumm_vk_buf_t *C = wubumm_vk_buf_create(ctx, cap * sizeof(float), 0);
    wubumm_vk_buf_t *S = wubumm_vk_buf_create(ctx, cap * sizeof(float), 0);
    wubumm_vk_buf_t *DM = wubumm_vk_buf_create(ctx, sizeof(float), 0);
    if (!A || !B || !C || !S || !DM)
        return fail(err, errsz, "device buffer allocation failed");

    /* one arena holds every weight and bias in the chain; see the note above plan_resident */
    resident_t *res = calloc((size_t)n_steps, sizeof(resident_t));
    if (!res) return fail(err, errsz, "out of memory for the resident plan");
    size_t arena_bytes = 0;
    plan_resident(t, res, &arena_bytes);

    wubumm_vk_buf_t *ARENA = wubumm_vk_buf_create(ctx, arena_bytes ? arena_bytes : 4u, 0);
    if (!ARENA) { free(res); return fail(err, errsz, "weight arena allocation failed"); }

    /* begin BEFORE the first add: upload_batch_add is a silent no-op when no batch is open,
     * and calling it first produced an all-zero frame with no error at all. */
    wubumm_vk_upload_batch_begin(ctx);
    const float zero = 0.0f;
    wubumm_vk_upload_batch_add(ctx, DM, &zero, sizeof(zero));

    /* Upload every weight and bias once, before the step loop. This is the change that
     * removes the ~58 ms of per-conv staging that dominated the first working version. */
    {
        float *skpack = NULL;
        size_t skcap = 0;
        for (int i = 0; i < n_steps; i++) {
            tae_step_t s2;
            const resident_t *e = &res[i];
            if (tae_get_step(t, i, &s2) != 0) continue;

            if (s2.kind == TAE_STEP_CONV) {
                if (e->woff[0] != (size_t)-1) {
                    wubumm_vk_buf_t v = view_of(ARENA, e->woff[0], e->wbytes[0]);
                    wubumm_vk_upload_batch_add(ctx, &v, s2.w[0], e->wbytes[0]);
                }
                if (e->boff[0] != (size_t)-1) {
                    wubumm_vk_buf_t v = view_of(ARENA, e->boff[0], e->bbytes[0]);
                    wubumm_vk_upload_batch_add(ctx, &v, s2.b[0], e->bbytes[0]);
                }
            } else if (s2.kind == TAE_STEP_BLOCK) {
                for (int j = 0; j < 3; j++) {
                    if (e->woff[j] != (size_t)-1) {
                        wubumm_vk_buf_t v = view_of(ARENA, e->woff[j], e->wbytes[j]);
                        wubumm_vk_upload_batch_add(ctx, &v, s2.w[j], e->wbytes[j]);
                    }
                    if (e->boff[j] != (size_t)-1) {
                        wubumm_vk_buf_t v = view_of(ARENA, e->boff[j], e->bbytes[j]);
                        wubumm_vk_upload_batch_add(ctx, &v, s2.b[j], e->bbytes[j]);
                    }
                }
                if (e->soff != (size_t)-1 && s2.skip) {
                    const size_t need = (size_t)s2.ci * (size_t)s2.co;
                    if (need > skcap) {
                        float *g = realloc(skpack, need * sizeof(float));
                        if (!g) { free(skpack); free(res); return fail(err, errsz, "out of memory for the skip repack"); }
                        skpack = g; skcap = need;
                    }
                    /* [co][ci] -> [tap][co] with one tap, i.e. the 1x1 conv kernel's layout */
                    for (int o = 0; o < s2.co; o++)
                        for (int c = 0; c < s2.ci; c++)
                            skpack[(size_t)c * (size_t)s2.co + (size_t)o] =
                                s2.skip[(size_t)o * (size_t)s2.ci + (size_t)c];
                    wubumm_vk_buf_t v = view_of(ARENA, e->soff, e->sbytes);
                    wubumm_vk_upload_batch_add(ctx, &v, skpack, e->sbytes);
                }
            }
        }
        free(skpack);
    }


    /* TAE_TRACE mirrors the CPU's per-module checksums so the two sequences can be diffed to
     * find the first divergent step instead of guessing at the whole frame. */
    const int trace = getenv("TAE_TRACE") != NULL;
    /* Fused ReLU is OPT-IN. Five interleaved A/B rounds put it at 50.6 ms median against 49.6
     * for the separate dispatch - indistinguishable, i.e. saving 12 of 96 dispatches is below
     * this machine's noise floor for a 128x128 frame. It stays available because it is not
     * slower and may matter where dispatch cost is a larger share, but it is not a default
     * until something measures it as a win. (L88) */
    const int fuse = getenv("H3_TAE_FUSE") != NULL;
    float *tracebuf = trace ? malloc(cap * sizeof(float)) : NULL;

    /* Trace mode downloads after every step, which requires a submit per step, so it runs
     * unbatched. The normal path records the whole chain into one command buffer. */
    wubumm_vk_batch_t *batch = trace ? NULL : wubumm_vk_batch_begin(ctx);
    if (!trace && !batch) { free(tracebuf); free(res); return fail(err, errsz, "could not open a dispatch batch"); }

    int cur_ch = tae_in_channels(t);
    int cur_h = h, cur_w = w;
    wubumm_vk_buf_t *cur = A, *nxt = B, *third = C;

    /* Everything the chain needs goes up in ONE staged submit. Forty-odd individual uploads,
     * each with its own fence wait, cost ~1.4 ms apiece and were the bulk of the first
     * version's 96 ms for a frame whose GPU work is ~30 ms. */
    wubumm_vk_upload_batch_add(ctx, cur, latent,
                               (size_t)cur_ch * (size_t)h * (size_t)w * sizeof(float));
    wubumm_vk_upload_batch_flush(ctx);   /* one submit for the latent and every weight */

    const int n = tae_num_steps(t);
    for (int i = 0; i < n; i++) {
        tae_step_t s;
        if (tae_get_step(t, i, &s) != 0) {
            free(tracebuf); free(res);
            return fail(err, errsz, "could not read a chain step");
        }
        const size_t plane = (size_t)cur_h * (size_t)cur_w;
        const size_t nch = (size_t)cur_ch * plane;
        int rc = 0;

        switch (s.kind) {
        case TAE_STEP_CLAMP:
            rc = wubumm_vk_tae_ops(batch, ctx, nxt, cur, DM, TAE_OP_CLAMP,
                                  (uint32_t)nch, 0, 0, 0);
            if (rc == 0) { wubumm_vk_buf_t *q = cur; cur = nxt; nxt = q; }
            break;

        case TAE_STEP_RELU:
            rc = wubumm_vk_tae_ops(batch, ctx, nxt, cur, DM, TAE_OP_RELU,
                                  (uint32_t)nch, 0, 0, 0);
            if (rc == 0) { wubumm_vk_buf_t *q = cur; cur = nxt; nxt = q; }
            break;

        case TAE_STEP_UPSAMPLE:
            rc = wubumm_vk_tae_ops(batch, ctx, nxt, cur, DM, TAE_OP_UPSAMPLE, 0,
                                  (uint32_t)cur_ch, (uint32_t)cur_h, (uint32_t)cur_w);
            if (rc == 0) {
                cur_h *= 2; cur_w *= 2;
                wubumm_vk_buf_t *q = cur; cur = nxt; nxt = q;
            }
            break;

        case TAE_STEP_CONV: {
            wubumm_vk_buf_t wv = view_of(ARENA, res[i].woff[0], res[i].wbytes[0]);
            wubumm_vk_buf_t bv = view_of(ARENA, res[i].boff[0], res[i].bbytes[0]);
            rc = wubumm_vk_tae_conv(batch, ctx, nxt, cur, &wv, &bv, s.ci, s.co, s.k, cur_h, cur_w,
                               s.b[0] != NULL, 0u, NULL);
            if (rc == 0) {
                cur_ch = s.co;
                wubumm_vk_buf_t *q = cur; cur = nxt; nxt = q;
            }
            break;
        }

        case TAE_STEP_BLOCK: {
            /* Skip first: the convs below rotate buffers and would destroy the block input. */
            if (s.skip) {
                wubumm_vk_buf_t sv = view_of(ARENA, res[i].soff, res[i].sbytes);
                rc = wubumm_vk_tae_conv(batch, ctx, S, cur, &sv, DM, s.ci, s.co, 1, cur_h, cur_w, 0, 0u, NULL);
            } else {
                rc = wubumm_vk_tae_ops(batch, ctx, S, cur, DM, TAE_OP_COPY,
                                      (uint32_t)((size_t)s.co * plane), 0, 0, 0);
            }
            if (rc != 0) break;

            for (int j = 0; j < 3 && rc == 0; j++) {
                /* each conv has its own shape: conv 0 is ci->co, convs 1 and 2 are co->co */
                wubumm_vk_buf_t wv = view_of(ARENA, res[i].woff[j], res[i].wbytes[j]);
                wubumm_vk_buf_t bv = view_of(ARENA, res[i].boff[j], res[i].bbytes[j]);
                int fused = 0;
                /* convs 1 and 2 are followed by a ReLU; ask for it in-kernel so the chain does
                 * not pay a second dispatch over the whole plane for it */
                const uint32_t want = (j < 2 && fuse) ? 1u : 0u;
                rc = wubumm_vk_tae_conv(batch, ctx, nxt, cur, &wv, &bv, s.cci[j], s.cco[j], 3,
                                   cur_h, cur_w, s.b[j] != NULL, want, &fused);
                if (rc != 0) break;
                { wubumm_vk_buf_t *q = cur; cur = nxt; nxt = q; }

                if (j < 2 && !fused) {
                    /* only when the selected kernel could not fold it in (a fallback shape) */
                    rc = wubumm_vk_tae_ops(batch, ctx, cur, cur, DM, TAE_OP_RELU,
                                          (uint32_t)((size_t)s.co * plane), 0, 0, 0);
                }
            }
            if (rc != 0) break;

            /* fuse: relu(conv3_out + skip) */
            rc = wubumm_vk_tae_ops(batch, ctx, nxt, cur, S, TAE_OP_ADD_RELU,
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
            char msg[160];
            snprintf(msg, sizeof(msg), "step %d (kind %d) failed with %d", i, s.kind, rc);
            return fail(err, errsz, msg);
        }
        (void)third;
    }

    if (batch) {
        if (wubumm_vk_batch_submit(batch) != 0) {
            free(tracebuf); free(res);
            return fail(err, errsz, "batched submit failed");
        }
        batch = NULL;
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
        free(tracebuf); free(res);
        return fail(err, errsz, msg);
    }
    if (n_out != expect) {
        free(tracebuf); free(res);
        return fail(err, errsz, "output element count mismatch");
    }

    wubumm_vk_buf_download(ctx, cur, out, n_out * sizeof(float));
    free(tracebuf);
    free(res);
    return 0;
}
