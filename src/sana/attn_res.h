/* attn_res.h -- BlockAttentionResidual.attend_buffer (Sana-Video 2.0).
 *
 * The inference path never calls a whole block: it calls attn/mlp sublayers whose input `hidden` is this
 * aggregator's output, mixed over a buffer of completed groups plus the in-progress group. Getting this
 * wrong would leave every per-block gate green while the model output was wrong.
 *
 *   values / keys : (n, batch, T, C), keys already RMS-normalised over channels by the caller
 *   query         : (C,)  -- projection.weight.squeeze(0)
 *   logits        : sum_d query[d] * keys[j][b][t][d]     (a scalar per source, per token)
 *   weights       : softmax over the source axis j      (NOT over tokens)
 *   out           : sum_j weights[j] * values[j]          (per token, per channel)
 *
 * DepthRMSNorm is parameter-free and normalises over the hidden dim with eps 1e-6, so applying it to a
 * single partial block is well-defined -- it does not collapse the key to a sign.
 */
#ifndef WUBU_SANA_ATTN_RES_H
#define WUBU_SANA_ATTN_RES_H

#include <math.h>
#include <stdlib.h>
#include <string.h>

/* weights_out may be NULL; when provided it receives (n, batch, T). Returns 0 on success. */
F32_IO_UNUSED static int ar_attend(const float *query, const float *values, const float *keys,
                                   size_t batch, size_t T, size_t n, size_t C,
                                   float *weights_out, float *out)
{
    if (!query || !values || !keys || !out || n == 0 || T == 0 || C == 0) return -1;

    double *logits = (double *)calloc(n, sizeof(double));
    if (!logits) return -1;

    for (size_t b = 0; b < batch; ++b) {
        for (size_t t = 0; t < T; ++t) {
            const size_t bt = (b * T + t) * C;
            double maxv = -INFINITY;
            for (size_t j = 0; j < n; ++j) {
                const float *k = keys + (j * batch * T + b * T + t) * C;
                double acc = 0.0;
                for (size_t d = 0; d < C; ++d) acc += (double)query[d] * (double)k[d];
                logits[j] = acc;
                if (acc > maxv) maxv = acc;
            }
            double sum = 0.0;
            for (size_t j = 0; j < n; ++j) {
                logits[j] = exp(logits[j] - maxv);
                sum += logits[j];
            }
            for (size_t j = 0; j < n; ++j) {
                logits[j] /= sum;
                if (weights_out) weights_out[j * batch * T + b * T + t] = (float)logits[j];
            }
            for (size_t d = 0; d < C; ++d) {
                double acc = 0.0;
                for (size_t j = 0; j < n; ++j) {
                    acc += logits[j] * (double)values[(j * batch * T + b * T + t) * C + d];
                }
                out[bt + d] = (float)acc;
            }
        }
    }
    free(logits);
    return 0;
}

#endif /* WUBU_SANA_ATTN_RES_H */
