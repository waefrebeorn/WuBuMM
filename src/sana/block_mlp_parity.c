/* block_mlp_parity.c -- C11 gate for SanaVideo2Block.forward_mlp_sublayer (block 0).
 *
 * Exact math, from diffusion/model/nets/sana_video2_blocks.py + sana_blocks.py:
 *   mod       = scale_shift_table[None] + t0.reshape(B, 6, C)      -> chunk(6) -> [3]=shift_mlp,
 *                                                                   [4]=scale_mlp, [5]=gate_mlp
 *   normed    = LayerNorm(hidden, eps=1e-6, elementwise_affine=False)
 *   mlp_input = normed * (1 + scale_mlp) + shift_mlp               (t2i_modulate)
 *   mlp_out   = down_proj( silu(gate_proj(mlp_input)) * up_proj(mlp_input) )
 *   delta     = gate_mlp * mlp_out
 *
 * Gate discipline: accumulation is double, which is at least as accurate as the reference's fp32
 * BLAS, so a mismatch means a real bug. The tolerance is fixed here and must never be relaxed to
 * make the gate pass.
 *
 * Usage: block_mlp_parity <bin_dir>
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "f32_io.h"
#include "nn_ops.h"

#define LN_EPS 1e-6

NN_MAYBE_UNUSED static void linear_ref_only(const float *in, size_t tokens, size_t in_f, const float *w, const float *b,
                   size_t out_f, float *out)
{
    for (size_t t = 0; t < tokens; ++t) {
        const float *x = in + t * in_f;
        for (size_t o = 0; o < out_f; ++o) {
            const float *wr = w + o * in_f;
            double acc = 0.0;
            for (size_t i = 0; i < in_f; ++i) {
                acc += (double)x[i] * (double)wr[i];
            }
            out[t * out_f + o] = (float)(acc + (double)b[o]);
        }
    }
}

static int report(const char *label, const float *got, const float *ref, size_t n)
{
    double cos, max_abs, mean_abs;
    f32_compare(got, ref, n, &cos, &max_abs, &mean_abs);

    /* Scale-aware error: absolute thresholds are meaningless across tensors whose magnitudes differ
     * by orders (hidden ~O(1), delta std 45). Relative L2 is the honest measure of agreement, and
     * fp32 accumulation over K terms carries ~eps*sqrt(K) relative error, so 1e-6 is tight but
     * reachable for a double accumulator. */
    double num = 0.0, den = 0.0, max_rel = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double d = (double)got[i] - (double)ref[i];
        num += d * d;
        den += (double)ref[i] * (double)ref[i];
        double mag = fabs((double)ref[i]);
        if (mag > 1e-12) {
            double rel = fabs(d) / mag;
            if (rel > max_rel) max_rel = rel;
        }
    }
    double rel_l2 = (den > 0.0) ? sqrt(num / den) : 0.0;

    int ok = (cos >= 0.999999 && rel_l2 <= 1e-6);
    printf("  %-10s cos=%.9f rel_L2=%.3e max_abs=%.3e mean_abs=%.3e  %s\n",
           label, cos, rel_l2, max_abs, mean_abs, ok ? "ok" : "FAIL");
    return ok;
}

int main(int argc, char **argv)
{
    if (argc < 2) {
        fprintf(stderr, "usage: %s <bin_dir>\n", argv[0]);
        return 2;
    }
    const char *dir = argv[1];

    f32_buf hidden, t0, ss, wg, bg, wu, bu, wd, bd, ref_normed, ref_in, ref_out, ref_delta;
    memset(&hidden, 0, sizeof hidden); memset(&t0, 0, sizeof t0); memset(&ss, 0, sizeof ss);
    memset(&wg, 0, sizeof wg); memset(&bg, 0, sizeof bg); memset(&wu, 0, sizeof wu);
    memset(&bu, 0, sizeof bu); memset(&wd, 0, sizeof wd); memset(&bd, 0, sizeof bd);
    memset(&ref_normed, 0, sizeof ref_normed); memset(&ref_in, 0, sizeof ref_in);
    memset(&ref_out, 0, sizeof ref_out); memset(&ref_delta, 0, sizeof ref_delta);

    if (f32_read(dir, "hidden.f32", &hidden) || f32_read(dir, "t0.f32", &t0) ||
        f32_read(dir, "ss_table.f32", &ss) || f32_read(dir, "w_gate.f32", &wg) ||
        f32_read(dir, "b_gate.f32", &bg) || f32_read(dir, "w_up.f32", &wu) ||
        f32_read(dir, "b_up.f32", &bu) || f32_read(dir, "w_down.f32", &wd) ||
        f32_read(dir, "b_down.f32", &bd) || f32_read(dir, "normed.f32", &ref_normed) ||
        f32_read(dir, "mlp_input.f32", &ref_in) || f32_read(dir, "mlp_out.f32", &ref_out) ||
        f32_read(dir, "delta_ref.f32", &ref_delta)) {
        return 1;
    }

    /* Shape derivation from file sizes; refuse on any inconsistency.
     * b_down has one entry per hidden channel (down_proj maps FF -> C);
     * b_gate has one entry per FF channel (gate_proj maps C -> FF). */
    const size_t C = bd.count;
    const size_t FF = bg.count;
    if (C == 0 || FF == 0 || ss.count != 6 * C || t0.count != 6 * C || ref_delta.count % C != 0) {
        fprintf(stderr, "bad shape: C=%zu FF=%zu ss=%zu t0=%zu ref=%zu\n",
                C, FF, ss.count, t0.count, ref_delta.count);
        return 1;
    }
    const size_t tokens = ref_delta.count / C;
    if (hidden.count != tokens * C) {
        fprintf(stderr, "hidden %zu != tokens*C %zu\n", hidden.count, tokens * C);
        return 1;
    }
    if (wg.count != FF * C || wu.count != FF * C || bu.count != FF ||
        wd.count != C * FF || ref_in.count != tokens * C || ref_out.count != tokens * C ||
        ref_normed.count != tokens * C) {
        fprintf(stderr, "bad FF=%zu (wg=%zu wu=%zu wd=%zu bu=%zu)\n",
                FF, wg.count, wu.count, wd.count, bu.count);
        return 1;
    }
    printf("tokens=%zu C=%zu FF=%zu\n", tokens, C, FF);

    /* modulation: ss and t0 are both (6, C) for a single batch element. */
    const float *shift = NULL, *scale = NULL, *gate = NULL;
    float *mod = (float *)malloc(6 * C * sizeof(float));
    float *normed = (float *)malloc(tokens * C * sizeof(float));
    float *mlp_in = (float *)malloc(tokens * C * sizeof(float));
    float *g_proj = (float *)malloc(tokens * FF * sizeof(float));
    float *u_proj = (float *)malloc(tokens * FF * sizeof(float));
    float *act    = (float *)malloc(tokens * FF * sizeof(float));
    float *mlp_out = (float *)malloc(tokens * C * sizeof(float));
    float *delta   = (float *)malloc(tokens * C * sizeof(float));
    if (!mod || !normed || !mlp_in || !g_proj || !u_proj || !act || !mlp_out || !delta) return 1;

    for (size_t i = 0; i < 6 * C; ++i) {
        mod[i] = ss.data[i] + t0.data[i];
    }
    shift = mod + 3 * C;
    scale = mod + 4 * C;
    gate  = mod + 5 * C;

    /* LayerNorm without affine, biased variance. */
    for (size_t t = 0; t < tokens; ++t) {
        const float *x = hidden.data + t * C;
        double sum = 0.0;
        for (size_t c = 0; c < C; ++c) sum += (double)x[c];
        double mean = sum / (double)C;
        double var = 0.0;
        for (size_t c = 0; c < C; ++c) {
            double d = (double)x[c] - mean;
            var += d * d;
        }
        var /= (double)C;
        double inv = 1.0 / sqrt(var + LN_EPS);
        for (size_t c = 0; c < C; ++c) {
            normed[t * C + c] = (float)(((double)x[c] - mean) * inv);
        }
    }

    for (size_t t = 0; t < tokens; ++t) {
        for (size_t c = 0; c < C; ++c) {
            size_t i = t * C + c;
            mlp_in[i] = normed[i] * (1.0f + scale[c]) + shift[c];
        }
    }

    linear(mlp_in, tokens, C, wg.data, bg.data, FF, g_proj);
    linear(mlp_in, tokens, C, wu.data, bu.data, FF, u_proj);
    for (size_t i = 0; i < tokens * FF; ++i) {
        double g = g_proj[i];
        double s = g / (1.0 + exp(-g));          /* SiLU */
        act[i] = (float)(s * (double)u_proj[i]);
    }
    linear(act, tokens, FF, wd.data, bd.data, C, mlp_out);
    for (size_t i = 0; i < tokens * C; ++i) {
        delta[i] = gate[i % C] * mlp_out[i];
    }

    printf("stage checks vs reference:\n");
    int ok = 1;
    ok &= report("normed", normed, ref_normed.data, tokens * C);
    ok &= report("mlp_input", mlp_in, ref_in.data, tokens * C);
    ok &= report("mlp_out", mlp_out, ref_out.data, tokens * C);
    ok &= report("delta", delta, ref_delta.data, tokens * C);

    printf("%s\n", ok ? "BLOCK-MLP PARITY OK" : "BLOCK-MLP PARITY FAIL");

    /* Optional: dump our delta so an independent float64 recomputation can adjudicate which side of a
     * mismatch is the accurate one. */
    if (argc >= 3) {
        FILE *fo = fopen(argv[2], "wb");
        if (!fo) {
            fprintf(stderr, "cannot write %s\n", argv[2]);
            ok = 0;
        } else {
            size_t wrote = fwrite(delta, sizeof(float), tokens * C, fo);
            fclose(fo);
            if (wrote != tokens * C) {
                fprintf(stderr, "short write %zu/%zu\n", wrote, tokens * C);
                ok = 0;
            } else {
                printf("wrote C11 delta -> %s\n", argv[2]);
            }
        }
    }

    free(mod); free(normed); free(mlp_in); free(g_proj); free(u_proj); free(act);
    free(mlp_out); free(delta);
    f32_free(&hidden); f32_free(&t0); f32_free(&ss); f32_free(&wg); f32_free(&bg);
    f32_free(&wu); f32_free(&bu); f32_free(&wd); f32_free(&bd); f32_free(&ref_normed);
    f32_free(&ref_in); f32_free(&ref_out); f32_free(&ref_delta);
    return ok ? 0 : 3;
}
