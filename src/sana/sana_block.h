/* sana_block.h -- one Sana-Video 2.0 block, loaded from a state_dict export.
 *
 * The two attention variants share parameter names (attn.qkv / attn.proj / attn.output_gate /
 * attn.q_norm / attn.k_norm); the softmax blocks simply have no beta_proj and no o_norm. Dispatch is
 * therefore by presence, and the head geometry is derived from the exported RoPE table (pairs R gives
 * D = 2R, hence H = C/D) rather than from a name or an assumption:
 *
 *   GLA      R=64  -> D=128 -> H=20   (blocks 0,1,2,4,5,6 ...)
 *   softmax  R=128 -> D=256 -> H=10   (blocks 3,7,11,...)
 *
 * This mirrors forward_attn_sublayer / forward_mlp_sublayer, which return deltas without accumulating:
 *   attn_delta = gate_msa * attn(modulate(ln1(hidden)))      + cross_attn(hidden + that)
 *   mlp_delta  = gate_mlp * mlp(modulate(ln2(hidden)))
 */
#ifndef WUBU_SANA_BLOCK_H
#define WUBU_SANA_BLOCK_H

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "f32_io.h"
#include "nn_ops.h"
#include "gla.h"
#include "softmax_attn.h"
#include "cross.h"
#include "swiglu.h"

#define SB_LN_EPS  1e-6f
#define SB_KEY_EPS 1e-6f   /* DepthRMSNorm: parameter-free, over channels */

typedef struct {
    int        is_gla;
    size_t     T, C, H, D, R, rope_heads, FF, S, cond_dim, cH, cD;
    f32_buf    ss, w_qkv, w_qn, w_kn, w_beta, b_beta, w_og, b_og, w_on, w_proj, b_proj;
    f32_buf    w_cq, b_cq, w_ckv, b_ckv, w_cproj, b_cproj, w_cqn, w_ckn;
    f32_buf    w_gate, b_gate, w_up, b_up, w_down, b_down;
    f64_buf    rope;
    const float *t0;        /* (6, C), shared across blocks; supplied by the driver */
} sb_block;

/* "attn.qkv.weight" -> "attn__qkv__weight.f32" */
F32_IO_UNUSED static int sb_read_key(const char *dir, const char *key, f32_buf *out)
{
    char name[192];
    size_t j = 0;
    for (const char *p = key; *p && j < sizeof(name) - 8; ++p) {
        if (*p == '.') { name[j++] = '_'; name[j++] = '_'; }
        else            name[j++] = *p;
    }
    name[j] = '\0';
    strcat(name, ".f32");
    return f32_read(dir, name, out);
}

F32_IO_UNUSED static int sb_exists(const char *dir, const char *name)
{
    char path[1024];
    snprintf(path, sizeof path, "%s/%s", dir, name);
    FILE *f = fopen(path, "rb");
    if (!f) return 0;
    fclose(f);
    return 1;
}

F32_IO_UNUSED static void sb_free(sb_block *b)
{
    f32_free(&b->ss); f32_free(&b->w_qkv); f32_free(&b->w_qn); f32_free(&b->w_kn);
    f32_free(&b->w_beta); f32_free(&b->b_beta); f32_free(&b->w_og); f32_free(&b->b_og);
    f32_free(&b->w_on); f32_free(&b->w_proj); f32_free(&b->b_proj);
    f32_free(&b->w_cq); f32_free(&b->b_cq); f32_free(&b->w_ckv); f32_free(&b->b_ckv);
    f32_free(&b->w_cproj); f32_free(&b->b_cproj); f32_free(&b->w_cqn); f32_free(&b->w_ckn);
    f32_free(&b->w_gate); f32_free(&b->b_gate); f32_free(&b->w_up); f32_free(&b->b_up);
    f32_free(&b->w_down); f32_free(&b->b_down); f64_free(&b->rope);
    memset(b, 0, sizeof *b);
}

/* Loads one block. Shapes: C is required; S/cond_dim describe the conditioning; T/FF come from files. */
F32_IO_UNUSED static int sb_load(sb_block *b, const char *dir, size_t T, size_t C, size_t S,
                                 size_t cond_dim, const float *t0)
{
    memset(b, 0, sizeof *b);
    b->t0 = t0;
    b->T = T; b->C = C; b->S = S; b->cond_dim = cond_dim;

    /* mangling doubles dots only: "attn.beta_proj.weight" -> "attn__beta_proj__weight.f32".
     * Probe existence first so a softmax block (which legitimately has no beta_proj) does not print a
     * spurious "cannot open" line from the shared f32_read. */
    b->is_gla = sb_exists(dir, "attn__beta_proj__weight.f32");
    if (b->is_gla) {
        if (f32_read(dir, "attn__beta_proj__weight.f32", &b->w_beta) != 0) return -1;
    }
    if (!b->is_gla) memset(&b->w_beta, 0, sizeof b->w_beta);

    int bad = 0;
    bad |= sb_read_key(dir, "scale_shift_table", &b->ss);
    bad |= sb_read_key(dir, "attn.qkv.weight", &b->w_qkv);
    bad |= sb_read_key(dir, "attn.q_norm.weight", &b->w_qn);
    bad |= sb_read_key(dir, "attn.k_norm.weight", &b->w_kn);
    bad |= sb_read_key(dir, "attn.proj.weight", &b->w_proj);
    bad |= sb_read_key(dir, "attn.proj.bias", &b->b_proj);
    bad |= sb_read_key(dir, "attn.output_gate.weight", &b->w_og);
    bad |= sb_read_key(dir, "attn.output_gate.bias", &b->b_og);
    if (b->is_gla) {
        bad |= sb_read_key(dir, "attn.beta_proj.bias", &b->b_beta);
        bad |= sb_read_key(dir, "attn.o_norm.weight", &b->w_on);
    }
    bad |= sb_read_key(dir, "cross_attn.q_linear.weight", &b->w_cq);
    bad |= sb_read_key(dir, "cross_attn.q_linear.bias", &b->b_cq);
    bad |= sb_read_key(dir, "cross_attn.kv_linear.weight", &b->w_ckv);
    bad |= sb_read_key(dir, "cross_attn.kv_linear.bias", &b->b_ckv);
    bad |= sb_read_key(dir, "cross_attn.proj.weight", &b->w_cproj);
    bad |= sb_read_key(dir, "cross_attn.proj.bias", &b->b_cproj);
    bad |= sb_read_key(dir, "cross_attn.q_norm.weight", &b->w_cqn);
    bad |= sb_read_key(dir, "cross_attn.k_norm.weight", &b->w_ckn);
    bad |= sb_read_key(dir, "mlp.gate_proj.weight", &b->w_gate);
    bad |= sb_read_key(dir, "mlp.gate_proj.bias", &b->b_gate);
    bad |= sb_read_key(dir, "mlp.up_proj.weight", &b->w_up);
    bad |= sb_read_key(dir, "mlp.up_proj.bias", &b->b_up);
    bad |= sb_read_key(dir, "mlp.down_proj.weight", &b->w_down);
    bad |= sb_read_key(dir, "mlp.down_proj.bias", &b->b_down);
    bad |= f64_read(dir, "rope.f64.real", &b->rope);
    if (bad) { fprintf(stderr, "sb_load: missing file(s) under %s\n", dir); return -1; }

    b->FF = b->b_gate.count;
    if (b->ss.count != 6 * C || b->b_down.count != C || b->FF == 0) {
        fprintf(stderr, "sb_load: bad C/FF/ss\n");
        return -1;
    }
    /* R from the RoPE table: count = T * R * 2 (real/imag) * rope_heads, and rope_heads == 1 here.
     * T is not yet known to this function, so it is supplied by the driver as b->T before load. */
    if (b->T == 0 || b->rope.count % (2 * b->T) != 0) {
        fprintf(stderr, "sb_load: T must be set before loading (rope layout needs it)\n");
        return -1;
    }
    b->R = b->rope.count / (2 * b->T);
    b->rope_heads = 1;
    b->D = 2 * b->R;
    if (b->D == 0 || C % b->D != 0) { fprintf(stderr, "sb_load: C=%zu not divisible by D=%zu\n", C, b->D); return -1; }
    b->H = C / b->D;
    return 0;
}

/* Parameter-free RMS over channels -- DepthRMSNorm, used to build the AttnRes key buffer. */
F32_IO_UNUSED static void sb_key_norm(const float *x, size_t T, size_t C, float *out)
{
    for (size_t t = 0; t < T; ++t) {
        const float *row = x + t * C;
        double acc = 0.0;
        for (size_t c = 0; c < C; ++c) acc += (double)row[c] * (double)row[c];
        const double inv = 1.0 / sqrt(acc / (double)C + (double)SB_KEY_EPS);
        for (size_t c = 0; c < C; ++c) out[t * C + c] = (float)((double)row[c] * inv);
    }
}

F32_IO_UNUSED static void sb_modulate(const float *x, size_t T, size_t C,
                                      const float *shift, const float *scale, float *out)
{
    for (size_t t = 0; t < T; ++t) {
        for (size_t c = 0; c < C; ++c) {
            const size_t i = t * C + c;
            out[i] = (float)(((double)x[i] * (1.0 + (double)scale[c])) + (double)shift[c]);
        }
    }
}

/* attn_delta + cross_delta, i.e. exactly what forward_attn_sublayer returns. */
F32_IO_UNUSED static int sb_attn_delta(const sb_block *b, const float *hidden, const float *cond,
                                       float *out, float *attn_only, float *cross_only)
{
    const size_t T = b->T, C = b->C;
    float *mod = (float *)malloc(6 * C * sizeof(float));
    float *ln = (float *)malloc(T * C * sizeof(float));
    float *attn_in = (float *)malloc(T * C * sizeof(float));
    float *attn_delta = (float *)malloc(T * C * sizeof(float));
    float *h1 = (float *)malloc(T * C * sizeof(float));
    if (!mod || !ln || !attn_in || !attn_delta || !h1) { free(mod); free(ln); free(attn_in); free(attn_delta); free(h1); return -1; }

    for (size_t i = 0; i < 6 * C; ++i) mod[i] = (float)((double)b->ss.data[i] + (double)b->t0[i]);
    const float *shift = mod, *scale = mod + C, *gate = mod + 2 * C;

    for (size_t t = 0; t < T; ++t) ln_row(hidden + t * C, C, SB_LN_EPS, ln + t * C);
    sb_modulate(ln, T, C, shift, scale, attn_in);

    int rc;
    if (b->is_gla) {
        gla_params gp = { .w_qkv = b->w_qkv.data, .w_qn = b->w_qn.data, .w_kn = b->w_kn.data,
                          .w_beta = b->w_beta.data, .b_beta = b->b_beta.data,
                          .w_og = b->w_og.data, .b_og = b->b_og.data, .w_on = b->w_on.data,
                          .w_proj = b->w_proj.data, .b_proj = b->b_proj.data,
                          .rope = b->rope.data, .s = { T, C, b->H, b->D, b->R, b->rope_heads } };
        gla_stages gs;
        rc = gla_forward(attn_in, &gp, &gs);
        if (rc == 0) {
            for (size_t i = 0; i < T * C; ++i) attn_delta[i] = (float)((double)gate[i % C] * (double)gs.out[i]);
            gla_free(&gs);
        }
    } else {
        sm_params sp = { .w_qkv = b->w_qkv.data, .w_qn = b->w_qn.data, .w_kn = b->w_kn.data,
                         .w_og = b->w_og.data, .b_og = b->b_og.data,
                         .w_proj = b->w_proj.data, .b_proj = b->b_proj.data,
                         .rope = b->rope.data, .T = T, .C = C, .H = b->H, .D = b->D, .R = b->R,
                         .rope_heads = b->rope_heads };
        sm_stages ss;
        rc = sm_forward(attn_in, &sp, &ss);
        if (rc == 0) {
            for (size_t i = 0; i < T * C; ++i) attn_delta[i] = (float)((double)gate[i % C] * (double)ss.out[i]);
            sm_free(&ss);
        }
    }
    if (rc != 0) { free(mod); free(ln); free(attn_in); free(attn_delta); free(h1); return -1; }

    if (attn_only) memcpy(attn_only, attn_delta, T * C * sizeof(float));
    for (size_t i = 0; i < T * C; ++i) h1[i] = (float)((double)hidden[i] + (double)attn_delta[i]);

    cross_params cp = { .w_q = b->w_cq.data, .b_q = b->b_cq.data, .w_kv = b->w_ckv.data, .b_kv = b->b_ckv.data,
                        .w_proj = b->w_cproj.data, .b_proj = b->b_cproj.data,
                        .w_qn = b->w_cqn.data, .w_kn = b->w_ckn.data,
                        .T = T, .S = b->S, .C = C, .H = b->cH, .D = b->cD };
    cross_stages cs;
    rc = cross_forward(h1, cond, &cp, &cs);
    if (rc == 0) {
        if (cross_only) memcpy(cross_only, cs.out, T * C * sizeof(float));
        for (size_t i = 0; i < T * C; ++i)
            out[i] = (float)((double)attn_delta[i] + (double)cs.out[i]);
        cross_free(&cs);
    }

    free(mod); free(ln); free(attn_in); free(attn_delta); free(h1);
    return rc;
}

/* gate_mlp * mlp(modulate(ln2(hidden))), i.e. forward_mlp_sublayer. */
F32_IO_UNUSED static int sb_mlp_delta(const sb_block *b, const float *hidden, float *out)
{
    const size_t T = b->T, C = b->C;
    float *mod = (float *)malloc(6 * C * sizeof(float));
    float *ln = (float *)malloc(T * C * sizeof(float));
    float *mlp_in = (float *)malloc(T * C * sizeof(float));
    if (!mod || !ln || !mlp_in) { free(mod); free(ln); free(mlp_in); return -1; }

    for (size_t i = 0; i < 6 * C; ++i) mod[i] = (float)((double)b->ss.data[i] + (double)b->t0[i]);
    const float *shift = mod + 3 * C, *scale = mod + 4 * C, *gate = mod + 5 * C;

    for (size_t t = 0; t < T; ++t) ln_row(hidden + t * C, C, SB_LN_EPS, ln + t * C);
    sb_modulate(ln, T, C, shift, scale, mlp_in);

    swiglu_params sp = { .w_gate = b->w_gate.data, .b_gate = b->b_gate.data, .w_up = b->w_up.data,
                         .b_up = b->b_up.data, .w_down = b->w_down.data, .b_down = b->b_down.data,
                         .T = T, .C = C, .FF = b->FF };
    swiglu_stages st;
    int rc = swiglu_forward(mlp_in, &sp, &st);
    if (rc == 0) {
        for (size_t i = 0; i < T * C; ++i) out[i] = (float)((double)gate[i % C] * (double)st.out[i]);
        swiglu_free(&st);
    }
    free(mod); free(ln); free(mlp_in);
    return rc;
}

#endif /* WUBU_SANA_BLOCK_H */
