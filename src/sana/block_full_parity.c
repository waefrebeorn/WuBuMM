/* block_full_parity.c -- end-to-end C11 gate for one SanaVideo2Block (block 0, linear-attention layer).
 *
 * Composes the shared units rather than reimplementing them:
 *   norm.h/nn_ops.h -> LayerNorm, RMSNorm, linear
 *   gla.h           -> GatedLinearAttention   (verified standalone: 12/12 stages, rel_L2 3.2e-07)
 *   cross.h         -> MultiHeadCrossAttention (softmax over 300 text tokens)
 *   swiglu.h        -> SwiGLU feed-forward
 *
 * Block path (sana_video2_blocks.py:256-262, t.ndim <= 2):
 *   attn_input = t2i_modulate(norm1(x), shift_msa, scale_msa)
 *   x         += gate_msa * attn(attn_input, rotary_emb)
 *   x         += cross_attn(x, y)
 *   mlp_input  = t2i_modulate(norm2(x), shift_mlp, scale_mlp)
 *   x         += gate_mlp * mlp(mlp_input)
 *
 * Shapes are derived from the exported file sizes; `cross_heads` is the one quantity not recoverable
 * from tensor sizes, so it is read from meta.json instead of assumed.
 *
 * Usage: block_full_parity <bin_dir>
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cross.h"
#include "f32_io.h"
#include "gla.h"
#include "nn_ops.h"
#include "swiglu.h"

static int read_meta_int(const char *dir, const char *key, int *out)
{
    char path[1024];
    snprintf(path, sizeof(path), "%s/meta.json", dir);
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", path); return -1; }
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return -1; }
    long n = ftell(f);
    rewind(f);
    char *buf = (char *)malloc((size_t)n + 1);
    if (!buf) { fclose(f); return -1; }
    if (fread(buf, 1, (size_t)n, f) != (size_t)n) { free(buf); fclose(f); return -1; }
    buf[n] = '\0';
    fclose(f);

    char needle[64];
    snprintf(needle, sizeof(needle), "\"%s\"", key);
    char *p = strstr(buf, needle);
    int rc = -1;
    if (p) {
        p = strchr(p + strlen(needle), ':');
        if (p) { *out = atoi(p + 1); rc = 0; }
    }
    free(buf);
    if (rc != 0) fprintf(stderr, "meta.json missing %s\n", key);
    return rc;
}

static void modulate(const float *x, size_t T, size_t C, const float *shift, const float *scale,
                     float *out)
{
    for (size_t t = 0; t < T; ++t) {
        for (size_t c = 0; c < C; ++c) {
            size_t i = t * C + c;
            out[i] = x[i] * (1.0f + scale[c]) + shift[c];
        }
    }
}

int main(int argc, char **argv)
{
    if (argc < 2) {
        fprintf(stderr, "usage: %s <bin_dir>\n", argv[0]);
        return 2;
    }
    const char *dir = argv[1];

    f32_buf hidden, t0, ss, cond, rope_ignored;
    f32_buf w_qkv, w_qn, w_kn, w_beta, b_beta, w_og, b_og, w_on, w_aproj, b_aproj;
    f32_buf w_cq, b_cq, w_ckv, b_ckv, w_cproj, b_cproj, w_cqn, w_ckn;
    f32_buf w_gate, b_gate, w_up, b_up, w_down, b_down;
    f32_buf r_attn_in, r_attn_delta, r_h1, r_cross, r_h2, r_mlp_in, r_mlp_delta, r_ref;
    f64_buf rope;
    memset(&hidden, 0, sizeof hidden); memset(&t0, 0, sizeof t0); memset(&ss, 0, sizeof ss);
    memset(&cond, 0, sizeof cond); memset(&rope_ignored, 0, sizeof rope_ignored);
    memset(&w_qkv, 0, sizeof w_qkv); memset(&w_qn, 0, sizeof w_qn); memset(&w_kn, 0, sizeof w_kn);
    memset(&w_beta, 0, sizeof w_beta); memset(&b_beta, 0, sizeof b_beta);
    memset(&w_og, 0, sizeof w_og); memset(&b_og, 0, sizeof b_og); memset(&w_on, 0, sizeof w_on);
    memset(&w_aproj, 0, sizeof w_aproj); memset(&b_aproj, 0, sizeof b_aproj);
    memset(&w_cq, 0, sizeof w_cq); memset(&b_cq, 0, sizeof b_cq);
    memset(&w_ckv, 0, sizeof w_ckv); memset(&b_ckv, 0, sizeof b_ckv);
    memset(&w_cproj, 0, sizeof w_cproj); memset(&b_cproj, 0, sizeof b_cproj);
    memset(&w_cqn, 0, sizeof w_cqn); memset(&w_ckn, 0, sizeof w_ckn);
    memset(&w_gate, 0, sizeof w_gate); memset(&b_gate, 0, sizeof b_gate);
    memset(&w_up, 0, sizeof w_up); memset(&b_up, 0, sizeof b_up);
    memset(&w_down, 0, sizeof w_down); memset(&b_down, 0, sizeof b_down);
    memset(&r_attn_in, 0, sizeof r_attn_in); memset(&r_attn_delta, 0, sizeof r_attn_delta);
    memset(&r_h1, 0, sizeof r_h1); memset(&r_cross, 0, sizeof r_cross);
    memset(&r_h2, 0, sizeof r_h2); memset(&r_mlp_in, 0, sizeof r_mlp_in);
    memset(&r_mlp_delta, 0, sizeof r_mlp_delta); memset(&r_ref, 0, sizeof r_ref);
    memset(&rope, 0, sizeof rope);

    if (f32_read(dir, "hidden.f32", &hidden) || f32_read(dir, "t0.f32", &t0) ||
        f32_read(dir, "ss_table.f32", &ss) || f32_read(dir, "cond.f32", &cond) ||
        f32_read(dir, "w_qkv.f32", &w_qkv) || f32_read(dir, "w_qnorm.f32", &w_qn) ||
        f32_read(dir, "w_knorm.f32", &w_kn) || f32_read(dir, "w_beta.f32", &w_beta) ||
        f32_read(dir, "b_beta.f32", &b_beta) || f32_read(dir, "w_outgate.f32", &w_og) ||
        f32_read(dir, "b_outgate.f32", &b_og) || f32_read(dir, "w_onorm.f32", &w_on) ||
        f32_read(dir, "w_aproj.f32", &w_aproj) || f32_read(dir, "b_aproj.f32", &b_aproj) ||
        f32_read(dir, "w_cq.f32", &w_cq) || f32_read(dir, "b_cq.f32", &b_cq) ||
        f32_read(dir, "w_ckv.f32", &w_ckv) || f32_read(dir, "b_ckv.f32", &b_ckv) ||
        f32_read(dir, "w_cproj.f32", &w_cproj) || f32_read(dir, "b_cproj.f32", &b_cproj) ||
        f32_read(dir, "w_cqn.f32", &w_cqn) || f32_read(dir, "w_ckn.f32", &w_ckn) ||
        f32_read(dir, "w_gate.f32", &w_gate) || f32_read(dir, "b_gate.f32", &b_gate) ||
        f32_read(dir, "w_up.f32", &w_up) || f32_read(dir, "b_up.f32", &b_up) ||
        f32_read(dir, "w_down.f32", &w_down) || f32_read(dir, "b_down.f32", &b_down) ||
        f32_read(dir, "attn_in.f32", &r_attn_in) || f32_read(dir, "attn_delta.f32", &r_attn_delta) ||
        f32_read(dir, "h1.f32", &r_h1) || f32_read(dir, "cross_delta.f32", &r_cross) ||
        f32_read(dir, "h2.f32", &r_h2) || f32_read(dir, "mlp_input.f32", &r_mlp_in) ||
        f32_read(dir, "mlp_delta.f32", &r_mlp_delta) || f32_read(dir, "block_ref.f32", &r_ref) ||
        f64_read(dir, "rope.f64", &rope)) {
        return 1;
    }

    /* ---- shape derivation ---- */
    const size_t C = b_down.count;
    const size_t FF = b_gate.count;
    if (C == 0 || FF == 0 || r_ref.count % C != 0) { fprintf(stderr, "bad C/FF\n"); return 1; }
    const size_t T = r_ref.count / C;
    if (hidden.count != T * C || ss.count != 6 * C || t0.count != 6 * C) {
        fprintf(stderr, "bad hidden/ss/t0 (T=%zu C=%zu)\n", T, C);
        return 1;
    }
    const size_t cond_dim = w_ckv.count / (2 * C);
    if (cond_dim == 0 || cond.count % cond_dim != 0) { fprintf(stderr, "bad cond\n"); return 1; }
    const size_t S = cond.count / cond_dim;
    const size_t H = b_beta.count;
    if (H == 0 || C % H != 0) { fprintf(stderr, "bad attn heads\n"); return 1; }
    const size_t D = C / H;
    const size_t R = D / 2;
    if (D % 2 != 0 || T * R * 2 == 0 || rope.count % (T * R * 2) != 0) {
        fprintf(stderr, "bad head dim / rope\n");
        return 1;
    }
    const size_t rope_heads = rope.count / (T * R * 2);

    int cross_heads = 0;
    if (read_meta_int(dir, "cross_heads", &cross_heads) != 0) return 1;
    if (cross_heads <= 0 || C % (size_t)cross_heads != 0) {
        fprintf(stderr, "bad cross_heads %d for C=%zu\n", cross_heads, C);
        return 1;
    }
    const size_t cH = (size_t)cross_heads, cD = C / cH;

    printf("T=%zu C=%zu | attn H=%zu D=%zu rope_heads=%zu | cross H=%zu D=%zu | S=%zu cond_dim=%zu | FF=%zu\n",
           T, C, H, D, rope_heads, cH, cD, S, cond_dim, FF);

    /* ---- block forward ---- */
    float *mod = (float *)malloc(6 * C * sizeof(float));
    float *buf = (float *)calloc(T * C, sizeof(float));
    float *attn_in = (float *)calloc(T * C, sizeof(float));
    float *attn_delta = (float *)calloc(T * C, sizeof(float));
    float *h1 = (float *)calloc(T * C, sizeof(float));
    float *h2 = (float *)calloc(T * C, sizeof(float));
    float *mlp_in = (float *)calloc(T * C, sizeof(float));
    float *mlp_delta = (float *)calloc(T * C, sizeof(float));
    float *final = (float *)calloc(T * C, sizeof(float));
    if (!mod || !buf || !attn_in || !attn_delta || !h1 || !h2 || !mlp_in || !mlp_delta || !final) return 1;

    for (size_t i = 0; i < 6 * C; ++i) mod[i] = ss.data[i] + t0.data[i];
    const float *shift_msa = mod, *scale_msa = mod + C, *gate_msa = mod + 2 * C;
    const float *shift_mlp = mod + 3 * C, *scale_mlp = mod + 4 * C, *gate_mlp = mod + 5 * C;

    /* 1) attn sublayer */
    for (size_t t = 0; t < T; ++t) ln_row(hidden.data + t * C, C, 1e-6f, buf + t * C);
    modulate(buf, T, C, shift_msa, scale_msa, attn_in);

    gla_params gp = { .w_qkv = w_qkv.data, .w_qn = w_qn.data, .w_kn = w_kn.data,
                      .w_beta = w_beta.data, .b_beta = b_beta.data,
                      .w_og = w_og.data, .b_og = b_og.data, .w_on = w_on.data,
                      .w_proj = w_aproj.data, .b_proj = b_aproj.data,
                      .rope = rope.data, .s = { T, C, H, D, R, rope_heads } };
    gla_stages gs;
    if (gla_forward(attn_in, &gp, &gs) != 0) { fprintf(stderr, "gla_forward failed\n"); return 1; }
    for (size_t i = 0; i < T * C; ++i) attn_delta[i] = (float)((double)gate_msa[i % C] * (double)gs.out[i]);
    for (size_t i = 0; i < T * C; ++i) h1[i] = (float)((double)hidden.data[i] + (double)attn_delta[i]);

    /* 2) cross-attention */
    cross_params cp = { .w_q = w_cq.data, .b_q = b_cq.data, .w_kv = w_ckv.data, .b_kv = b_ckv.data,
                        .w_proj = w_cproj.data, .b_proj = b_cproj.data,
                        .w_qn = w_cqn.data, .w_kn = w_ckn.data,
                        .T = T, .S = S, .C = C, .H = cH, .D = cD };
    cross_stages cs;
    if (cross_forward(h1, cond.data, &cp, &cs) != 0) { fprintf(stderr, "cross_forward failed\n"); return 1; }
    for (size_t i = 0; i < T * C; ++i) h2[i] = (float)((double)h1[i] + (double)cs.out[i]);

    /* 3) mlp sublayer */
    for (size_t t = 0; t < T; ++t) ln_row(h2 + t * C, C, 1e-6f, buf + t * C);
    modulate(buf, T, C, shift_mlp, scale_mlp, mlp_in);

    swiglu_params sp = { .w_gate = w_gate.data, .b_gate = b_gate.data, .w_up = w_up.data,
                         .b_up = b_up.data, .w_down = w_down.data, .b_down = b_down.data,
                         .T = T, .C = C, .FF = FF };
    swiglu_stages sst;
    if (swiglu_forward(mlp_in, &sp, &sst) != 0) { fprintf(stderr, "swiglu failed\n"); return 1; }
    for (size_t i = 0; i < T * C; ++i) mlp_delta[i] = (float)((double)gate_mlp[i % C] * (double)sst.out[i]);
    for (size_t i = 0; i < T * C; ++i) final[i] = (float)((double)h2[i] + (double)mlp_delta[i]);

    /* ---- stage gates ---- */
    printf("stage checks vs reference:\n");
    int ok = 1;
    ok &= f32_gate("attn_in", attn_in, r_attn_in.data, T * C);
    ok &= f32_gate("attn_delta", attn_delta, r_attn_delta.data, T * C);
    ok &= f32_gate("h1", h1, r_h1.data, T * C);
    ok &= f32_gate("cross_delta", cs.out, r_cross.data, T * C);
    ok &= f32_gate("h2", h2, r_h2.data, T * C);
    ok &= f32_gate("mlp_input", mlp_in, r_mlp_in.data, T * C);
    ok &= f32_gate("mlp_delta", mlp_delta, r_mlp_delta.data, T * C);
    ok &= f32_gate("block_out", final, r_ref.data, T * C);

    printf("%s\n", ok ? "FULL BLOCK PARITY OK" : "FULL BLOCK PARITY FAIL");

    if (argc >= 3) {
        FILE *fo = fopen(argv[2], "wb");
        if (fo) { fwrite(final, sizeof(float), T * C, fo); fclose(fo); printf("wrote C11 block out -> %s\n", argv[2]); }
    }

    gla_free(&gs); cross_free(&cs); swiglu_free(&sst);
    free(mod); free(buf); free(attn_in); free(attn_delta); free(h1); free(h2);
    free(mlp_in); free(mlp_delta); free(final);
    f32_free(&hidden); f32_free(&t0); f32_free(&ss); f32_free(&cond);
    f32_free(&w_qkv); f32_free(&w_qn); f32_free(&w_kn); f32_free(&w_beta); f32_free(&b_beta);
    f32_free(&w_og); f32_free(&b_og); f32_free(&w_on); f32_free(&w_aproj); f32_free(&b_aproj);
    f32_free(&w_cq); f32_free(&b_cq); f32_free(&w_ckv); f32_free(&b_ckv);
    f32_free(&w_cproj); f32_free(&b_cproj); f32_free(&w_cqn); f32_free(&w_ckn);
    f32_free(&w_gate); f32_free(&b_gate); f32_free(&w_up); f32_free(&b_up);
    f32_free(&w_down); f32_free(&b_down);
    f32_free(&r_attn_in); f32_free(&r_attn_delta); f32_free(&r_h1); f32_free(&r_cross);
    f32_free(&r_h2); f32_free(&r_mlp_in); f32_free(&r_mlp_delta); f32_free(&r_ref);
    f32_free(&rope_ignored); f64_free(&rope);
    return ok ? 0 : 3;
}
