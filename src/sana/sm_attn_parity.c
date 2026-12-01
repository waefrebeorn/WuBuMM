/* sm_attn_parity.c -- C11 gate for GatedSoftmaxAttention (Sana-Video 2.0 dense-anchor layers).
 *
 * Compares every internal stage against a capture taken from the module's real call site inside
 * _forward_attn_res_inference, so the input tensor is the one the model actually feeds it.
 *
 * Shapes are derived from the exported artifacts: hidden width from the projection bias, token count
 * from the reference output, head count from the softmax tensor (H*T*T), head_dim from C/H, and the
 * RoPE layout from the file size (the reference broadcasts a single table across heads).
 *
 * Usage: sm_attn_parity <bin_dir> [out.f32]
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "f32_io.h"
#include "softmax_attn.h"

int main(int argc, char **argv)
{
    if (argc < 2) {
        fprintf(stderr, "usage: %s <bin_dir> [out.f32]\n", argv[0]);
        return 2;
    }
    const char *dir = argv[1];

    f32_buf in, wqkv, wqn, wkn, wog, bog, wproj, bproj;
    f32_buf r_qn, r_kn, r_v, r_qr, r_kr, r_scores, r_probs, r_ctx, r_gate, r_gated, r_out;
    f64_buf rope;
    f32_buf *bufs[] = { &in, &wqkv, &wqn, &wkn, &wog, &bog, &wproj, &bproj,
                        &r_qn, &r_kn, &r_v, &r_qr, &r_kr, &r_scores, &r_probs, &r_ctx,
                        &r_gate, &r_gated, &r_out };
    for (size_t i = 0; i < sizeof(bufs) / sizeof(bufs[0]); ++i) memset(bufs[i], 0, sizeof(f32_buf));
    memset(&rope, 0, sizeof rope);
    f64_buf o_probs, o_ctx, o_gated, o_out;
    memset(&o_probs, 0, sizeof o_probs);
    memset(&o_ctx, 0, sizeof o_ctx);
    memset(&o_gated, 0, sizeof o_gated);
    memset(&o_out, 0, sizeof o_out);

    if (f32_read(dir, "attn_in.f32", &in) || f32_read(dir, "w_qkv.f32", &wqkv) ||
        f32_read(dir, "w_qnorm.f32", &wqn) || f32_read(dir, "w_knorm.f32", &wkn) ||
        f32_read(dir, "w_outgate.f32", &wog) || f32_read(dir, "b_outgate.f32", &bog) ||
        f32_read(dir, "w_proj.f32", &wproj) || f32_read(dir, "b_proj.f32", &bproj) ||
        f32_read(dir, "q_normed.f32", &r_qn) || f32_read(dir, "k_normed.f32", &r_kn) ||
        f32_read(dir, "v.f32", &r_v) || f32_read(dir, "q_rope.f32", &r_qr) ||
        f32_read(dir, "k_rope.f32", &r_kr) || f32_read(dir, "scores.f32", &r_scores) ||
        f32_read(dir, "probs.f32", &r_probs) || f32_read(dir, "ctx.f32", &r_ctx) ||
        f32_read(dir, "gate.f32", &r_gate) || f32_read(dir, "gated.f32", &r_gated) ||
        f32_read(dir, "out_ref.f32", &r_out) || f64_read(dir, "rope.f64", &rope)) {
        return 1;
    }

    /* Optional float64 oracle: absent is fine (falls back to fp32), present is decisive. */
    f64_read(dir, "probs_true.f64", &o_probs);
    f64_read(dir, "ctx_true.f64", &o_ctx);
    f64_read(dir, "gated_true.f64", &o_gated);
    f64_read(dir, "out_true.f64", &o_out);

    const size_t C = bproj.count;
    if (C == 0 || r_out.count % C != 0) { fprintf(stderr, "bad C\n"); return 1; }
    const size_t T = r_out.count / C;
    if (T == 0 || r_probs.count % (T * T) != 0) { fprintf(stderr, "bad probs\n"); return 1; }
    const size_t H = r_probs.count / (T * T);
    if (H == 0 || C % H != 0) { fprintf(stderr, "bad heads H=%zu C=%zu\n", H, C); return 1; }
    const size_t D = C / H;
    const size_t R = D / 2;
    if (D % 2 != 0 || T * R * 2 == 0 || rope.count % (T * R * 2) != 0) {
        fprintf(stderr, "bad head_dim/rope (D=%zu)\n", D);
        return 1;
    }
    const size_t rope_heads = rope.count / (T * R * 2);
    if (rope_heads != 1 && rope_heads != H) {
        fprintf(stderr, "bad rope_heads %zu (H=%zu)\n", rope_heads, H);
        return 1;
    }
    if (wqkv.count != 3 * C * C || wqn.count != C || wkn.count != C || wog.count != C * C ||
        bog.count != C || wproj.count != C * C || in.count != T * C ||
        r_qn.count != T * C || r_scores.count != H * T * T) {
        fprintf(stderr, "bad shapes (T=%zu C=%zu H=%zu)\n", T, C, H);
        return 1;
    }
    printf("T=%zu C=%zu heads=%zu dim=%zu rope_pairs=%zu rope_heads=%zu scale=1/%zu\n",
           T, C, H, D, R, rope_heads, D);

    sm_params p = { .w_qkv = wqkv.data, .w_qn = wqn.data, .w_kn = wkn.data,
                    .w_og = wog.data, .b_og = bog.data,
                    .w_proj = wproj.data, .b_proj = bproj.data,
                    .rope = rope.data, .T = T, .C = C, .H = H, .D = D, .R = R,
                    .rope_heads = rope_heads };
    sm_stages st;
    if (sm_forward(in.data, &p, &st) != 0) { fprintf(stderr, "sm_forward failed\n"); return 1; }

    printf("stage checks vs fp32 reference (informational where a float64 oracle exists):\n");
    int ok = 1;
    ok &= f32_gate("q_normed", st.qn, r_qn.data, T * C);
    ok &= f32_gate("k_normed", st.kn, r_kn.data, T * C);
    ok &= f32_gate("v", st.v, r_v.data, T * C);
    ok &= f32_gate("q_rope", st.qr, r_qr.data, T * C);
    ok &= f32_gate("k_rope", st.kr, r_kr.data, T * C);
    ok &= f32_gate("scores", st.scores, r_scores.data, H * T * T);
    ok &= f32_gate("gate", st.gate, r_gate.data, T * C);

    /* The softmax sits on a tensor spanning ~30 orders of magnitude, and the fp32 reference's own
     * rounding error there is 1.07e-06 -- above the 1e-6 line. Those stages are decided against the
     * float64 oracle instead; the fp32 numbers are printed for context only. */
    f32_info("probs", st.probs, r_probs.data, H * T * T);
    f32_info("ctx", st.ctx, r_ctx.data, T * C);
    f32_info("gated", st.gated, r_gated.data, T * C);
    f32_info("out", st.out, r_out.data, T * C);

    int have_oracle = (o_probs.count == H * T * T && o_ctx.count == T * C &&
                       o_gated.count == T * C && o_out.count == T * C);
    if (have_oracle) {
        printf("stage checks vs float64 oracle:\n");
        ok &= f64_gate("probs", st.probs, o_probs.data, H * T * T);
        ok &= f64_gate("ctx", st.ctx, o_ctx.data, T * C);
        ok &= f64_gate("gated", st.gated, o_gated.data, T * C);
        ok &= f64_gate("out", st.out, o_out.data, T * C);
    } else {
        printf("  (no float64 oracle present -- falling back to the fp32 reference)\n");
        ok &= f32_gate("probs", st.probs, r_probs.data, H * T * T);
        ok &= f32_gate("ctx", st.ctx, r_ctx.data, T * C);
        ok &= f32_gate("gated", st.gated, r_gated.data, T * C);
        ok &= f32_gate("out", st.out, r_out.data, T * C);
    }
    printf("%s\n", ok ? "SOFTMAX ATTN PARITY OK" : "SOFTMAX ATTN PARITY FAIL");

    if (argc >= 3) {
        FILE *fo = fopen(argv[2], "wb");
        if (fo) { fwrite(st.out, sizeof(float), T * C, fo); fclose(fo); printf("wrote C11 out -> %s\n", argv[2]); }
    }
    if (argc >= 4) {
        FILE *fp = fopen(argv[3], "wb");
        if (fp) { fwrite(st.probs, sizeof(float), H * T * T, fp); fclose(fp); printf("wrote C11 probs -> %s\n", argv[3]); }
    }

    sm_free(&st);
    for (size_t i = 0; i < sizeof(bufs) / sizeof(bufs[0]); ++i) f32_free(bufs[i]);
    f64_free(&rope);
    f64_free(&o_probs);
    f64_free(&o_ctx);
    f64_free(&o_gated);
    f64_free(&o_out);
    return ok ? 0 : 3;
}
