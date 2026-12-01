/* block_attn_parity.c -- fine-grained C11 gate for GatedLinearAttention alone.
 *
 * The diagnostic companion to block_full_parity: that gate proves the whole block, this one localises a
 * mismatch to a single internal stage (q_norm / rope / beta / key_value / onorm / ...).
 *
 * The arithmetic lives in gla.h -- there is exactly ONE implementation of GLA in this tree. This file
 * previously carried its own inline copy of the same math; two copies that must agree is a future bug,
 * so it was folded onto the shared header and re-verified at the same tolerance.
 *
 * Shapes come from the exported artifact: hidden width from the projection bias, tokens from the
 * reference output, heads from the beta bias, head_dim from the o_norm weight, rope layout from the
 * file size (the reference broadcasts one table across heads).
 *
 * Usage: block_attn_parity <bin_dir> [out.f32]
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "f32_io.h"
#include "gla.h"

int main(int argc, char **argv)
{
    if (argc < 2) {
        fprintf(stderr, "usage: %s <bin_dir> [out.f32]\n", argv[0]);
        return 2;
    }
    const char *dir = argv[1];

    f32_buf in, wqkv, wqn, wkn, wbeta, bbeta, wog, bog, won, wproj, bproj;
    f32_buf r_qn, r_kn, r_v, r_qr, r_kr, r_beta, r_kg, r_kv, r_pre, r_post, r_gated, r_out;
    f64_buf rope;
    f32_buf *bufs[] = { &in, &wqkv, &wqn, &wkn, &wbeta, &bbeta, &wog, &bog, &won, &wproj, &bproj,
                        &r_qn, &r_kn, &r_v, &r_qr, &r_kr, &r_beta, &r_kg, &r_kv, &r_pre, &r_post,
                        &r_gated, &r_out };
    for (size_t i = 0; i < sizeof(bufs) / sizeof(bufs[0]); ++i) memset(bufs[i], 0, sizeof(f32_buf));
    memset(&rope, 0, sizeof rope);

    if (f32_read(dir, "attn_in.f32", &in) || f32_read(dir, "w_qkv.f32", &wqkv) ||
        f32_read(dir, "w_qnorm.f32", &wqn) || f32_read(dir, "w_knorm.f32", &wkn) ||
        f32_read(dir, "w_beta.f32", &wbeta) || f32_read(dir, "b_beta.f32", &bbeta) ||
        f64_read(dir, "rope.f64", &rope) || f32_read(dir, "w_outgate.f32", &wog) ||
        f32_read(dir, "b_outgate.f32", &bog) || f32_read(dir, "w_onorm.f32", &won) ||
        f32_read(dir, "w_proj.f32", &wproj) || f32_read(dir, "b_proj.f32", &bproj) ||
        f32_read(dir, "q_normed.f32", &r_qn) || f32_read(dir, "k_normed.f32", &r_kn) ||
        f32_read(dir, "v.f32", &r_v) || f32_read(dir, "q_rope.f32", &r_qr) ||
        f32_read(dir, "k_rope.f32", &r_kr) || f32_read(dir, "beta.f32", &r_beta) ||
        f32_read(dir, "k_gated.f32", &r_kg) || f32_read(dir, "key_value.f32", &r_kv) ||
        f32_read(dir, "pre_onorm.f32", &r_pre) || f32_read(dir, "post_onorm.f32", &r_post) ||
        f32_read(dir, "gated.f32", &r_gated) || f32_read(dir, "out_ref.f32", &r_out)) {
        return 1;
    }

    const size_t C = bproj.count;
    if (C == 0 || r_out.count % C != 0) { fprintf(stderr, "bad C\n"); return 1; }
    const size_t T = r_out.count / C;
    const size_t H = bbeta.count;
    if (H == 0 || C % H != 0) { fprintf(stderr, "bad heads H=%zu C=%zu\n", H, C); return 1; }
    const size_t D = C / H;
    const size_t R = D / 2;
    if (won.count != D || D % 2 != 0) { fprintf(stderr, "bad head_dim %zu\n", won.count); return 1; }
    if (T * R * 2 == 0 || rope.count % (T * R * 2) != 0) { fprintf(stderr, "bad rope size\n"); return 1; }
    const size_t rope_heads = rope.count / (T * R * 2);
    if (rope_heads != 1 && rope_heads != H) {
        fprintf(stderr, "bad rope_heads %zu (H=%zu)\n", rope_heads, H);
        return 1;
    }
    if (wqkv.count != 3 * C * C || wqn.count != C || wkn.count != C || wbeta.count != H * C ||
        wog.count != C * C || bog.count != C || wproj.count != C * C || in.count != T * C) {
        fprintf(stderr, "bad weight shapes (T=%zu C=%zu H=%zu)\n", T, C, H);
        return 1;
    }
    printf("T=%zu C=%zu heads=%zu dim=%zu rope_pairs=%zu rope_heads=%zu\n", T, C, H, D, R, rope_heads);

    gla_params gp = { .w_qkv = wqkv.data, .w_qn = wqn.data, .w_kn = wkn.data,
                      .w_beta = wbeta.data, .b_beta = bbeta.data,
                      .w_og = wog.data, .b_og = bog.data, .w_on = won.data,
                      .w_proj = wproj.data, .b_proj = bproj.data,
                      .rope = rope.data, .s = { T, C, H, D, R, rope_heads } };
    gla_stages gs;
    if (gla_forward(in.data, &gp, &gs) != 0) { fprintf(stderr, "gla_forward failed\n"); return 1; }

    printf("stage checks vs reference:\n");
    int ok = 1;
    ok &= f32_gate("q_normed", gs.qn, r_qn.data, C * T);
    ok &= f32_gate("k_normed", gs.kn, r_kn.data, C * T);
    ok &= f32_gate("v", gs.v, r_v.data, C * T);
    ok &= f32_gate("q_rope", gs.qr, r_qr.data, C * T);
    ok &= f32_gate("k_rope", gs.kr, r_kr.data, C * T);
    ok &= f32_gate("beta", gs.beta, r_beta.data, H * T);
    ok &= f32_gate("k_gated", gs.kg, r_kg.data, C * T);
    ok &= f32_gate("key_value", gs.kv, r_kv.data, H * D * D);
    ok &= f32_gate("pre_onorm", gs.pre, r_pre.data, H * D * T);
    ok &= f32_gate("post_onorm", gs.post, r_post.data, H * D * T);
    ok &= f32_gate("gated", gs.gated, r_gated.data, T * C);
    ok &= f32_gate("out", gs.out, r_out.data, T * C);
    printf("%s\n", ok ? "BLOCK-ATTN PARITY OK" : "BLOCK-ATTN PARITY FAIL");

    if (argc >= 3) {
        FILE *fo = fopen(argv[2], "wb");
        if (fo) { fwrite(gs.out, sizeof(float), T * C, fo); fclose(fo); printf("wrote C11 out -> %s\n", argv[2]); }
    }

    gla_free(&gs);
    for (size_t i = 0; i < sizeof(bufs) / sizeof(bufs[0]); ++i) f32_free(bufs[i]);
    f64_free(&rope);
    return ok ? 0 : 3;
}
