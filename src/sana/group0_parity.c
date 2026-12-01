/* group0_parity.c -- replay block group 0 (blocks 0..7) through the real AttnRes inference path.
 *
 * This is the first gate that crosses block boundaries. Every previous gate proved a unit in isolation;
 * this one proves the wiring the model actually uses:
 *
 *   values[0] = x, keys[0] = key_norm(x);  active = 1
 *   for block i in 0..7:
 *       hidden_attn = attend(q_attn, values, keys, active, partial)   # partial set from block 1 onward
 *       partial    += attn_sublayer(hidden_attn)                      # attn_delta + cross_delta
 *       hidden_mlp  = attend(q_mlp,  values, keys, active, partial)
 *       partial    += mlp_sublayer(hidden_mlp)
 *   values[1] = partial   -> must equal the captured group_out (std 135.26, max 5943.6)
 *
 * Blocks 3 and 7 are GatedSoftmaxAttention, the rest GatedLinearAttention, so this also proves the two
 * attention variants compose when driven from the same buffer.
 *
 * All inputs come from ref_activations/group0 (self-contained): x, t0, cond, q_{attn,mlp,final},
 * group_out, and per-block state_dict weights plus per-block reference stage outputs.
 *
 * Usage: group0_parity <group0_dir>
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "f32_io.h"
#include "attn_res.h"
#include "sana_block.h"

#define NBUF 6   /* block_count + 2; group 0 needs at most 2 live sources */

static int read_meta_int(const char *dir, const char *key, int *out)
{
    char path[512];
    snprintf(path, sizeof path, "%s/meta.json", dir);
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", path); return -1; }
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *buf = (char *)malloc((size_t)n + 1);
    if (!buf) { fclose(f); return -1; }
    if (fread(buf, 1, (size_t)n, f) != (size_t)n) { free(buf); fclose(f); return -1; }
    buf[n] = '\0';
    fclose(f);
    char needle[64];
    snprintf(needle, sizeof needle, "\"%s\"", key);
    char *p = strstr(buf, needle);
    int rc = -1;
    if (p) { p = strchr(p + strlen(needle), ':'); if (p) { *out = atoi(p + 1); rc = 0; } }
    free(buf);
    if (rc != 0) fprintf(stderr, "meta.json missing %s\n", key);
    return rc;
}

int main(int argc, char **argv)
{
    setvbuf(stdout, NULL, _IONBF, 0);   /* keep output through a crash */
    if (argc < 2) { fprintf(stderr, "usage: %s <group0_dir>\n", argv[0]); return 2; }
    const char *dir = argv[1];

    int tokens = 0, channels = 0, cond_tokens = 0, cond_dim = 0, cross_heads = 0;
    if (read_meta_int(dir, "tokens", &tokens) || read_meta_int(dir, "channels", &channels) ||
        read_meta_int(dir, "cond_tokens", &cond_tokens) || read_meta_int(dir, "cond_dim", &cond_dim) ||
        read_meta_int(dir, "cross_heads", &cross_heads)) {
        return 1;
    }
    const size_t T = (size_t)tokens, C = (size_t)channels;
    const size_t S = (size_t)cond_tokens, CD = (size_t)cond_dim;
    const size_t cH = (size_t)cross_heads, cD = C / cH;
    if (C % cH != 0) { fprintf(stderr, "bad cross_heads\n"); return 1; }

    f32_buf x, ref_group, ref_block[NBUF];
    f32_buf t0, cond, q_attn, q_mlp, q_final;
    memset(&x, 0, sizeof x); memset(&ref_group, 0, sizeof ref_group);
    memset(&t0, 0, sizeof t0); memset(&cond, 0, sizeof cond);
    memset(&q_attn, 0, sizeof q_attn); memset(&q_mlp, 0, sizeof q_mlp);
    memset(&q_final, 0, sizeof q_final);

    if (f32_read(dir, "x.f32", &x) || f32_read(dir, "group_out.f32", &ref_group) ||
        f32_read(dir, "t0.f32", &t0) || f32_read(dir, "cond.f32", &cond) ||
        f32_read(dir, "q_attn.f32", &q_attn) || f32_read(dir, "q_mlp.f32", &q_mlp) ||
        f32_read(dir, "q_final.f32", &q_final)) {
        return 1;
    }
    if (x.count != T * C || ref_group.count != T * C || t0.count != 6 * C ||
        cond.count != S * CD || q_attn.count != C || q_mlp.count != C) {
        fprintf(stderr, "bad capture shapes\n");
        return 1;
    }

    float *values = (float *)calloc(NBUF * T * C, sizeof(float));
    float *keys = (float *)calloc(NBUF * T * C, sizeof(float));
    float *hidden = (float *)calloc(T * C, sizeof(float));
    float *delta = (float *)calloc(T * C, sizeof(float));
    float *partial = (float *)calloc(T * C, sizeof(float));
    float *attn_only = (float *)calloc(T * C, sizeof(float));
    float *cross_only = (float *)calloc(T * C, sizeof(float));
    if (!attn_only || !cross_only) { fprintf(stderr, "oom\n"); return 1; }
    if (!values || !keys || !hidden || !delta || !partial) { fprintf(stderr, "oom\n"); return 1; }

    memcpy(values, x.data, T * C * sizeof(float));
    sb_key_norm(values, T, C, keys);
    size_t active = 1;
    int have_partial = 0;
    int ok = 1;

    printf("replaying 8 blocks | T=%zu C=%zu S=%zu cond_dim=%zu | cross H=%zu D=%zu\n", T, C, S, CD, cH, cD);

    for (size_t i = 0; i < 8; ++i) {
        char bdir[512];
        snprintf(bdir, sizeof bdir, "%s/block%02zu", dir, i);

        sb_block b;
        if (sb_load(&b, bdir, T, C, S, CD, t0.data) != 0) { fprintf(stderr, "sb_load failed for block %zu\n", i); return 1; }
        b.cH = cH; b.cD = cD;

        /* --- attn sublayer --- */
        size_t n = active;
        if (have_partial) {
            memcpy(values + active * T * C, partial, T * C * sizeof(float));
            sb_key_norm(partial, T, C, keys + active * T * C);
            n = active + 1;
        }
        if (ar_attend(q_attn.data, values, keys, 1, T, n, C, NULL, hidden) != 0) { fprintf(stderr, "attend failed\n"); return 1; }

        f32_buf r_hidden_attn, r_delta_attn, r_hidden_mlp, r_delta_mlp;
        memset(&r_hidden_attn, 0, sizeof r_hidden_attn); memset(&r_delta_attn, 0, sizeof r_delta_attn);
        memset(&r_hidden_mlp, 0, sizeof r_hidden_mlp); memset(&r_delta_mlp, 0, sizeof r_delta_mlp);
        if (f32_read(bdir, "hidden_attn.f32", &r_hidden_attn) || f32_read(bdir, "delta_attn.f32", &r_delta_attn) ||
            f32_read(bdir, "hidden_mlp.f32", &r_hidden_mlp) || f32_read(bdir, "delta_mlp.f32", &r_delta_mlp)) {
            return 1;
        }

        char label[64];
        snprintf(label, sizeof label, "b%zu.attn_in", i);
        ok &= f32_gate(label, hidden, r_hidden_attn.data, T * C);

        if (sb_attn_delta(&b, hidden, cond.data, delta, attn_only, cross_only) != 0) { fprintf(stderr, "attn_delta failed\n"); return 1; }
        /* argv[1]=group0 dir, argv[2]=optional dump dir, argv[3]=optional block index to dump */
        size_t dump_blk = (argc >= 4) ? (size_t)strtoul(argv[3], NULL, 10) : 0u;
        if (argc >= 3 && i == dump_blk) {
            char dp[512];
            snprintf(dp, sizeof dp, "%s/c11_attn_input.f32", argv[2]);
            FILE *f1 = fopen(dp, "wb"); if (f1) { fwrite(hidden, sizeof(float), T * C, f1); fclose(f1); }
            snprintf(dp, sizeof dp, "%s/c11_A.f32", argv[2]);
            FILE *f2 = fopen(dp, "wb"); if (f2) { fwrite(attn_only, sizeof(float), T * C, f2); fclose(f2); }
            snprintf(dp, sizeof dp, "%s/c11_X.f32", argv[2]);
            FILE *f3 = fopen(dp, "wb"); if (f3) { fwrite(cross_only, sizeof(float), T * C, f3); fclose(f3); }
            snprintf(dp, sizeof dp, "%s/c11_total.f32", argv[2]);
            FILE *f4 = fopen(dp, "wb"); if (f4) { fwrite(delta, sizeof(float), T * C, f4); fclose(f4); }
        }
        snprintf(label, sizeof label, "b%zu.attn_delta", i);
        ok &= f32_gate(label, delta, r_delta_attn.data, T * C);
        for (size_t j = 0; j < T * C; ++j) partial[j] = (float)((double)partial[j] + (double)delta[j]);
        have_partial = 1;

        /* --- mlp sublayer --- */
        n = active + 1;
        memcpy(values + active * T * C, partial, T * C * sizeof(float));
        sb_key_norm(partial, T, C, keys + active * T * C);
        if (ar_attend(q_mlp.data, values, keys, 1, T, n, C, NULL, hidden) != 0) { fprintf(stderr, "attend failed\n"); return 1; }
        snprintf(label, sizeof label, "b%zu.mlp_in", i);
        ok &= f32_gate(label, hidden, r_hidden_mlp.data, T * C);

        if (sb_mlp_delta(&b, hidden, delta) != 0) { fprintf(stderr, "mlp_delta failed\n"); return 1; }
        snprintf(label, sizeof label, "b%zu.mlp_delta", i);
        ok &= f32_gate(label, delta, r_delta_mlp.data, T * C);
        for (size_t j = 0; j < T * C; ++j) partial[j] = (float)((double)partial[j] + (double)delta[j]);

        printf("  block %zu %-22s attn %s | mlp %s\n", i, b.is_gla ? "GatedLinearAttention" : "GatedSoftmaxAttention",
               (ok ? "." : "."), "done");

        f32_free(&r_hidden_attn); f32_free(&r_delta_attn);
        f32_free(&r_hidden_mlp); f32_free(&r_delta_mlp);
        sb_free(&b);
    }

    printf("stage checks:\n");
    for (int i = 0; i < NBUF; ++i) memset(&ref_block[i], 0, sizeof ref_block[i]);
    ok &= f32_gate("group_out", partial, ref_group.data, T * C);

    double gmax = 0.0;
    for (size_t i = 0; i < T * C; ++i) { double a = fabs((double)ref_group.data[i]); if (a > gmax) gmax = a; }
    printf("  group_out magnitude: max %.3f\n", gmax);

    printf("%s\n", ok ? "GROUP 0 PARITY OK" : "GROUP 0 PARITY FAIL");

    if (argc >= 3) {
        FILE *fo = fopen(argv[2], "wb");
        if (fo) { fwrite(partial, sizeof(float), T * C, fo); fclose(fo); printf("wrote C11 group_out -> %s\n", argv[2]); }
    }

    free(values); free(keys); free(hidden); free(delta); free(partial);
    f32_free(&x); f32_free(&ref_group); f32_free(&t0); f32_free(&cond);
    f32_free(&q_attn); f32_free(&q_mlp); f32_free(&q_final);
    return ok ? 0 : 3;
}
