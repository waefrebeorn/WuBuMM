/* tools/compare/c_h3_block_compare.c — WuBuMM H3 block vs independent C reference.
 *
 * Standalone C reference for the H3 DiT block (AdaLN + QK-norm attn + SwiGLU FFN),
 * matching the diffusers MiniMaxH3TransformerBlock forward exactly.
 * Compares against wubumm_h3block_forward on random deterministic input.
 * No external deps — pure C11 + AVX2.
 *
 * Build: gcc -O2 -I src tools/compare/c_h3_block_compare.c src/wubumm_h3block.c src/wubumm_matmul.c src/wubumm_folded.c src/wubumm_nf4.c -o build/c_h3_block_compare.exe -lm
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

#include "wubumm_h3block.h"
#include "wubumm_matmul.h"
#include "wubumm_folded.h"
#include "wubumm_nf4.h"

/* ---- deterministic RNG ---- */
static unsigned rng_state = 42;
static float rng_float(void) {
    rng_state = rng_state * 1103515245u + 12345u;
    return ((float)(rng_state & 0x7fffffff) / (float)0x7fffffff) * 2.0f - 1.0f;
}
static void fill_rand(float *buf, long n) { for (long i = 0; i < n; i++) buf[i] = rng_float(); }

/* ---- reference H3 block forward (independent implementation) ---- */
/* Matches MiniMaxH3TransformerBlock.forward from diffusers exactly. */
static int ref_h3block(
    float *x_in, int seq_len, int H, int heads, int HD, int FD, int te_dim,
    /* weights row-major */
    const float *to_q, const float *to_k, const float *to_v, const float *to_out,
    const float *nq_w, const float *nk_w,
    const float *ff_w1, const float *ff_w2, const float *ff_wg,
    const float *adaln_w, const float *adaln_b,
    const float *norm1_w, const float *norm2_w,
    const float *temb, const int *adaln_indices,
    const float *rot_cos, const float *rot_sin, int rotary_dim,
    float *out)
{
    int IH = heads * HD;
    int MOD = 3; /* video, text, audio */

    /* ---- allocate scratch ---- */
    float *silu_temb = (float*)malloc(te_dim * sizeof(float));
    float *adaln = (float*)malloc(6 * MOD * H * sizeof(float));
    float *norm1_x = (float*)malloc(seq_len * H * sizeof(float));
    float *res = (float*)malloc(seq_len * H * sizeof(float));
    float *q_buf = (float*)malloc((size_t)seq_len * IH * sizeof(float));
    float *k_buf = (float*)malloc((size_t)seq_len * IH * sizeof(float));
    float *v_buf = (float*)malloc((size_t)seq_len * IH * sizeof(float));
    float *scores = (float*)malloc((size_t)heads * seq_len * seq_len * sizeof(float));
    float *attn_out = (float*)malloc((size_t)seq_len * IH * sizeof(float));
    float *norm2_x = (float*)malloc(seq_len * H * sizeof(float));
    float *ff_gate = (float*)malloc(FD * sizeof(float));
    float *ff_tmp = (float*)malloc((size_t)seq_len * FD * sizeof(float));
    float *ff_out = (float*)malloc(seq_len * H * sizeof(float));
    float *gate_buf = (float*)malloc(FD * sizeof(float));

    if (!silu_temb||!adaln||!norm1_x||!res||!q_buf||!k_buf||!v_buf||
        !scores||!attn_out||!norm2_x||!ff_gate||!ff_tmp||!ff_out||!gate_buf) {
        /* free everything on failure */
        free(silu_temb); free(adaln); free(norm1_x); free(res);
        free(q_buf); free(k_buf); free(v_buf); free(scores); free(attn_out);
        free(norm2_x); free(ff_gate); free(ff_tmp); free(ff_out); free(gate_buf);
        return -1;
    }

    memcpy(out, x_in, (size_t)seq_len * H * sizeof(float));
    memcpy(res, x_in, (size_t)seq_len * H * sizeof(float));

    /* ---- AdaLN: SiLU(temb) -> 6*MOD*H params ---- */
    for (int i = 0; i < te_dim; i++) {
        float s = 1.0f / (1.0f + expf(-temb[i]));
        silu_temb[i] = temb[i] * s;
    }
    int nparams = 6 * MOD * H;
    for (int i = 0; i < nparams; i++) {
        double acc = 0.0;
        if (adaln_b) acc = (double)adaln_b[i];
        const float *wrow = adaln_w + (size_t)i * te_dim;
        for (int j = 0; j < te_dim; j++) acc += (double)wrow[j] * silu_temb[j];
        adaln[i] = (float)acc;
    }

    /* ---- Attention branch ---- */
    /* RMSNorm1 + AdaLN modulate */
    for (int s = 0; s < seq_len; s++) {
        int idx = adaln_indices[s];
        const float *smsa = adaln + (size_t)idx * 6 * H;          /* shift_msa  (0) */
        const float *gmsa = adaln + (size_t)idx * 6 * H + 1*H;    /* scale_msa  (1) */
        double ss = 0;
        for (int h = 0; h < H; h++) ss += (double)x_in[s*H+h] * x_in[s*H+h];
        float inv = (float)(1.0 / sqrt(ss / H + 1e-5));
        for (int h = 0; h < H; h++) {
            float val = x_in[s*H+h] * inv * norm1_w[h];
            norm1_x[s*H+h] = val * (1.0f + gmsa[h]) + smsa[h];
        }
    }

    /* Q, K, V projections */
    for (int s = 0; s < seq_len; s++) {
        for (int o = 0; o < IH; o++) {
            double sq = 0, sk = 0, sv = 0;
            const float *wq = to_q + (size_t)o * H;
            const float *wk = to_k + (size_t)o * H;
            const float *wv = to_v + (size_t)o * H;
            for (int i = 0; i < H; i++) {
                sq += (double)wq[i] * norm1_x[s*H+i];
                sk += (double)wk[i] * norm1_x[s*H+i];
                sv += (double)wv[i] * norm1_x[s*H+i];
            }
            q_buf[s*IH+o] = (float)sq;
            k_buf[s*IH+o] = (float)sk;
            v_buf[s*IH+o] = (float)sv;
        }
    }

    /* QK-norm + rotary */
    for (int s = 0; s < seq_len; s++) {
        for (int h = 0; h < heads; h++) {
            float *qh = q_buf + (size_t)s*IH + (size_t)h*HD;
            float *kh = k_buf + (size_t)s*IH + (size_t)h*HD;
            double sq = 0, sk = 0;
            for (int d = 0; d < HD; d++) {
                sq += (double)qh[d]*qh[d];
                sk += (double)kh[d]*kh[d];
            }
            float inv_q = (float)(1.0 / sqrt(sq / HD + 1e-5));
            float inv_k = (float)(1.0 / sqrt(sk / HD + 1e-5));
            for (int d = 0; d < HD; d++) {
                qh[d] = qh[d] * inv_q * nq_w[d];
                kh[d] = kh[d] * inv_k * nk_w[d];
            }
            /* rotary */
            if (rot_cos && rot_sin && rotary_dim > 0) {
                int rd = (HD < rotary_dim) ? HD : rotary_dim;
                for (int d = 0; d < rd/2; d++) {
                    float cr = rot_cos[(size_t)s * rotary_dim + d];
                    float sn = rot_sin[(size_t)s * rotary_dim + d];
                    float q0 = qh[d], q1 = qh[d+rd/2];
                    qh[d] = q0*cr - q1*sn;
                    qh[d+rd/2] = q0*sn + q1*cr;
                    float k0 = kh[d], k1 = kh[d+rd/2];
                    kh[d] = k0*cr - k1*sn;
                    kh[d+rd/2] = k0*sn + k1*cr;
                }
            }
        }
    }

    /* attention scores + softmax */
    {
        float scale = 1.0f / sqrtf((float)HD);
        for (int h = 0; h < heads; h++) {
            float *Sh = scores + (size_t)h * seq_len * seq_len;
            for (int i = 0; i < seq_len; i++) {
                const float *qi = q_buf + (size_t)i*IH + (size_t)h*HD;
                for (int j = 0; j < seq_len; j++) {
                    const float *kj = k_buf + (size_t)j*IH + (size_t)h*HD;
                    double dot = 0;
                    for (int d = 0; d < HD; d++) dot += (double)qi[d] * kj[d];
                    Sh[(size_t)i*seq_len+j] = (float)dot * scale;
                }
            }
            for (int i = 0; i < seq_len; i++) {
                float mx = -1e30f;
                for (int j = 0; j < seq_len; j++) {
                    float s = Sh[(size_t)i*seq_len+j];
                    if (s > mx) mx = s;
                }
                double sumexp = 0;
                for (int j = 0; j < seq_len; j++)
                    sumexp += expf(Sh[(size_t)i*seq_len+j] - mx);
                float *oi = attn_out + (size_t)i*IH + (size_t)h*HD;
                memset(oi, 0, (size_t)HD * sizeof(float));
                for (int j = 0; j < seq_len; j++) {
                    float a = (float)(expf(Sh[(size_t)i*seq_len+j] - mx) / sumexp);
                    const float *vj = v_buf + (size_t)j*IH + (size_t)h*HD;
                    for (int d = 0; d < HD; d++) oi[d] += a * vj[d];
                }
            }
        }
    }

    /* to_out + gate_msa * attn_out + residual */
    {
        /* Compute norm1_x = to_out(attn_out) for final add */
        for (int s = 0; s < seq_len; s++) {
            int idx = adaln_indices[s];
            const float *gate_msa = adaln + (size_t)idx * 6 * H + 2*H;  /* gate_msa at offset 2*H */
            for (int o = 0; o < H; o++) {
                double acc = 0;
                const float *wrow = to_out + (size_t)o * IH;
                for (int i = 0; i < IH; i++) acc += (double)wrow[i] * attn_out[s*IH+i];
                norm1_x[s*H+o] = (float)acc;  /* overwrite norm1_x with to_out result */
            }
        }
        for (int s = 0; s < seq_len; s++) {
            int idx = adaln_indices[s];
            const float *gate_msa = adaln + (size_t)idx * 6 * H + 2*H;
            for (int h = 0; h < H; h++) {
                out[s*H+h] = res[s*H+h] + gate_msa[h] * norm1_x[s*H+h];
            }
        }
    }

    /* ---- FFN branch (SwiGLU) ---- */
    memcpy(res, out, (size_t)seq_len * H * sizeof(float));
    for (int s = 0; s < seq_len; s++) {
        int idx = adaln_indices[s];
        const float *gmlp    = adaln + (size_t)idx * 6 * H + 4*H; /* scale_mlp  (4) */
        const float *gmlp_gate = adaln + (size_t)idx * 6 * H + 5*H; /* gate_mlp (5) */
        /* RMSNorm2 + AdaLN modulate */
        double ss = 0;
        for (int h = 0; h < H; h++) ss += (double)out[s*H+h] * out[s*H+h];
        float inv = (float)(1.0 / sqrt(ss / H + 1e-5));
        for (int h = 0; h < H; h++) {
            float val = out[s*H+h] * inv * norm2_w[h];
            norm2_x[s*H+h] = val * (1.0f + gmlp[h]) + smlp[h];
        }

        /* SwiGLU: up = w1 * norm2_x, gate = wgate * norm2_x, ff = SiLU(gate) * up */
        /* up projection */
        for (int o = 0; o < FD; o++) {
            double acc = 0;
            const float *wrow = ff_w1 + (size_t)o * H;
            for (int i = 0; i < H; i++) acc += (double)wrow[i] * norm2_x[s*H+i];
            ff_tmp[s*FD+o] = (float)acc;
        }
        /* gate projection */
        for (int o = 0; o < FD; o++) {
            double acc = 0;
            const float *wrow = ff_wg + (size_t)o * H;
            for (int i = 0; i < H; i++) acc += (double)wrow[i] * norm2_x[s*H+i];
            gate_buf[o] = (float)acc;
        }
        /* SiLU(gate) * up */
        for (int o = 0; o < FD; o++) {
            float g = gate_buf[o];
            float silu_g = g / (1.0f + expf(-g));
            ff_tmp[s*FD+o] *= silu_g;
        }
        /* ff2: out = w2 * (SiLU(gate)*up) */
        for (int o = 0; o < H; o++) {
            double acc = 0;
            const float *wrow = ff_w2 + (size_t)o * FD;
            for (int i = 0; i < FD; i++) acc += (double)wrow[i] * ff_tmp[s*FD+i];
            ff_out[s*H+o] = (float)acc;
        }
        const float *gate_mlp = adaln + (size_t)idx * 6 * H + 5*H;
        for (int h = 0; h < H; h++) {
            out[s*H+h] = res[s*H+h] + gate_mlp[h] * ff_out[s*H+h];
        }
    }

    free(silu_temb); free(adaln); free(norm1_x); free(res);
    free(q_buf); free(k_buf); free(v_buf); free(scores); free(attn_out);
    free(norm2_x); free(ff_gate); free(ff_tmp); free(ff_out); free(gate_buf);
    return 0;
}

int main(void) {
    /* H3 default geometry (from wubumm_h3model.c) */
    const int H = 5376, HEADS = 56, HD = 128, FD = 14336, TE_DIM = 2688;
    const int SEQ = 4; /* small for fast comparison */
    const int MOD = 3;
    const int ROPE_FREQ = 16;
    const int ROTARY_DIM = 2 * 3 * ROPE_FREQ; /* 96 */

    fprintf(stderr, "H3 block compare: H=%d HEADS=%d HD=%d FD=%d TE=%d SEQ=%d\n",
            H, HEADS, HD, FD, TE_DIM, SEQ);

    /* ---- allocate weights (random deterministic) ---- */
    size_t n_toq = (size_t)HEADS * HD * H;
    size_t n_ff1 = (size_t)FD * H;
    size_t n_ff2 = (size_t)H * FD;
    size_t n_ffg = (size_t)FD * H;
    size_t n_ada = (size_t)6 * MOD * H * TE_DIM;
    size_t n_ada_b = (size_t)6 * MOD * H;

    float *to_q = (float*)malloc(n_toq * sizeof(float));
    float *to_k = (float*)malloc(n_toq * sizeof(float));
    float *to_v = (float*)malloc(n_toq * sizeof(float));
    float *to_out = (float*)malloc((size_t)H * HEADS * HD * sizeof(float));
    float *nq_w = (float*)malloc(HD * sizeof(float));
    float *nk_w = (float*)malloc(HD * sizeof(float));
    float *ff_w1 = (float*)malloc(n_ff1 * sizeof(float));
    float *ff_w2 = (float*)malloc(n_ff2 * sizeof(float));
    float *ff_wg = (float*)malloc(n_ffg * sizeof(float));
    float *adaln_w = (float*)malloc(n_ada * sizeof(float));
    float *adaln_b = (float*)malloc(n_ada_b * sizeof(float));
    float *norm1_w = (float*)malloc(H * sizeof(float));
    float *norm2_w = (float*)malloc(H * sizeof(float));
    float *temb = (float*)malloc(TE_DIM * sizeof(float));

    if (!to_q||!to_k||!to_v||!to_out||!nq_w||!nk_w||!ff_w1||!ff_w2||!ff_wg||
        !adaln_w||!adaln_b||!norm1_w||!norm2_w||!temb) {
        fprintf(stderr, "FAIL: malloc weights\n");
        return 1;
    }

    rng_state = 42;
    fill_rand(to_q, n_toq); fill_rand(to_k, n_toq); fill_rand(to_v, n_toq);
    fill_rand(to_out, (size_t)H * HEADS * HD);
    fill_rand(nq_w, HD); fill_rand(nk_w, HD);
    fill_rand(ff_w1, n_ff1); fill_rand(ff_w2, n_ff2); fill_rand(ff_wg, n_ffg);
    fill_rand(adaln_w, n_ada); fill_rand(adaln_b, n_ada_b);
    fill_rand(norm1_w, H); fill_rand(norm2_w, H);
    fill_rand(temb, TE_DIM);

    /* ---- inputs ---- */
    float *x_in = (float*)malloc((size_t)SEQ * H * sizeof(float));
    int *adaln_idx = (int*)malloc(SEQ * sizeof(int));
    float *rot_cos = (float*)malloc((size_t)SEQ * ROTARY_DIM * sizeof(float));
    float *rot_sin = (float*)malloc((size_t)SEQ * ROTARY_DIM * sizeof(float));
    if (!x_in||!adaln_idx||!rot_cos||!rot_sin) {
        fprintf(stderr, "FAIL: malloc inputs\n"); return 1;
    }
    fill_rand(x_in, (size_t)SEQ * H);
    for (int i = 0; i < SEQ; i++) adaln_idx[i] = i % MOD;  /* video/text/audio cycling */
    fill_rand(rot_cos, (size_t)SEQ * ROTARY_DIM);
    fill_rand(rot_sin, (size_t)SEQ * ROTARY_DIM);

    /* ---- outputs ---- */
    float *ref_out = (float*)malloc((size_t)SEQ * H * sizeof(float));
    float *eng_out = (float*)malloc((size_t)SEQ * H * sizeof(float));
    if (!ref_out||!eng_out) { fprintf(stderr, "FAIL: malloc outputs\n"); return 1; }

    /* ---- run reference ---- */
    fprintf(stderr, "Running reference...\n");
    int rc = ref_h3block(x_in, SEQ, H, HEADS, HD, FD, TE_DIM,
                         to_q, to_k, to_v, to_out,
                         nq_w, nk_w, ff_w1, ff_w2, ff_wg,
                         adaln_w, adaln_b, norm1_w, norm2_w,
                         temb, adaln_idx, rot_cos, rot_sin, ROTARY_DIM, ref_out);
    if (rc != 0) { fprintf(stderr, "FAIL: ref_h3block error\n"); return 1; }

    /* ---- run engine ---- */
    fprintf(stderr, "Running engine...\n");
    wubumm_h3block_t *blk = wubumm_h3block_init(H, HEADS, HD, FD, TE_DIM,
        to_q, to_k, to_v, to_out,
        nq_w, nk_w, ff_w1, ff_w2, ff_wg,
        adaln_w, adaln_b, norm1_w, norm2_w);
    if (!blk) { fprintf(stderr, "FAIL: h3block_init\n"); return 1; }

    memcpy(eng_out, x_in, (size_t)SEQ * H * sizeof(float));
    size_t scratch_sz = (size_t)SEQ * HEADS * HD * 4 + (size_t)HEADS * SEQ * SEQ;
    float *scratch = (float*)malloc(scratch_sz * sizeof(float));
    if (!scratch) { wubumm_h3block_close(blk); fprintf(stderr, "FAIL: malloc scratch\n"); return 1; }
    wubumm_h3block_forward(blk, eng_out, temb, adaln_idx, rot_cos, rot_sin,
                            SEQ, ROTARY_DIM, scratch);
    wubumm_h3block_close(blk);

    /* ---- compare ---- */
    double dot = 0, na = 0, nb = 0;
    float maxdiff = 0;
    for (long i = 0; i < (size_t)SEQ * H; i++) {
        dot += (double)ref_out[i] * (double)eng_out[i];
        na += (double)ref_out[i] * (double)ref_out[i];
        nb += (double)eng_out[i] * (double)eng_out[i];
        float d = fabsf(ref_out[i] - eng_out[i]);
        if (d > maxdiff) maxdiff = d;
    }
    double cos = dot / (sqrt(na) * sqrt(nb) + 1e-12);

    fprintf(stderr, "REF rms=%.4f ENG rms=%.4f\n",
            sqrtf((float)(na / ((size_t)SEQ*H))),
            sqrtf((float)(nb / ((size_t)SEQ*H))));
    fprintf(stdout, "cos=%.6f maxdiff=%.6e\n", cos, maxdiff);

    int pass = (cos > 0.999 && maxdiff < 1e-2);
    if (!pass) {
        /* debug: print first few elements */
        fprintf(stderr, "DEBUG first 10 ref: ");
        for (int i = 0; i < 10; i++) fprintf(stderr, "%.4f ", ref_out[i]);
        fprintf(stderr, "\nDEBUG first 10 eng: ");
        for (int i = 0; i < 10; i++) fprintf(stderr, "%.4f ", eng_out[i]);
        fprintf(stderr, "\n");
    }

    /* dump binary for external cosine compare */
    FILE *f = fopen("build/h3_block_compare.bin", "wb");
    if (f) {
        fwrite(&cos, sizeof(double), 1, f);
        fwrite(&maxdiff, sizeof(float), 1, f);
        fwrite(ref_out, sizeof(float), (size_t)SEQ * H, f);
        fwrite(eng_out, sizeof(float), (size_t)SEQ * H, f);
        fclose(f);
    }

    free(to_q); free(to_k); free(to_v); free(to_out); free(nq_w); free(nk_w);
    free(ff_w1); free(ff_w2); free(ff_wg); free(adaln_w); free(adaln_b);
    free(norm1_w); free(norm2_w); free(temb);
    free(x_in); free(adaln_idx); free(rot_cos); free(rot_sin);
    free(ref_out); free(eng_out); free(scratch);

    return pass ? 0 : 1;
}
