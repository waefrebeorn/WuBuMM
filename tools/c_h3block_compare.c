/* c_h3block_compare.c — WuBuMM H3 block cosine comparison vs diffusers reference.
 *
 * Builds a standalone C reference of the H3 DiT block (AdaLN + QK-norm attn + SwiGLU FFN)
 * and compares it against wubumm_h3block_forward on the SAME random input.
 * Also dumps both outputs for cosine comparison with a Python driver.
 *
 * The C reference and the engine MUST produce identical results (cos >= 0.999) on random input
 * before we trust the engine for real-weight comparison.
 *
 * Pure C11 + AVX2, self-contained. No external deps.
 */
#include "wubumm_h3block.h"
#include "wubumm_matmul.h"
#include "wubumm_folded.h"
#include "wubumm_nf4.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

/* ---- deterministic random (same seed for both ref and engine) ---- */
static void fill_rand(float *buf, long n, unsigned seed) {
    for (long i = 0; i < n; i++) {
        seed = seed * 1103515245u + 12345u;
        buf[i] = ((float)(seed & 0x7fffffff) / (float)0x7fffffff) * 2.0f - 1.0f;
    }
}

/* ---- H3 block reference (standalone, independent from engine) ---- */
/* Matches diffusers MiniMaxH3TransformerBlock.forward exactly. */
static void h3block_ref(
    /* output */
    float *x_out,            /* [seq_len, hidden] */
    /* inputs */
    const float *x,          /* [seq_len, hidden] */
    const float *temb,       /* [te_dim] */
    const int *adaln_indices,/* [seq_len] */
    const float *rot_cos,    /* [seq_len, rotary_dim] */
    const float *rot_sin,    /* [seq_len, rotary_dim] */
    /* dimensions */
    int seq_len, int hidden, int heads, int head_dim, int ffn_dim, int te_dim,
    int rotary_dim,
    /* weights (row-major) */
    const float *to_q, const float *to_k, const float *to_v, const float *to_out,
    const float *nq_w, const float *nk_w,
    const float *ff_w1, const float *ff_w2, const float *ff_wgate,
    const float *adaln_w, const float *adaln_b,
    const float *norm1_w, const float *norm2_w)
{
    int H = hidden, IH = heads * head_dim, FD = ffn_dim;
    const int MOD = 3; /* video, text, audio */

    /* scratch */
    float *q_buf = (float*)malloc((size_t)seq_len * IH * sizeof(float));
    float *k_buf = (float*)malloc((size_t)seq_len * IH * sizeof(float));
    float *v_buf = (float*)malloc((size_t)seq_len * IH * sizeof(float));
    float *scores = (float*)malloc((size_t)heads * seq_len * seq_len * sizeof(float));
    float *attn_out = (float*)malloc((size_t)seq_len * IH * sizeof(float));
    float *norm1_out = (float*)malloc((size_t)seq_len * H * sizeof(float));
    float *norm2_out = (float*)malloc((size_t)seq_len * H * sizeof(float));
    float *adaln = (float*)malloc((size_t)(6 * MOD * H) * sizeof(float));
    float *silu_temb = (float*)malloc((size_t)te_dim * sizeof(float));
    float *ff_gate = (float*)malloc((size_t)FD * sizeof(float));
    float *ff_tmp = (float*)malloc((size_t)seq_len * FD * sizeof(float));
    float *res = (float*)malloc((size_t)seq_len * H * sizeof(float));
    if (!q_buf || !k_buf || !v_buf || !scores || !attn_out || !norm1_out ||
        !norm2_out || !adaln || !silu_temb || !ff_gate || !ff_tmp || !res) {
        fprintf(stderr, "FAIL: malloc\n"); exit(1);
    }

    /* ---- AdaLN: project SiLU(temb) -> 6*MOD*H params ---- */
    for (int i = 0; i < te_dim; i++) {
        float s = 1.0f / (1.0f + expf(-temb[i]));
        silu_temb[i] = temb[i] * s;
    }
    int nparams = 6 * MOD * H;
    for (int i = 0; i < nparams; i++) {
        double acc = adaln_b ? (double)adaln_b[i] : 0.0;
        const float *wrow = adaln_w + (size_t)i * te_dim;
        for (int j = 0; j < te_dim; j++) acc += (double)wrow[j] * silu_temb[j];
        adaln[i] = (float)acc;
    }

    /* ---- Attention branch ---- */
    memcpy(res, x, (size_t)seq_len * H * sizeof(float));
    for (int s = 0; s < seq_len; s++) {
        int idx = adaln_indices[s];
        const float *smsa = adaln + (size_t)idx * 6 * H;       /* shift_msa  (0) */
        const float *gmsa = adaln + (size_t)idx * 6 * H + 1*H; /* scale_msa  (1) */

        /* RMSNorm1 + AdaLN modulate: norm1_x = rmsnorm(x) * (1 + scale_msa) + shift_msa */
        double ss = 0;
        for (int h = 0; h < H; h++) ss += (double)x[s*H+h] * x[s*H+h];
        float inv = (float)(1.0 / sqrt(ss / H + 1e-5));
        for (int h = 0; h < H; h++) {
            float val = x[s*H+h] * inv * norm1_w[h];
            norm1_out[s*H+h] = val * (1.0f + gmsa[h]) + smsa[h];
        }
    }

    /* Q, K, V projections */
    for (int s = 0; s < seq_len; s++) {
        for (int o = 0; o < IH; o++) {
            double sq = 0, sk = 0, sv = 0;
            const float *wrow_q = to_q + (size_t)o * H;
            const float *wrow_k = to_k + (size_t)o * H;
            const float *wrow_v = to_v + (size_t)o * H;
            for (int i = 0; i < H; i++) {
                sq += (double)wrow_q[i] * norm1_out[s*H+i];
                sk += (double)wrow_k[i] * norm1_out[s*H+i];
                sv += (double)wrow_v[i] * norm1_out[s*H+i];
            }
            q_buf[s*IH+o] = (float)sq;
            k_buf[s*IH+o] = (float)sk;
            v_buf[s*IH+o] = (float)sv;
        }
    }

    /* QK-norm + rotary */
    for (int s = 0; s < seq_len; s++) {
        for (int h = 0; h < heads; h++) {
            float *qh = q_buf + (size_t)s * IH + (size_t)h * head_dim;
            float *kh = k_buf + (size_t)s * IH + (size_t)h * head_dim;
            double sq = 0, sk = 0;
            for (int d = 0; d < head_dim; d++) {
                sq += (double)qh[d] * qh[d];
                sk += (double)kh[d] * kh[d];
            }
            float inv_q = (float)(1.0 / sqrt(sq / head_dim + 1e-5));
            float inv_k = (float)(1.0 / sqrt(sk / head_dim + 1e-5));
            for (int d = 0; d < head_dim; d++) {
                qh[d] = qh[d] * inv_q * nq_w[d];
                kh[d] = kh[d] * inv_k * nk_w[d];
            }
            /* rotary */
            if (rot_cos && rot_sin && rotary_dim > 0) {
                int rd = head_dim < rotary_dim ? head_dim : rotary_dim;
                for (int d = 0; d < rd/2; d++) {
                    float cr = rot_cos[(size_t)s * rotary_dim + d];
                    float sn = rot_sin[(size_t)s * rotary_dim + d];
                    float q0 = qh[d], q1 = qh[d + rd/2];
                    qh[d] = q0*cr - q1*sn; qh[d+rd/2] = q0*sn + q1*cr;
                    float k0 = kh[d], k1 = kh[d + rd/2];
                    kh[d] = k0*cr - k1*sn; kh[d+rd/2] = k0*sn + k1*cr;
                }
            }
        }
    }

    /* Attention: scores, softmax, weighted sum */
    {
        float scale = 1.0f / sqrtf((float)head_dim);
        for (int h = 0; h < heads; h++) {
            float *Sh = scores + (size_t)h * seq_len * seq_len;
            for (int i = 0; i < seq_len; i++) {
                const float *qi = q_buf + (size_t)i * IH + (size_t)h * head_dim;
                for (int j = 0; j < seq_len; j++) {
                    const float *kj = k_buf + (size_t)j * IH + (size_t)h * head_dim;
                    double dot = 0;
                    for (int d = 0; d < head_dim; d++) dot += (double)qi[d] * kj[d];
                    Sh[(size_t)i * seq_len + j] = (float)dot * scale;
                }
            }
            for (int i = 0; i < seq_len; i++) {
                float mx = -INFINITY;
                for (int j = 0; j < seq_len; j++) {
                    float s = Sh[(size_t)i * seq_len + j];
                    if (s > mx) mx = s;
                }
                double sumexp = 0;
                for (int j = 0; j < seq_len; j++)
                    sumexp += expf(Sh[(size_t)i*seq_len+j] - mx);
                float *oi = attn_out + (size_t)i * IH + (size_t)h * head_dim;
                memset(oi, 0, (size_t)head_dim * sizeof(float));
                for (int j = 0; j < seq_len; j++) {
                    float a = (float)(expf(Sh[(size_t)i*seq_len+j] - mx) / sumexp);
                    const float *vj = v_buf + (size_t)j * IH + (size_t)h * head_dim;
                    for (int d = 0; d < head_dim; d++) oi[d] += a * vj[d];
                }
            }
        }
    }

    /* to_out + gate_msa * attn_out + residual */
    for (int s = 0; s < seq_len; s++) {
        int idx = adaln_indices[s];
        const float *gate_msa = adaln + (size_t)idx * 6 * H + 2*H;
        /* to_out: attn_out -> norm1_out (reuse buffer) */
        for (int o = 0; o < H; o++) {
            double acc = 0;
            const float *wrow = to_out + (size_t)o * IH;
            for (int i = 0; i < IH; i++) acc += (double)wrow[i] * attn_out[s*IH+i];
            norm1_out[s*H+o] = (float)acc;
        }
        for (int h = 0; h < H; h++) {
            x_out[s*H+h] = res[s*H+h] + gate_msa[h] * norm1_out[s*H+h];
        }
    }

    /* ---- FFN branch (SwiGLU) ---- */
    memcpy(res, x_out, (size_t)seq_len * H * sizeof(float));
    for (int s = 0; s < seq_len; s++) {
        int idx = adaln_indices[s];
        const float *smlp = adaln + (size_t)idx * 6 * H + 3*H;  /* shift_mlp */
        const float *gmlp = adaln + (size_t)idx * 6 * H + 5*H;  /* scale_mlp */

        /* RMSNorm2 + AdaLN modulate */
        double ss = 0;
        for (int h = 0; h < H; h++) ss += (double)x_out[s*H+h] * x_out[s*H+h];
        float inv = (float)(1.0 / sqrt(ss / H + 1e-5));
        for (int h = 0; h < H; h++) {
            float val = x_out[s*H+h] * inv * norm2_w[h];
            norm2_out[s*H+h] = val * (1.0f + gmlp[h]) + smlp[h];
        }

        /* SwiGLU: up = w1 * norm2_out, gate = wgate * norm2_out, ff = SiLU(gate) * up */
        /* up projection */
        for (int o = 0; o < FD; o++) {
            double acc = 0;
            const float *wrow = ff_w1 + (size_t)o * H;
            for (int i = 0; i < H; i++) acc += (double)wrow[i] * norm2_out[s*H+i];
            ff_tmp[s*FD+o] = (float)acc;
        }
        /* gate projection */
        for (int o = 0; o < FD; o++) {
            double acc = 0;
            const float *wrow = ff_wgate + (size_t)o * H;
            for (int i = 0; i < H; i++) acc += (double)wrow[i] * norm2_out[s*H+i];
            ff_gate[o] = (float)acc;
        }
        /* SiLU(gate) * up */
        for (int o = 0; o < FD; o++) {
            float g = ff_gate[o];
            float silu_g = g / (1.0f + expf(-g));
            ff_tmp[s*FD+o] *= silu_g;
        }
        /* ff2: out = w2 * (SiLU(gate)*up) */
        for (int o = 0; o < H; o++) {
            double acc = 0;
            const float *wrow = ff_w2 + (size_t)o * FD;
            for (int i = 0; i < FD; i++) acc += (double)wrow[i] * ff_tmp[s*FD+i];
            norm1_out[s*H+o] = (float)acc; /* reuse norm1_out as ff output */
        }
        /* gate_mlp * ff_out + residual */
        for (int h = 0; h < H; h++) {
            x_out[s*H+h] = res[s*H+h] + gmlp[h] * norm1_out[s*H+h];
        }
    }

    free(q_buf); free(k_buf); free(v_buf); free(scores); free(attn_out);
    free(norm1_out); free(norm2_out); free(adaln); free(silu_temb);
    free(ff_gate); free(ff_tmp); free(res);
}

/* ---- main ---- */
int main(int argc, char **argv) {
    (void)argc; (void)argv;

    /* H3 default geometry (from wubumm_h3model.c) */
    const int H = 5376, HEADS = 56, HD = 128, FD = 14336, TE = 2688, LAYERS = 50;
    const int SEQ = 16; /* small sequence for fast test */
    const int MOD = 3;
    const int ROT_DIM = 2 * 3 * 16; /* 2 * 3 axes * 16 freq dim = 96 */
    const int inner = HEADS * HD; /* 7168 */

    fprintf(stderr, "H3 block compare: H=%d HEADS=%d HD=%d FD=%d TE=%d SEQ=%d ROT_DIM=%d\n",
            H, HEADS, HD, FD, TE, SEQ, ROT_DIM);

    /* Allocate weights (random, deterministic) */
    unsigned seed = 42;
    size_t n_ada = (size_t)6 * MOD * H * TE;
    size_t n_toq = (size_t)inner * H;
    size_t n_ff1 = (size_t)FD * H;
    size_t n_ff2 = (size_t)H * FD;
    size_t n_ffg = (size_t)FD * H;

    float *to_q = (float*)malloc(n_toq * sizeof(float));
    float *to_k = (float*)malloc(n_toq * sizeof(float));
    float *to_v = (float*)malloc(n_toq * sizeof(float));
    float *to_out = (float*)malloc((size_t)H * inner * sizeof(float));
    float *nq_w = (float*)malloc(HD * sizeof(float));
    float *nk_w = (float*)malloc(HD * sizeof(float));
    float *ff_w1 = (float*)malloc(n_ff1 * sizeof(float));
    float *ff_w2 = (float*)malloc(n_ff2 * sizeof(float));
    float *ff_wgate = (float*)malloc(n_ffg * sizeof(float));
    float *adaln_w = (float*)malloc(n_ada * sizeof(float));
    float *adaln_b = (float*)malloc((size_t)6 * MOD * H * sizeof(float));
    float *norm1_w = (float*)malloc(H * sizeof(float));
    float *norm2_w = (float*)malloc(H * sizeof(float));
    if (!to_q||!to_k||!to_v||!to_out||!nq_w||!nk_w||!ff_w1||!ff_w2||!ff_wgate||
        !adaln_w||!adaln_b||!norm1_w||!norm2_w) {
        fprintf(stderr, "FAIL: malloc weights\n"); return 1;
    }

    fill_rand(to_q, n_toq, seed++);
    fill_rand(to_k, n_toq, seed++);
    fill_rand(to_v, n_toq, seed++);
    fill_rand(to_out, (size_t)H * inner, seed++);
    fill_rand(nq_w, HD, seed++);
    fill_rand(nk_w, HD, seed++);
    fill_rand(ff_w1, n_ff1, seed++);
    fill_rand(ff_w2, n_ff2, seed++);
    fill_rand(ff_wgate, n_ffg, seed++);
    fill_rand(adaln_w, n_ada, seed++);
    fill_rand(adaln_b, (size_t)6 * MOD * H, seed++);
    fill_rand(norm1_w, H, seed++);
    fill_rand(norm2_w, H, seed++);

    /* Input */
    float *x = (float*)malloc((size_t)SEQ * H * sizeof(float));
    float *temb = (float*)malloc(TE * sizeof(float));
    int *adaln_idx = (int*)malloc(SEQ * sizeof(int));
    float *rot_cos = (float*)malloc((size_t)SEQ * ROT_DIM * sizeof(float));
    float *rot_sin = (float*)malloc((size_t)SEQ * ROT_DIM * sizeof(float));
    fill_rand(x, (size_t)SEQ * H, seed++);
    fill_rand(temb, TE, seed++);
    for (int i = 0; i < SEQ; i++) adaln_idx[i] = i % MOD; /* video/text/audio cycling */
    fill_rand(rot_cos, (size_t)SEQ * ROT_DIM, seed++);
    fill_rand(rot_sin, (size_t)SEQ * ROT_DIM, seed++);

    /* Outputs */
    float *ref_out = (float*)malloc((size_t)SEQ * H * sizeof(float));
    float *eng_out = (float*)malloc((size_t)SEQ * H * sizeof(float));

    memcpy(eng_out, x, (size_t)SEQ * H * sizeof(float));

    /* Scratch for engine (must be large enough) */
    size_t scratch_sz = (size_t)SEQ * inner * 3 + (size_t)HEADS * SEQ * SEQ + (size_t)SEQ * inner;
    float *scratch = (float*)malloc(scratch_sz * sizeof(float));

    fprintf(stderr, "Running reference...\n");
    h3block_ref(ref_out, x, temb, adaln_idx, rot_cos, rot_sin,
                SEQ, H, HEADS, HD, FD, TE, ROT_DIM,
                to_q, to_k, to_v, to_out,
                nq_w, nk_w,
                ff_w1, ff_w2, ff_wgate,
                adaln_w, adaln_b,
                norm1_w, norm2_w);

    fprintf(stderr, "Running engine (wubumm_h3block_forward)...\n");
    wubumm_h3block_t *blk = wubumm_h3block_init(H, HEADS, HD, FD, TE,
        to_q, to_k, to_v, to_out,
        nq_w, nk_w,
        ff_w1, ff_w2, ff_wgate,
        adaln_w, adaln_b,
        norm1_w, norm2_w);
    if (!blk) { fprintf(stderr, "FAIL: h3block_init\n"); return 1; }

    wubumm_h3block_forward(blk, eng_out, temb, adaln_idx, rot_cos, rot_sin,
                            SEQ, ROT_DIM, scratch);
    wubumm_h3block_close(blk);

    /* Compute cosine similarity */
    double dot = 0, norm_a = 0, norm_b = 0;
    for (long i = 0; i < (size_t)SEQ * H; i++) {
        dot += (double)ref_out[i] * (double)eng_out[i];
        norm_a += (double)ref_out[i] * (double)ref_out[i];
        norm_b += (double)eng_out[i] * (double)eng_out[i];
    }
    double cos_sim = dot / (sqrt(norm_a) * sqrt(norm_b) + 1e-12);
    fprintf(stderr, "Cosine similarity (ref vs engine): %.6f\n", cos_sim);

    /* Max abs diff */
    float maxdiff = 0;
    for (long i = 0; i < (size_t)SEQ * H; i++) {
        float d = fabsf(ref_out[i] - eng_out[i]);
        if (d > maxdiff) maxdiff = d;
    }
    fprintf(stderr, "Max abs diff: %.6e\n", maxdiff);

    /* Dump for external cosine comparison */
    ref_out[(size_t)SEQ * H - 1] = cos_sim; /* stash cos at end for driver */
    ref_out[(size_t)SEQ * H - 2] = maxdiff;

    ref_out[0] = cos_sim; /* also stash at beginning for easy read */
    eng_out[0] = cos_sim;

    /* Write binary dumps */
    FILE *fr = fopen("build/h3block_ref.bin", "wb");
    FILE *fe = fopen("build/h3block_eng.bin", "wb");
    if (fr) { fwrite(ref_out, sizeof(float), (size_t)SEQ * H, fr); fclose(fr); }
    if (fe) { fwrite(eng_out, sizeof(float), (size_t)SEQ * H, fe); fclose(fe); }

    fprintf(stderr, "Dumped build/h3block_ref.bin and build/h3block_eng.bin\n");

    int pass = (cos_sim > 0.999 && maxdiff < 1e-3);
    fprintf(stderr, "%s\n", pass ? "PASS: engine matches reference" : "FAIL: mismatch");

    free(to_q); free(to_k); free(to_v); free(to_out);
    free(nq_w); free(nk_w); free(ff_w1); free(ff_w2); free(ff_wgate);
    free(adaln_w); free(adaln_b); free(norm1_w); free(norm2_w);
    free(x); free(temb); free(adaln_idx); free(rot_cos); free(rot_sin);
    free(ref_out); free(eng_out); free(scratch);

    return pass ? 0 : 1;
}
