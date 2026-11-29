/*
 * wubumm_kokoro_dec.c - WuBuMM engine: Kokoro decoder head, C11.
 *
 * Covers Decoder.forward up to (but not including) the Generator:
 *   F0_conv/N_conv (stride 2) -> cat(asr 512, F0, N) -> encode(514 -> 1024)
 *   -> 4 decode blocks; every block re-concatenates [x, asr_res 64, F0, N] while res is still true,
 *      and res is turned off right after the block that upsamples
 *
 * Layout throughout is conv-style [C, T] because every block is a Conv1d stack.
 */
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include <stdio.h>

#include "wubumm_kokoro.h"

static void dbgd(const char *tag, const float *v, int C, int T) {
    const char *dir = getenv("KOKORO_DEBUG");
    if (!dir || !*dir) return;
    char path[512];
    snprintf(path, sizeof(path), "%s/c_%s.bin", dir, tag);
    FILE *f = fopen(path, "wb");
    if (!f) return;
    fwrite(&C, 4, 1, f); fwrite(&T, 4, 1, f);
    fwrite(v, sizeof(float), (size_t)C * T, f);
    fclose(f);
}

static void conv_gn(const float *x, int C, int T, const float *w, const float *b,
                    int O, int K, int stride, int pad, int Tout, float *out) {
    for (int o = 0; o < O; o++) {
        float *yo = out + (size_t)o * Tout;
        const float bv = b ? b[o] : 0.0f;
        for (int t = 0; t < Tout; t++) yo[t] = bv;
        for (int i = 0; i < C; i++) {
            const float *wr = w + ((size_t)o * C + i) * K;
            const float *xi = x + (size_t)i * T;
            for (int k = 0; k < K; k++) {
                const float wv = wr[k];
                if (wv == 0.0f) continue;
                for (int t = 0; t < Tout; t++) {
                    const int pos = t * stride + k - pad;
                    if (pos >= 0 && pos < T) yo[t] += wv * xi[pos];
                }
            }
        }
    }
}

/* weight_norm rescale for a 2D (kernel-size 1) or general kernel */
static void wn(const float *v, const float *g, int O, int per, float *w) {
    for (int o = 0; o < O; o++) {
        const float *vo = v + (size_t)o * per;
        float *wo = w + (size_t)o * per;
        double sq = 0.0;
        for (int i = 0; i < per; i++) sq += (double)vo[i] * vo[i];
        const float inv = (sq > 0.0) ? (float)(1.0 / sqrt(sq)) : 0.0f;
        for (int i = 0; i < per; i++) wo[i] = vo[i] * inv * g[o];
    }
}

int kokoro_dec_hdr_scratch(int F, int nblk) {
    /* worst case: the 1090-channel decode blocks and the 4096-channel cat buffers */
    const int per = kokoro_adain_scratch(1090, 1024, 2 * F, 0);
    return (int)((size_t)(1090 + 1024) * 2 * F * 3 + (size_t)per * 2 + 4096 * 2 * F + 2 * 4096 + 8192 * nblk);
}

void kokoro_decoder_head(const float *asr, int F, const float *f0c, const float *nc,
                         const float *style,
                         const kokoro_adain_blk_t *enc,
                         const kokoro_adain_blk_t *dec, int nblk,
                         const float *ar_w, const float *ar_g, const float *ar_b,
                         float *out, float *scratch) {
    const int Ca = KOKORO_DEN;                 /* 512 asr channels */
    const int Ce = Ca + 2;                     /* 514 feed into encode */
    const int Cd = 1024 + 2 + 64;              /* 1090 per decode block while res is on */
    float *cat = scratch;                      /* [1090, 2F] */
    float *cur = cat + (size_t)Cd * 2 * F;     /* [1024, 2F] */
    float *asrres = cur + (size_t)1024 * 2 * F;/* [64, F]   */
    float *tmp = asrres + (size_t)64 * F;
    float *blk = tmp + (size_t)Cd * 2 * F;

    /* asr_res = 1x1 conv 512 -> 64 */
    {
        float wbuf[64 * 512];
        wn(ar_w, ar_g, 64, Ca, wbuf);
        conv_gn(asr, Ca, F, wbuf, ar_b, 64, 1, 1, 0, F, asrres);
    }

    /* x = cat(asr, F0, N) -> encode */
    for (int t = 0; t < F; t++) {
        for (int c = 0; c < Ca; c++) cat[(size_t)c * F + t] = asr[(size_t)c * F + t];
        cat[(size_t)Ca * F + t] = f0c[t];
        cat[(size_t)(Ca + 1) * F + t] = nc[t];
    }
    extern const char *kokoro_blk_tag;
    kokoro_blk_tag = "enc";
    kokoro_adain_block(enc, cat, F, style, cur, blk);
    kokoro_blk_tag = NULL;

    int Ccur = enc->c_out;      /* 1024 */
    int Tcur = F;               /* 103 */
    dbgd("dec_encode", cur, Ccur, Tcur);
    int res = 1;
    for (int b = 0; b < nblk; b++) {
        const kokoro_adain_blk_t *bl = &dec[b];
        if (res) {
            /* cat([cur (Ccur), asr_res (64), F0 (1), N (1)]) */
            for (int t = 0; t < Tcur; t++) {
                for (int c = 0; c < Ccur; c++) cat[(size_t)c * Tcur + t] = cur[(size_t)c * Tcur + t];
                for (int c = 0; c < 64; c++)
                    cat[(size_t)(Ccur + c) * Tcur + t] = asrres[(size_t)c * F + t];
                cat[(size_t)(Ccur + 64) * Tcur + t] = f0c[t];
                cat[(size_t)(Ccur + 65) * Tcur + t] = nc[t];
            }
            kokoro_adain_block(bl, cat, Tcur, style, tmp, blk);
        } else {
            kokoro_adain_block(bl, cur, Tcur, style, tmp, blk);
        }
        Ccur = bl->c_out;
        Tcur = bl->upsample ? 2 * Tcur : Tcur;
        memcpy(cur, tmp, (size_t)Ccur * Tcur * sizeof(float));
        if (bl->upsample) res = 0;
    }
    memcpy(out, cur, (size_t)Ccur * Tcur * sizeof(float));
    dbgd("dec_decode", out, Ccur, Tcur);
}
