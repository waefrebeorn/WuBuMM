/* test_dwd_load.c — gate for h3vk2_dwd_weights_load against the real 2-step adapter.
 *
 * The check that actually means something: ConvRot is an orthogonal rotation, so
 *     ||dequantised matrix||_2  ==  ||int8 * scale||_2
 * If the rotation were skipped, double-applied, or applied along the wrong axis, the norms diverge.
 * This needs no reference generator and no Python: the int8 bytes and their scales are right there
 * in the file.
 *
 * Second check: with t_emb = 0, silu(0) = 0, so the DWD norm-out modulation must equal its own bias
 * exactly — an end-to-end check of the real 10,752-wide projection built from the adapter.
 *
 * Build:
 *   gcc -std=c11 -O2 -Wall -Wextra -Werror -Isrc src/test_dwd_load.c \
 *       src/h3vk2_dwd_load.c src/h3vk2_dwd_norm_out.c src/h3vk2_wload.c \
 *       src/wubumm_safetensors.c src/wubumm_convrot.c src/h3vk2_f16.c -lm -o build/test_dwd_load.exe
 */
#include "h3vk2_dwd_load.h"
#include "h3vk2_dwd_norm_out.h"
#include "h3vk2_wload.h"
#include "wubumm_safetensors.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int fails;
#define CHECK(c, fmt, ...) do { \
    if (c) printf("ok  : " fmt "\n", ##__VA_ARGS__); \
    else { printf("FAIL: " fmt "\n", ##__VA_ARGS__); fails++; } } while (0)

#define ADAPTER "C:/HOT/models/pi3/models/loras/pi_h3_2step_dwd_adapter_int8_convrot.safetensors"

int main(void)
{
    h3vk2_sol_head_cfg cfg;
    memset(&cfg, 0, sizeof cfg);
    cfg.dim = 2048; cfg.heads = 32; cfg.dh = 64; cfg.ffn = 8192;
    cfg.nblocks = 8; cfg.in_ch = 5376; cfg.eh = 2; cfg.ew = 2;
    cfg.block_index_base = 24 - 8;   /* the head is the last 8 of 24 decoder layers */
    cfg.eps = 1e-5f;

    char err[512] = {0};
    h3vk2_dwd_weights *w = h3vk2_dwd_weights_load(ADAPTER, &cfg, 1e-5f, err, sizeof err);
    if (!w) { printf("FAIL: load: %s\n", err); return 1; }
    printf("ok  : adapter loaded, f32 arena = %.3f GB\n",
           (double)h3vk2_dwd_weights_bytes(w) / 1e9);

    const h3vk2_sol_head_w *hw = h3vk2_dwd_head_w(w);
    CHECK(hw && hw->fe_w && hw->blocks && hw->proj_w && hw->first_w, "all head weight pointers non-NULL");
    CHECK(hw->blocks[7].w2 != NULL && hw->blocks[0].qkv_w != NULL, "block 0 and block 7 populated");

    /* ---- norm invariant: ||dequantised|| == ||int8 * scale|| for block 0 qkv ---- */
    {
        wubumm_st_t *st = wubumm_st_open(ADAPTER);
        CHECK(st != NULL, "store reopens for the invariant check");
        const char *nm = "dwd_pixel_refiner.blocks.0.attn.to_qkv.weight";
        const int8_t *raw = wubumm_st_get_raw(st, nm, ST_DTYPE_I8);
        float *scale = malloc(sizeof(float) * 6144);
        CHECK(raw != NULL && scale != NULL, "raw int8 + scale table read");
        CHECK(wubumm_st_get_f32_direct(st, "dwd_pixel_refiner.blocks.0.attn.to_qkv.weight_scale",
                                       scale, 6144) == 0, "scale table decoded");

        double s_unrot = 0.0;
        for (int r = 0; r < 6144; r++) {
            const double s = (double)scale[r];
            for (int c = 0; c < 2048; c++) {
                const double v = (double)raw[(size_t)r * 2048 + c] * s;
                s_unrot += v * v;
            }
        }
        double s_loaded = 0.0;
        for (size_t i = 0; i < (size_t)6144 * 2048; i++) {
            const double v = (double)hw->blocks[0].qkv_w[i];
            s_loaded += v * v;
        }
        const double rel = fabs(sqrt(s_loaded) - sqrt(s_unrot)) / sqrt(s_unrot);
        CHECK(rel < 1e-4, "ConvRot norm preserved: ||dequant|| vs ||int8*scale|| rel err %.3e", rel);
        printf("     ||unrot|| = %.6f   ||loaded|| = %.6f\n", sqrt(s_unrot), sqrt(s_loaded));
        free(scale);
        wubumm_st_close(st);
    }

    /* ---- real norm-out: t_emb = 0 must reproduce the bias exactly ---- */
    {
        const h3vk2_dwd_norm_out_w *nw = h3vk2_dwd_normout_w(w);
        CHECK(nw && nw->linear_w && nw->linear_b, "dwd_norm_out weights loaded");
        float t_emb_zero[8] = {0};
        h3vk2_dwd_norm_out_cfg ncfg = { cfg.in_ch, 8, 1e-5f };
        h3vk2_dwd_norm_out *no = h3vk2_dwd_norm_out_build(&ncfg, nw, t_emb_zero, 1);
        CHECK(no != NULL, "norm-out built from the real 10,752-wide projection");
        float *sc = malloc(sizeof(float) * cfg.in_ch), *sh = malloc(sizeof(float) * cfg.in_ch);
        CHECK(sc && sh && h3vk2_dwd_norm_out_modulation(no, 0, sc, sh) == 0, "modulation extracted");
        double maxdiff = 0.0;
        for (int i = 0; i < cfg.in_ch; i++) {
            double d1 = fabs((double)sc[i] - (double)nw->linear_b[i]);
            double d2 = fabs((double)sh[i] - (double)nw->linear_b[cfg.in_ch + i]);
            if (d1 > maxdiff) maxdiff = d1;
            if (d2 > maxdiff) maxdiff = d2;
        }
        CHECK(maxdiff < 1e-5, "silu(0)=0 => modulation == bias exactly (max |diff| %.3e)", maxdiff);
        free(sc); free(sh);
        h3vk2_dwd_norm_out_free(no);
    }

    h3vk2_dwd_weights_free(w);
    printf("\n%s (%d failure%s)\n", fails ? "GATE FAILED" : "GATE PASSED", fails, fails == 1 ? "" : "s");
    return fails ? 1 : 0;
}
