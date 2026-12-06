/* test_dwd_norm_out.c — hand-derivable gate for h3vk2_dwd_norm_out.
 *
 * No reference generator needed: every expectation below follows by hand from
 *   scale, shift = linear(silu(t_emb)).chunk(2)
 *   y = layer_norm(x, eps) * (1 + scale[row]) + shift[row]
 *
 *   silu(0) = 0        -> modulation == bias exactly
 *   silu(1) = 0.7310585786300049
 *   layer_norm of a zero-mean, unit-variance vector == the vector itself (to rounding)
 *
 * Build (MSYS2):
 *   gcc -std=c11 -O2 -Wall -Wextra -Werror -Isrc src/test_dwd_norm_out.c \
 *       src/h3vk2_dwd_norm_out.c -lm -o build/test_dwd_norm_out.exe
 */
#include "h3vk2_dwd_norm_out.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int fails;

#define CHECK(cond, fmt, ...) do {                                  \
    if (!(cond)) { printf("FAIL: " fmt "\n", ##__VA_ARGS__); fails++; } \
    else         { printf("ok  : " fmt "\n", ##__VA_ARGS__); }        \
} while (0)

#define NEAR(a, b, tol) (fabs((double)(a) - (double)(b)) <= (tol))

int main(void)
{
    enum { H = 4, T = 2, ROWS = 3 };
    /* linear_w[out][in], out = 2*H = 8 */
    static const float lw[2 * H][T] = {
        { 0.5f, -0.25f }, { 1.0f,  2.0f }, { -3.0f, 0.0f }, { 0.75f, 0.75f },
        { 0.1f,  0.2f }, { -0.5f,  0.5f }, { 2.0f, -2.0f }, { 0.0f,  1.5f },
    };
    static const float lb[2 * H] = { 0.11f, 0.22f, 0.33f, 0.44f, 0.55f, 0.66f, 0.77f, 0.88f };

    h3vk2_dwd_norm_out_cfg cfg = { H, T, 1e-5f };
    h3vk2_dwd_norm_out_w   w   = { &lw[0][0], lb };

    /* row 0: t_emb = 0 -> silu = 0 -> modulation is exactly the bias */
    float t_emb[ROWS * T] = { 0, 0,  1, 0,  0, 1 };
    h3vk2_dwd_norm_out *o = h3vk2_dwd_norm_out_build(&cfg, &w, t_emb, ROWS);
    CHECK(o != NULL, "build with real-shaped (small) weights");

    float scale[H], shift[H];
    CHECK(h3vk2_dwd_norm_out_modulation(o, 0, scale, shift) == 0, "modulation row 0");

    int bias_ok = 1;
    for (int i = 0; i < H; i++) {
        if (!NEAR(scale[i], lb[i], 1e-7f)) bias_ok = 0;
        if (!NEAR(shift[i], lb[H + i], 1e-7f)) bias_ok = 0;
    }
    CHECK(bias_ok, "t_emb=0 => scale==bias[0:H], shift==bias[H:2H] (silu(0)=0)");

    /* row 1: t_emb = (1, 0) -> out[o] = b[o] + W[o][0] * silu(1) */
    const double s1 = 1.0 / (1.0 + exp(-1.0));
    CHECK(h3vk2_dwd_norm_out_modulation(o, 1, scale, shift) == 0, "modulation row 1");
    int w_ok = 1;
    for (int o2 = 0; o2 < 2 * H; o2++) {
        const double want = (double)lb[o2] + (double)lw[o2][0] * s1;
        const float  got  = (o2 < H) ? scale[o2] : shift[o2 - H];
        if (!NEAR(got, want, 1e-6)) { w_ok = 0; printf("     out[%d] got %.7f want %.7f\n", o2, got, want); }
    }
    CHECK(w_ok, "row-major [out][in] layout + silu(1)=0.7310586 verified on all 8 outputs");

    /* layer_norm identity: a zero-mean vector with UNIT variance passes through unchanged.
     * For 4 elements of +-a: variance = a^2/2, so a = sqrt(2) = 1.41421356.
     * Row 1 uses +-1.34164079/+-0.44721360, whose variance is exactly (1.8+0.2+0.2+1.8)/4 = 1. */
    const float a0 = 1.41421356f;
    const float a1 = 1.34164079f, a2 = 0.44721360f;
    float x[H * 2] = { -a0, 0.0f, 0.0f, a0,
                       -a1, -a2, a2, a1 };
    float before[H * 2];
    memcpy(before, x, sizeof x);
    CHECK(h3vk2_dwd_norm_out_apply(o, x, 2, 0) == 0, "apply 2 rows, row 0");
    int ln_ok = 1;
    for (int r = 0; r < 2; r++)
        for (int d = 0; d < H; d++) {
            const float want = before[r * H + d] * (1.0f + lb[d]) + lb[H + d];
            if (!NEAR(x[r * H + d], want, 2e-5f)) { ln_ok = 0;
                printf("     r%d d%d got %.7f want %.7f\n", r, d, x[r * H + d], want); }
        }
    CHECK(ln_ok, "layer_norm(zero-mean unit-var) == identity, then *(1+scale)+shift");

    /* out-of-range row must be rejected, not silently clamped */
    CHECK(h3vk2_dwd_norm_out_apply(o, x, 1, ROWS) == -1, "row >= n_rows rejected");
    CHECK(h3vk2_dwd_norm_out_apply(o, x, 1, -1) == -1, "row < 0 rejected");
    CHECK(h3vk2_dwd_norm_out_build(NULL, &w, t_emb, ROWS) == NULL, "NULL cfg rejected");

    h3vk2_dwd_norm_out_free(o);
    printf("\n%s (%d failure%s)\n", fails ? "GATE FAILED" : "GATE PASSED", fails, fails == 1 ? "" : "s");
    return fails ? 1 : 0;
}
