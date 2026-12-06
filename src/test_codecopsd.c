/* test_codecopsd.c — hand-checkable gate for the CodecOPSD pruning port.
 * Build:
 *   gcc -std=c11 -O2 -Wall -Wextra -Werror -Isrc src/test_codecopsd.c \
 *       src/wubumm_codecopsd.c -lm -o build/test_codecopsd.exe
 */
#include "wubumm_codecopsd.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

static int fails;
#define CHECK(c, msg) do { if (c) printf("ok  : %s\n", msg); else { printf("FAIL: %s\n", msg); fails++; } } while (0)
#define NEAR(a,b,t) (fabs((double)(a)-(double)(b)) <= (t))

int main(void)
{
    /* frame_groups: clip of 17, then every 4th frame */
    int g[64];
    int n = codecopsd_frame_groups(100, g, 64);
    CHECK(n > 0, "frame_groups(100) produced groups");
    CHECK(g[0] == 0 && g[1] == 1 && g[2] == 5 && g[3] == 9 && g[4] == 13, "first clip: 0,1,5,9,13");
    CHECK(g[5] == 17, "second clip starts at 17");
    int expect2 = 17 + 1;
    CHECK(g[6] == expect2, "second clip continues at 18");

    /* 2 frames of planes, token grid 1x1 (2x2 macroblocks) */
    int32_t motion[2][4] = { { 0, 4, 9, 0 }, { 0, 0, 0, 0 } };
    int32_t res[2][4]    = { { 0, 0, 0, 0 }, { 10, 0, 0, 0 } };
    uint8_t skip[2][4]   = { { 1, 0, 0, 1 }, { 0, 1, 1, 1 } };
    codecopsd_planes p[2] = {
        { motion[0], res[0], skip[0] },
        { motion[1], res[1], skip[1] },
    };
    int starts[2] = { 0, 1 };
    float mt[2], rt[2];
    CHECK(codecopsd_pool(p, 2, starts, 2, 1, 1, mt, rt) == 0, "pool runs on a 1x1 token grid");
    /* token 0 (frame 0): skipped MBs ignored -> max motion among MBs 1,2 = 9 -> sqrt(9) = 3 */
    CHECK(NEAR(mt[0], 3.0, 1e-6), "motion pooled as sqrt(max) = 3");
    /* token 1 (frame 1): MB0 not skipped, res 10 -> res_tok = 10/1024 */
    CHECK(NEAR(rt[1], 10.0 / 1024.0, 1e-9), "residual pooled /token_px^2");

    /* threshold: keep when motion >= tau_m OR res > tau_r */
    codecopsd_thresh t = { 1.0f, 0.001f, 0.0f, 1.0f };
    uint8_t keep[2];
    CHECK(codecopsd_threshold_mask(mt, rt, 2, &t, 480, 640, keep) == 0, "threshold_mask runs");
    CHECK(keep[0] == 1, "tau_m at 480x640 is 1.0 -> motion 3 kept");
    /* token 1: motion 0, residual 10/1024 = 0.00977 > tau_r 0.001 -> kept */
    CHECK(keep[1] == 1, "residual 0.00977 > tau_r 0.001 -> kept");

    /* a high residual threshold must drop it, proving the residual branch is live */
    codecopsd_thresh t2 = { 1.0f, 0.02f, 0.0f, 1.0f };
    CHECK(codecopsd_threshold_mask(mt, rt, 2, &t2, 480, 640, keep) == 0, "threshold_mask with tau_r=0.02");
    CHECK(keep[1] == 0, "residual 0.00977 < tau_r 0.02 and motion 0 -> dropped");

    /* percentile rank: values 1,2,2,4 -> ranks 0, 0.5, 0.5, 1 (ties share the mean rank) */
    float v[4] = { 1.f, 2.f, 2.f, 4.f }, r[4];
    CHECK(codecopsd_percentile_rank(v, 4, r) == 0, "percentile_rank runs");
    CHECK(NEAR(r[0], 0.0, 1e-6) && NEAR(r[1], 0.5, 1e-6) && NEAR(r[2], 0.5, 1e-6) && NEAR(r[3], 1.0, 1e-6),
          "ranks 0, 0.5, 0.5, 1 with mean-rank ties");

    /* constant input: ranks all zero, not NaN */
    float c[3] = { 7.f, 7.f, 7.f }, rc[3];
    codecopsd_percentile_rank(c, 3, rc);
    CHECK(rc[0] == 0.f && rc[1] == 0.f && rc[2] == 0.f, "constant input ranks to zeros");

    /* min-max normalise */
    float m[4] = { 2.f, 4.f, 6.f, 8.f };
    codecopsd_minmax_normalize(m, 4);
    CHECK(m[0] == 0.f && m[3] == 1.f && NEAR(m[1], 1.0/3.0, 1e-6), "minmax maps to [0,1]");

    /* drop rate */
    uint8_t k[4] = { 1, 0, 0, 0 };
    CHECK(NEAR(codecopsd_drop_rate(k, 4), 0.75, 1e-9), "drop rate 3/4 = 0.75");
    CHECK(codecopsd_kept_count(k, 4) == 1, "kept count 1");

    printf("\n%s (%d failure%s)\n", fails ? "GATE FAILED" : "GATE PASSED", fails, fails == 1 ? "" : "s");
    return fails ? 1 : 0;
}
