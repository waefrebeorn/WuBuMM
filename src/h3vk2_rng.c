/* h3vk2_rng.c — see h3vk2_rng.h. Extracted from h3vk2_safetensors_v2.c. */
#include "h3vk2_rng.h"

#include <math.h>
#include <stdlib.h>

/* One generator for all noise draws, per diffusers MiniMaxH3PrepareLatentsStep:
 * conditioning -> video latent tensor -> audio rows. H3_SEED enables it. */
static uint32_t spec_rng_state = 0;

void spec_rng_seed(uint32_t seed) { spec_rng_state = seed; }

uint32_t spec_rng_next(void) {
    spec_rng_state = spec_rng_state * 1664525u + 1013904223u;
    return spec_rng_state;
}

float spec_gauss(void) {
    static int has_spare = 0;
    static float spare = 0.0f;
    if (has_spare) { has_spare = 0; return spare; }
    float u1 = (float)(spec_rng_next() >> 8) / 16777216.0f;
    if (u1 < 1e-7f) u1 = 1e-7f;
    float u2 = (float)(spec_rng_next() >> 8) / 16777216.0f;
    float mag = sqrtf(-2.0f * logf(u1));
    spare = mag * sinf(2.0f * 3.14159265f * u2);
    has_spare = 1;
    return mag * cosf(2.0f * 3.14159265f * u2);
}

float gauss_rand(void) {
    static int has_spare = 0;
    static float spare;
    if (has_spare) { has_spare = 0; return spare; }
    float u1, u2, s;
    do {
        u1 = 2.0f * (float)rand() / RAND_MAX - 1.0f;  /* Map to (-1, 1) */
        u2 = 2.0f * (float)rand() / RAND_MAX - 1.0f;
        s = u1 * u1 + u2 * u2;
    } while (s >= 1.0f || s == 0.0f);
    s = sqrtf(-2.0f * logf(s) / s);
    has_spare = 1; spare = u2 * s;
    return u1 * s;
}

/* ---- 15-bit LCG + Box-Muller (was duplicated in h3vk2_safetensors.c, h3vk2_video.c and
 * h3vk2_video_conditioned.c; consolidated here 2026-11-29). ---- */
static unsigned int g_lcg_state = 0;

void gauss_seed_set(unsigned int seed) { g_lcg_state = seed; }

unsigned int gauss_next(void) {
    g_lcg_state = g_lcg_state * 1103515245u + 12345u;
    return (g_lcg_state >> 16) & 0x7FFF;
}

float gauss_rand_lcg(void) {
    float u1, u2;
    do { u1 = (float)gauss_next() / 32768.0f; } while (u1 <= 0.0001f);
    u2 = (float)gauss_next() / 32768.0f;
    return sqrtf(-2.0f * logf(u1)) * cosf(2.0f * 3.14159265f * u2);
}
