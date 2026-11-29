/* h3vk2_rng.h — the two noise generators the H3 pipeline draws from.
 *
 * Extracted from h3vk2_safetensors_v2.c (4,015-line monolith) on 2026-11-29.
 * Self-contained: stdint only. State lives in the .c file, so callers cannot corrupt it.
 */
#ifndef H3VK2_RNG_H
#define H3VK2_RNG_H

#include <stdint.h>

/* Spec-deterministic generator (LCG 1664525/1013904223), per diffusers
 * MiniMaxH3PrepareLatentsStep: conditioning -> video latent -> audio rows. H3_SEED drives it. */
void     spec_rng_seed(uint32_t seed);
uint32_t spec_rng_next(void);
float    spec_gauss(void);   /* N(0,1) via Box-Muller on the spec generator */

/* Legacy rand()-based N(0,1) (Marsaglia polar). Kept because older paths still call it. */
float    gauss_rand(void);

/* The third generator that had been copy-pasted into three files: a 15-bit LCG (1103515245/12345)
 * feeding Box-Muller. Seed it with gauss_seed_set(); gauss_next() is exposed for kernels that want
 * the raw draw. */
void         gauss_seed_set(unsigned int seed);
unsigned int gauss_next(void);
float        gauss_rand_lcg(void);

#endif /* H3VK2_RNG_H */
