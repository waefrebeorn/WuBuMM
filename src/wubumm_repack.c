/*
 * wubumm_repack.c — WuBuMM engine: weight repacking for cache-friendly GEMM.
 *
 * Cache-blocked layout: weights are stored as blocks of [BM, BK] submatrices,
 * where BM × BK fits in L1 cache. This ensures the inner gemv loop reads
 * a contiguous, cache-resident tile of weights.
 *
 * For the Ryzen 5 3600: L1d = 32KB, L2 = 512KB, L3 = 32MB.
 * BM = 64, BK = 256 → 64 × 256 × 2 bytes (BF16) = 32KB = L1d size.
 */
#include "wubumm_repack.h"

#include <stdlib.h>
#include <string.h>
#include <stdint.h>

#define CACHE_BM  64   /* M-block: 64 rows fit in L1 with BK=256 */
#define CACHE_BK  256  /* K-block: 256 cols × 64 rows × 2B = 32KB */

int wubumm_repack_block_m(void) { return CACHE_BM; }
int wubumm_repack_block_k(void) { return CACHE_BK; }

/* Aligned alloc helper */
static void *aligned_alloc_64(size_t size) {
    void *p = NULL;
#ifdef _WIN32
    p = _aligned_malloc(size, 64);
#else
    if (posix_memalign(&p, 64, size) != 0) p = NULL;
#endif
    return p;
}

static void aligned_free(void *p) {
#ifdef _WIN32
    _aligned_free(p);
#else
    free(p);
#endif
}

/* F32 -> BF16 round-to-nearest-even */
static uint16_t f32_to_bf16(float v) {
    uint32_t u; memcpy(&u, &v, 4);
    uint32_t rounded = (u + 0x7fff + ((u >> 16) & 1)) >> 16;
    return (uint16_t)rounded;
}

uint16_t *wubumm_repack_bf16(const float *src, int M, int K) {
    if (!src || M <= 0 || K <= 0) return NULL;

    /* Allocate repacked buffer: same size, 64-byte aligned */
    size_t total = (size_t)M * K;
    uint16_t *dst = (uint16_t *)aligned_alloc_64(total * sizeof(uint16_t) + 64);
    if (!dst) return NULL;

    /* Repack into [BM, BK] blocks */
    int nbm = (M + CACHE_BM - 1) / CACHE_BM;
    int nbk = (K + CACHE_BK - 1) / CACHE_BK;

    /* Zero-init for padding */
    memset(dst, 0, total * sizeof(uint16_t));

    size_t dst_idx = 0;
    for (int bm = 0; bm < nbm; bm++) {
        int m_start = bm * CACHE_BM;
        int m_end = m_start + CACHE_BM;
        if (m_end > M) m_end = M;

        for (int bk = 0; bk < nbk; bk++) {
            int k_start = bk * CACHE_BK;
            int k_end = k_start + CACHE_BK;
            if (k_end > K) k_end = K;

            /* Copy this [BM, BK] block row-major */
            for (int m = m_start; m < m_end; m++) {
                const float *src_row = src + (size_t)m * K;
                for (int k = k_start; k < k_end; k++) {
                    dst[(size_t)m * K + k] = f32_to_bf16(src_row[k]);
                }
            }
        }
    }
    return dst;
}

uint16_t *wubumm_repack_f32_to_bf16(const float *src, int M, int K) {
    if (!src || M <= 0 || K <= 0) return NULL;

    size_t total = (size_t)M * K;
    uint16_t *dst = (uint16_t *)aligned_alloc_64(total * sizeof(uint16_t) + 64);
    if (!dst) return NULL;

    /* Convert F32 -> BF16 in blocked order for cache friendliness */
    int nbm = (M + CACHE_BM - 1) / CACHE_BM;
    int nbk = (K + CACHE_BK - 1) / CACHE_BK;

    for (int bm = 0; bm < nbm; bm++) {
        int m_start = bm * CACHE_BM;
        int m_end = m_start + CACHE_BM;
        if (m_end > M) m_end = M;

        for (int bk = 0; bk < nbk; bk++) {
            int k_start = bk * CACHE_BK;
            int k_end = k_start + CACHE_BK;
            if (k_end > K) k_end = K;

            for (int m = m_start; m < m_end; m++) {
                const float *src_row = src + (size_t)m * K;
                size_t dst_offset = (size_t)m * K;
                for (int k = k_start; k < k_end; k++) {
                    dst[dst_offset + k] = f32_to_bf16(src_row[k]);
                }
            }
        }
    }
    return dst;
}
