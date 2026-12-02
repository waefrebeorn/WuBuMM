#include "wubumm_wcache.h"

#include <stdlib.h>
#include <string.h>

struct wubumm_wcache {
    uint32_t nslots;
    uint64_t stride;            /* 2 * int8_bytes_per_block */
    uint64_t int8_bytes;
    uint32_t *block_of;         /* [nslots] block index, or WCACHE_EMPTY */
    uint64_t *last_use;         /* [nslots] LRU stamp */
    uint64_t clock;
    wubumm_wcache_stats_t st;
};

#define WCACHE_EMPTY 0xFFFFFFFFu

wubumm_wcache_t *wubumm_wcache_create(uint64_t budget_bytes, uint64_t int8_bytes_per_block) {
    if (int8_bytes_per_block == 0) return NULL;
    /* A slot holds the INT8 source and its f16 expansion: the expansion is 2 bytes per element
     * where the source is 1, so the slot is exactly twice the source. */
    const uint64_t stride = int8_bytes_per_block * 2u;
    if (stride == 0 || budget_bytes < stride) return NULL;
    uint64_t n = budget_bytes / stride;
    if (n == 0) return NULL;
    if (n > 4096u) n = 4096u;

    wubumm_wcache_t *c = calloc(1, sizeof *c);
    if (!c) return NULL;
    c->nslots = (uint32_t)n;
    c->stride = stride;
    c->int8_bytes = int8_bytes_per_block;
    c->block_of = malloc((size_t)c->nslots * sizeof *c->block_of);
    c->last_use = calloc((size_t)c->nslots, sizeof *c->last_use);
    if (!c->block_of || !c->last_use) {
        free(c->block_of); free(c->last_use); free(c);
        return NULL;
    }
    for (uint32_t i = 0; i < c->nslots; i++) c->block_of[i] = WCACHE_EMPTY;
    return c;
}

void wubumm_wcache_destroy(wubumm_wcache_t *c) {
    if (!c) return;
    free(c->block_of);
    free(c->last_use);
    free(c);
}

/* LRU victim: an empty slot first, otherwise the least recently used. Scanning is O(nslots) with
 * nslots <= 4096 on one acquire per block per step, i.e. a few thousand comparisons per step - it
 * cannot matter against a 465 ms block. */
static uint32_t pick_victim(wubumm_wcache_t *c) {
    uint32_t best = 0;
    uint64_t best_use = UINT64_MAX;
    for (uint32_t i = 0; i < c->nslots; i++) {
        if (c->block_of[i] == WCACHE_EMPTY) return i;
        if (c->last_use[i] < best_use) { best_use = c->last_use[i]; best = i; }
    }
    c->st.evictions++;
    return best;
}

uint32_t wubumm_wcache_acquire(wubumm_wcache_t *c, uint32_t block, int *hit) {
    if (hit) *hit = 0;
    if (!c || c->nslots == 0) return 0;
    for (uint32_t i = 0; i < c->nslots; i++) {
        if (c->block_of[i] == block) {
            c->last_use[i] = ++c->clock;
            c->st.hits++;
            if (hit) *hit = 1;
            return i;
        }
    }
    const uint32_t s = pick_victim(c);
    c->block_of[s] = block;
    c->last_use[s] = ++c->clock;
    c->st.misses++;
    return s;
}

uint32_t wubumm_wcache_slots(const wubumm_wcache_t *c) { return c ? c->nslots : 0; }
uint64_t wubumm_wcache_stride(const wubumm_wcache_t *c) { return c ? c->stride : 0; }
uint64_t wubumm_wcache_src_off(const wubumm_wcache_t *c, uint32_t slot) {
    return (c && slot < c->nslots) ? (uint64_t)slot * c->stride : 0;
}
uint64_t wubumm_wcache_dst_off(const wubumm_wcache_t *c, uint32_t slot) {
    return (c && slot < c->nslots) ? (uint64_t)slot * c->stride + c->int8_bytes : 0;
}

void wubumm_wcache_get_stats(const wubumm_wcache_t *c, wubumm_wcache_stats_t *out) {
    if (!out) return;
    memset(out, 0, sizeof *out);
    if (c) *out = c->st;
}
