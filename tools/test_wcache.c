/* test_wcache.c - exercise the weight cache against the real H3 access pattern.
 *
 * The engine walks 50 blocks once per diffusion step. Measured costs on this rig (RTX 2080 SUPER,
 * 448x256 geometry): 17.6 ms of INT8->f32 dequant per block, 465 ms of wall per block. So a hit
 * saves the dequant, and the hit rate decides whether the VRAM tier is worth its capacity.
 *
 * This is a policy model, not a GPU test: it proves the slot geometry and the LRU arithmetic before
 * any Vulkan code is wired to them.
 */
#include "../src/wubumm_wcache.h"

#include <stdio.h>
#include <stdlib.h>

#define BLOCKS      50
#define INT8_BLK    (385ull * 1024 * 1024)
#define DEQUANT_MS  17.6
#define BLOCK_MS    465.0

static void run(const char *label, uint64_t budget_mb, int steps) {
    uint64_t budget = budget_mb * 1024ull * 1024ull;
    wubumm_wcache_t *c = wubumm_wcache_create(budget, INT8_BLK);
    if (!c) {
        printf("%-22s budget %4llu MB: does not fit one %.0f MB slot\n",
               label, (unsigned long long)budget_mb, (double)(INT8_BLK * 2) / (1024.0 * 1024.0));
        return;
    }
    uint64_t cold = 0, hits = 0;
    for (int s = 0; s < steps; s++) {
        for (uint32_t b = 0; b < BLOCKS; b++) {
            int hit = 0;
            (void)wubumm_wcache_acquire(c, b, &hit);
            if (hit) hits++;
            else if (s == 0) cold++;
        }
    }
    wubumm_wcache_stats_t st;
    wubumm_wcache_get_stats(c, &st);
    const uint64_t visits = (uint64_t)steps * BLOCKS;
    const double saved_ms = (double)(visits - (uint64_t)(BLOCKS * steps - hits) - cold) * 0.0; /* see below */
    (void)saved_ms;
    /* Every miss costs a dequant; the cold pass would have paid them anyway. */
    const uint64_t warm_misses = st.misses - cold;
    const double saved = (double)(visits - st.misses) * DEQUANT_MS / 1000.0;
    const double extra = (double)warm_misses * DEQUANT_MS / 1000.0;
    printf("%-22s %2u slots (%5.2f GB)  hit %5.1f%%  dequant saved %5.2f s  paid %5.2f s  net %+5.2f s of %5.1f s\n",
           label, wubumm_wcache_slots(c),
           (double)wubumm_wcache_slots(c) * (double)wubumm_wcache_stride(c) / 1073741824.0,
           100.0 * (double)hits / (double)visits,
           (double)hits * DEQUANT_MS / 1000.0, extra, saved - extra,
           (double)visits * DEQUANT_MS / 1000.0);
    wubumm_wcache_destroy(c);
}

int main(void) {
    printf("slot stride = 2 x INT8 (tiled over itself). %.0f MB INT8 -> %.0f MB slot.\n\n",
           (double)INT8_BLK / 1048576.0, (double)(INT8_BLK * 2) / 1048576.0);

    /* Sanity: the policy itself works. Give it a cache that holds the whole 50-block model and a
     * cyclic scan should hit on every visit after the first pass. If this line is not ~83% for
     * 6 steps, the LRU is broken rather than the geometry being hopeless. */
    printf("CONTROL - cache big enough to hold all 50 blocks (38.5 GB, fictional card):\n");
    run("whole model resident", 40960, 6);
    printf("\n");

    printf("REAL CARD - 6 steps, 300 block visits, 50-block working set:\n");
    for (uint64_t mb = 2048; mb <= 8192; mb += 1536)
        run("tiled-over-itself", mb, 6);
    printf("\nREAL CARD - 2 steps (pi2step), 100 block visits:\n");
    for (uint64_t mb = 2048; mb <= 8192; mb += 1536)
        run("tiled-over-itself", mb, 2);
    return 0;
}
