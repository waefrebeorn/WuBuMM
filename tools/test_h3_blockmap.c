#include <assert.h>
#include <stdio.h>
#include "h3_blockmap.h"

int main(void)
{
    int drop[64] = {0}, phys[64] = {0};

    /* No drop: identity mapping, all 50 blocks kept. */
    int n = h3_build_block_map(NULL, 50, 64, drop, phys);
    assert(n == 50);
    for (int i = 0; i < n; i++) assert(phys[i] == i);

    /* H3-Tiny reference plan: eight physical blocks removed. */
    n = h3_build_block_map("6,7,8,9,10,11,13,15", 50, 64, drop, phys);
    assert(n == 42);
    assert(drop[6] && drop[7] && drop[8] && drop[9]);
    assert(drop[10] && drop[11] && drop[13] && drop[15]);
    int k = 0;
    for (int i = 0; i < 50; i++) {
        if (drop[i]) continue;
        assert(phys[k] == i);
        k++;
    }
    assert(k == 42);
    assert(phys[0] == 0 && phys[41] == 49);
    assert(phys[6] == 12 && phys[12] == 20); /* remap around dropped runs */

    /* Out-of-range and empty entries are ignored. */
    n = h3_build_block_map("99,-1,, 5", 50, 64, drop, phys);
    assert(n == 49 && drop[5] && phys[4] == 4 && phys[5] == 6 && phys[48] == 49);

    printf("H3_BLOCKMAP: PASS (identity=50, tiny=42, remap ok, invalid ignored)\n");
    return 0;
}
