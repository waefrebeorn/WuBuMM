#ifndef H3_BLOCKMAP_H
#define H3_BLOCKMAP_H

#include <stdlib.h>
#include <string.h>

/* Parse a comma-separated list of physical block indices to skip.
 * Returns the number of kept physical indices written to phys[] (max_cap).
 * drop[] must have at least max_cap entries and is set to 1 for skipped
 * physical indices. Invalid or out-of-range values are ignored. */
static int h3_build_block_map(const char *spec, int layers, int max_cap,
                              int *drop, int *phys)
{
    int n = 0;
    if (!drop || !phys || layers <= 0 || max_cap <= 0) return 0;
    for (int i = 0; i < layers && i < max_cap; i++) drop[i] = 0;
    if (spec && *spec) {
        const char *p = spec;
        while (*p) {
            while (*p == ',' || *p == ' ') p++;
            if (!*p) break;
            char *end = NULL;
            long v = strtol(p, &end, 10);
            if (end == p) break;
            if (v >= 0 && v < layers && v < max_cap) drop[(int)v] = 1;
            p = end;
        }
    }
    for (int i = 0; i < layers && n < max_cap; i++)
        if (!drop[i]) phys[n++] = i;
    return n;
}

#endif
