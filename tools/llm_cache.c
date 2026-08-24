/* llm_cache.c — G1: Global-LLM hidden-state cache keyed on (caption, lyrics).
 * The 8B LLM is deterministic given the token sequence: identical tokens in →
 * identical hiddens out. Re-renders (different denoise seeds, LoRA variants,
 * quality experiments) skip the ~225 s LLM pass entirely.
 * Cache file: FNV-1a-64(tokens) -> header + hiddens [n][HIDDEN] F32.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include "wubumm_cond_enc.h" /* for HIDDEN via e2e; keep local to avoid coupling */

#define LLC_HIDDEN 4096
#define LLC_MAGIC 0x57424C43u /* WBLC */

static uint64_t fnv1a(const int *tokens, int n) {
    uint64_t h = 1469598103934665603ull;
    for (int i = 0; i < n; i++) {
        h ^= (uint64_t)(uint32_t)tokens[i];
        h *= 1099511628211ull;
    }
    /* fold in count so [A,B] != [A,B,C,D] prefixes */
    h ^= (uint64_t)(uint32_t)n;
    h *= 1099511628211ull;
    return h;
}

int wubumm_llm_cache_probe_path(char *path, size_t pathsz,
                                const int *tokens, int n_tokens) {
    snprintf(path, pathsz, "E:/WuBuMM/build/llm_cache/%016llx.bin",
             (unsigned long long)fnv1a(tokens, n_tokens));
    FILE *f = fopen(path, "rb");
    if (!f) return 0;
    uint32_t magic = 0, n = 0, hid = 0;
    if (fread(&magic, 4, 1, f) != 1 || fread(&n, 4, 1, f) != 1 ||
        fread(&hid, 4, 1, f) != 1 || magic != LLC_MAGIC ||
        n != (uint32_t)n_tokens || hid != LLC_HIDDEN) { fclose(f); return 0; }
    fclose(f);
    return 1;
}

int wubumm_llm_cache_load(const char *path, float *hiddens, int n_tokens) {
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    uint32_t hdr[3];
    if (fread(hdr, 4, 3, f) != 3) { fclose(f); return -1; }
    size_t want = (size_t)n_tokens * LLC_HIDDEN;
    size_t got = fread(hiddens, sizeof(float), want, f);
    fclose(f);
    return got == want ? 0 : -1;
}

int wubumm_llm_cache_store(const char *path, const float *hiddens, int n_tokens) {
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    uint32_t hdr[3] = { LLC_MAGIC, (uint32_t)n_tokens, LLC_HIDDEN };
    fwrite(hdr, 4, 3, f);
    fwrite(hiddens, sizeof(float), (size_t)n_tokens * LLC_HIDDEN, f);
    fclose(f);
    return 0;
}
