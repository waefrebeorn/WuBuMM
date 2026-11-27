/* test_h3_text_cache.c — the key must not be able to lie.
 *
 * A stale hit here conditions the model on the wrong prompt and the only symptom is a video about
 * something else, so the cases below attack the key rather than the happy path: every field
 * mismatched on its own, a wrong magic, a truncated payload, and trailing garbage. Each must be a
 * MISS, and a miss must leave the caller's buffer untouched.
 *
 * All CPU; no device.
 */
#include "../src/h3_text_cache.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int fails = 0;

static void check(int cond, const char *what) {
    printf("  %s  %s\n", cond ? "PASS" : "FAIL", what);
    if (!cond) fails++;
}

#define TOK 3
#define HID 4
#define N (TOK * HID)

static void fill(float *v, float base) { for (int i = 0; i < N; i++) v[i] = base + (float)i; }

int main(void) {
    const char *path = "build/test_text_cache.bin";
    h3_text_cache_key_t key = { TOK, HID, 1234567, 987654, 0xABCDEF0123456789ULL };
    float src[N], dst[N], sentinel[N];
    fill(src, 1.0f);
    fill(sentinel, -99.0f);

    printf("== h3_text_cache ==\n");

    /* no cache yet => miss */
    remove(path);
    memcpy(dst, sentinel, sizeof dst);
    check(h3_text_cache_load(path, &key, dst) != 0, "missing file is a miss");
    check(dst[0] == sentinel[0], "a miss does not touch the caller's buffer");

    /* store then hit */
    check(h3_text_cache_store(path, &key, src) == 0, "store succeeds");
    memcpy(dst, sentinel, sizeof dst);
    check(h3_text_cache_load(path, &key, dst) == 0, "exact key hits");
    check(memcmp(dst, src, sizeof src) == 0, "payload round-trips byte-for-byte");

    /* every key field, on its own */
    h3_text_cache_key_t k2;
    k2 = key; k2.tokens = TOK + 1;
    check(h3_text_cache_load(path, &k2, dst) != 0, "token count mismatch is a miss");
    k2 = key; k2.hidden = HID + 1;
    check(h3_text_cache_load(path, &k2, dst) != 0, "hidden mismatch is a miss");
    k2 = key; k2.src_size = key.src_size + 1;
    check(h3_text_cache_load(path, &k2, dst) != 0, "source size mismatch is a miss");
    k2 = key; k2.src_mtime = key.src_mtime + 1;
    check(h3_text_cache_load(path, &k2, dst) != 0, "source mtime mismatch is a miss");
    k2 = key; k2.src_hash = key.src_hash ^ 1ULL;
    check(h3_text_cache_load(path, &k2, dst) != 0,
          "content hash mismatch is a miss (same size AND mtime, different prompt)");

    /* corrupted magic */
    {
        FILE *f = fopen(path, "r+b");
        const unsigned bad = 0xDEADBEEFu;
        int ok = (f != NULL);
        if (f) { fwrite(&bad, sizeof bad, 1, f); fclose(f); }
        check(ok && h3_text_cache_load(path, &key, dst) != 0, "wrong magic is a miss");
    }

    /* truncated payload (simulates a killed writer) */
    check(h3_text_cache_store(path, &key, src) == 0, "re-store for truncation case");
    {
        long len = 0;
        FILE *f = fopen(path, "rb");
        if (f) { fseek(f, 0, SEEK_END); len = ftell(f); fclose(f); }
        /* chop the last float */
        FILE *g = fopen(path, "rb");
        char *buf = (char *)malloc((size_t)len);
        size_t got = g ? fread(buf, 1, (size_t)len, g) : 0;
        if (g) fclose(g);
        FILE *w = fopen(path, "wb");
        if (w) { fwrite(buf, 1, got - sizeof(float), w); fclose(w); }
        free(buf);
        check(h3_text_cache_load(path, &key, dst) != 0, "truncated payload is a miss");
    }

    /* trailing garbage after an otherwise valid payload */
    check(h3_text_cache_store(path, &key, src) == 0, "re-store for trailing-garbage case");
    {
        FILE *f = fopen(path, "ab");
        if (f) { const char junk[4] = {1,2,3,4}; fwrite(junk, 1, 4, f); fclose(f); }
        check(h3_text_cache_load(path, &key, dst) != 0, "trailing garbage is a miss");
    }

    remove(path);
    printf("\n%s (%d failure(s))\n", fails ? "RESULT: FAIL" : "RESULT: PASS", fails);
    return fails ? 1 : 0;
}
