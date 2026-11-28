/* h3_text_cache.c — strict-keyed cache for the CPU token-refiner output. See the header for why
 * every key field is checked rather than trusted. */
#include <stdlib.h>
#include "h3_text_cache.h"
#include "wubu_sha256.h"

#include <stdio.h>
#include <string.h>
#include <sys/stat.h>

#define H3_TC_MAGIC 0x48535443u   /* "HSTC" */
#define H3_TC_VERSION 1u

typedef struct {
    unsigned magic;
    unsigned version;
    int tokens;
    int hidden;
    long long src_size;
    long long src_mtime;
    unsigned long long src_hash;
    long long payload_bytes;
} h3_tc_header_t;

int h3_text_cache_stat(const char *path, h3_text_cache_key_t *key) {
    if (!path || !key) return -1;
    struct stat st;
    if (stat(path, &st) != 0) return -1;
    key->src_size = (long long)st.st_size;
    key->src_mtime = (long long)st.st_mtime;
    /* src_hash was DECLARED, written into the cache header and COMPARED on load, but never set - so
     * the cache was keyed on size+mtime alone. That is not a proof of content: copying a file always
     * misses (which is why the endpoint could never benefit from the cache) and a same-size edit with
     * a preserved mtime would hit with the wrong payload. Hash the bytes with the same SHA-256 used
     * for provenance, so a hit is evidence about content rather than metadata. */
    key->src_hash = 0;
    {
        const size_t sz = (size_t)st.st_size;
        unsigned char *whole = (unsigned char *)malloc(sz ? sz : 1);
        if (!whole) return -1;
        FILE *f = fopen(path, "rb");
        if (!f) { free(whole); return -1; }
        const size_t n = fread(whole, 1, sz, f);
        fclose(f);
        if (n != sz) { free(whole); return -1; }
        unsigned char acc[32];
        wubu_sha256_buf(whole, sz, acc);
        free(whole);
        for (int i = 0; i < 8; i++) key->src_hash = (key->src_hash << 8) | acc[i];
    }
    return 0;
}

int h3_text_cache_load(const char *path, const h3_text_cache_key_t *key, float *out) {
    if (!path || !key || !out || key->tokens <= 0 || key->hidden <= 0) return -1;

    FILE *f = fopen(path, "rb");
    if (!f) return -1;

    h3_tc_header_t h;
    if (fread(&h, sizeof h, 1, f) != 1) { fclose(f); return -1; }

    const long long want = (long long)key->tokens * (long long)key->hidden * (long long)sizeof(float);
    /* every field must match; a partial match is a miss */
    if (h.magic != H3_TC_MAGIC || h.version != H3_TC_VERSION ||
        h.tokens != key->tokens || h.hidden != key->hidden ||
        h.src_size != key->src_size || h.src_mtime != key->src_mtime ||
        h.src_hash != key->src_hash || h.payload_bytes != want) {
        fclose(f);
        return -1;
    }

    /* read the payload, then require a clean EOF: a truncated payload means a killed writer */
    const size_t got = fread(out, 1, (size_t)want, f);
    const int extra = (fgetc(f) != EOF);
    fclose(f);
    if (got != (size_t)want || extra) return -1;
    return 0;
}

int h3_text_cache_store(const char *path, const h3_text_cache_key_t *key, const float *data) {
    if (!path || !key || !data || key->tokens <= 0 || key->hidden <= 0) return -1;

    char tmp[1024];
    if (snprintf(tmp, sizeof tmp, "%s.tmp", path) >= (int)sizeof tmp) return -1;

    h3_tc_header_t h;
    memset(&h, 0, sizeof h);
    h.magic = H3_TC_MAGIC;
    h.version = H3_TC_VERSION;
    h.tokens = key->tokens;
    h.hidden = key->hidden;
    h.src_size = key->src_size;
    h.src_mtime = key->src_mtime;
    h.src_hash = key->src_hash;
    h.payload_bytes = (long long)key->tokens * (long long)key->hidden * (long long)sizeof(float);

    FILE *f = fopen(tmp, "wb");
    if (!f) return -1;
    const int ok = (fwrite(&h, sizeof h, 1, f) == 1) &&
                   (fwrite(data, 1, (size_t)h.payload_bytes, f) == (size_t)h.payload_bytes);
    if (fclose(f) != 0 || !ok) { remove(tmp); return -1; }

    /* atomic-ish publish: a reader either sees the old file or the complete new one.
     * Windows rename() fails when the destination exists, so a plain rename would make the
     * cache write-once and then permanently stale - the exact failure this file exists to
     * prevent. Fall back to remove-then-rename. */
    if (rename(tmp, path) != 0) {
        remove(path);
        if (rename(tmp, path) != 0) { remove(tmp); return -1; }
    }
    return 0;
}
