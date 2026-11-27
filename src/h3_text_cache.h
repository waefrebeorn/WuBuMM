#ifndef H3_TEXT_CACHE_H
#define H3_TEXT_CACHE_H

#include <stddef.h>

/* Cache for the CPU token-refiner output.
 *
 * Background: `wubumm_h3_text_refine()` is a 2-block transformer (hidden 5376, text_dim 5120,
 * ffn 14336) over the prompt tokens, run on the CPU with a naive dot-product helper. The engine
 * writes its result to build/c_text_refined.bin and then never reads it, so the whole thing is
 * recomputed on every invocation even when the conditioning input is byte-identical.
 *
 * A stale cache here does not crash or look wrong numerically — it silently conditions the model
 * on the WRONG prompt, and the only symptom is a video about something else. So the key is strict
 * and every field is checked: magic, token count, hidden size, source file size, source file
 * mtime, a content hash of the raw embeddings, and the cache file's own payload length. Any mismatch is a miss, never a "close enough".
 *
 * Deliberately opt-in at the call site via H3_TEXT_CACHE=1.
 */

typedef struct {
    int tokens;
    int hidden;
    long long src_size;    /* identity of the conditioning input */
    long long src_mtime;
    unsigned long long src_hash;  /* FNV-1a over the raw embedding bytes. mtime has 1-second
                                   * granularity, so two prompts rewritten inside the same second
                                   * with the same token count can share size AND mtime - this
                                   * hash is what makes that case a miss instead of a stale hit. */
} h3_text_cache_key_t;

/* Returns 0 and fills `out` (tokens*hidden floats, caller-allocated) only on an exact match.
 * Any problem — missing file, bad magic, any field differing, short payload — returns non-zero
 * and leaves `out` untouched, so the caller simply runs the refiner. */
int h3_text_cache_load(const char *path, const h3_text_cache_key_t *key, float *out);

/* Writes the cache atomically (temp file + rename) so a killed run cannot leave a half file that
 * would later load as valid. Returns 0 on success. */
int h3_text_cache_store(const char *path, const h3_text_cache_key_t *key, const float *data);

/* Fills src_size/src_mtime for a path; returns 0 on success. */
int h3_text_cache_stat(const char *path, h3_text_cache_key_t *key);

#endif /* H3_TEXT_CACHE_H */
