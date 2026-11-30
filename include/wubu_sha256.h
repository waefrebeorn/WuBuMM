/* wubu_sha256.h - minimal SHA-256 for INPUT PROVENANCE.
 *
 * Why this exists: the H3 engine silently substituted inputs (an untracked text embedding, a leftover
 * noise latent) and every "bit-identical" verification then hashed the OUTPUT of a run whose INPUT
 * could not be identified. Provenance must be hashed where the data is actually consumed, not where
 * it might have come from, so this API takes bytes and returns a digest. Opaque struct, C11, no deps.
 */
#ifndef WUBU_SHA256_H
#define WUBU_SHA256_H

#include <stddef.h>
#include <stdint.h>

typedef struct wubu_sha256 wubu_sha256;   /* opaque */

/* One-shot: digest of n bytes. out must hold 32 bytes. Returns 0 on success. */
int wubu_sha256_buf(const void *data, size_t n, uint8_t out[32]);

/* Stream a file through the digest in 1 MiB chunks (model files are 21-40 GB, so the one-shot
 * buffer form cannot be used on them). Returns 0 on success, -1 if the file cannot be read. */
int wubu_sha256_file(const char *path, uint8_t out[32]);
/* Convenience: first 16 hex chars of the digest of a buffer, into out17 (16 hex + NUL). */
void wubu_sha256_fp(const void *data, size_t n, char out17[17]);

/* Total bytes hashed since start - so a caller can prove what it covered. */
uint64_t wubu_sha256_total(void);

#endif
