/* include/wubu_md5.h - MD5 (RFC 1321) as a self-contained C11 module.
 *
 * The SPIR-V pipeline gates on the md5 of the engine's output bytes, and those gate values were
 * recorded before this code existed. Hashing them with something else would mean re-deriving the
 * gates from the very artifacts they are supposed to police, so the algorithm is reproduced here
 * instead. Not for security use - this is a change-detector, exactly what the gates need.
 */
#ifndef WUBU_MD5_H
#define WUBU_MD5_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* All return 0 on success, -1 on error. */
int wubu_md5_buf(const void *data, size_t n, uint8_t out[16]);
int wubu_md5_file(const char *path, uint8_t out[16]);

/* Lowercase hex, NUL-terminated. out must hold 33 bytes. */
int wubu_md5_hex(const void *data, size_t n, char out[33]);
int wubu_md5_file_hex(const char *path, char out[33]);

#ifdef __cplusplus
}
#endif
#endif /* WUBU_MD5_H */
