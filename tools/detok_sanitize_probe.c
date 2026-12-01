/* detok_sanitize_probe.c — isolate the UTF-8 sanitiser so it can be compared against CPython before it is trusted inside
 * the decoder. Reads bytes on stdin, writes the sanitised text on stdout.
 *
 * The sanitiser is the part of detokenisation with no natural oracle in C: "reasonable" output is not the spec, parity with
 * bytes.decode("utf-8", errors="replace") is. Testing it alone means a mismatch points at the sanitiser rather than at the
 * token table.
 */
#include <stdio.h>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif
#include <stdlib.h>

#include "wubu_bpe_detok.h"

/* Binary stdio: in text mode a 0x1a byte reads as EOF and every 0x0a is written as 0x0d0a, which made the
 * first fuzz run disagree with CPython for reasons that had nothing to do with the sanitiser. */
int main(void) {
#ifdef _WIN32
    _setmode(_fileno(stdin), _O_BINARY);
    _setmode(_fileno(stdout), _O_BINARY);
#endif
    size_t cap = 1u << 20, n = 0;
    unsigned char *in = (unsigned char *)malloc(cap);
    if (!in) return 2;
    for (;;) {
        if (n == cap) {
            unsigned char *nb = (unsigned char *)realloc(in, cap * 2u);
            if (!nb) { free(in); return 2; }
            in = nb;
            cap *= 2u;
        }
        size_t got = fread(in + n, 1, cap - n, stdin);
        n += got;
        if (got == 0) break;
    }
    /* U+FFFD is 3 bytes per malformed unit, so the worst case is 3x the input. */
    char *out = (char *)malloc(n * 3u + 8u);
    if (!out) { free(in); return 2; }
    size_t o = wubu_detok_sanitize(in, n, out);
    fwrite(out, 1, o, stdout);
    free(out);
    free(in);
    return 0;
}
