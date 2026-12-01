/* GPT-2 / Qwen byte-level alphabet: raw byte -> the Unicode code point used as the vocabulary key character.
 *
 * The visible ASCII/Latin-1 bytes map to themselves; the 68 bytes that are not printable in the reference alphabet are
 * remapped to U+0100 upward, in byte order. Computed, not tabulated, so there is nothing to get out of sync.
 */
#ifndef WUBU_BYTELEVEL_H
#define WUBU_BYTELEVEL_H

#include <stdint.h>

/* Header-only: a translation unit that needs one direction must not warn about the other. */
#if defined(__GNUC__)
#define WUBU_BL_UNUSED __attribute__((unused))
#else
#define WUBU_BL_UNUSED
#endif

static WUBU_BL_UNUSED int wubu_byte_is_visible(unsigned b) {
    return (b >= 0x21u && b <= 0x7Eu) || (b >= 0xA1u && b <= 0xACu) || (b >= 0xAEu && b <= 0xFFu);
}

/* Returns the code point for byte b (0..255). Inverse of wubu_bytelevel_cp_to_byte. */
static WUBU_BL_UNUSED uint32_t wubu_bytelevel_byte_to_cp(unsigned b) {
    if (wubu_byte_is_visible(b)) return (uint32_t)b;
    unsigned n = 0u;
    for (unsigned i = 0u; i < b; i++)
        if (!wubu_byte_is_visible(i)) n++;
    return 256u + n;
}

/* Inverse map: code point -> byte, or -1 if the code point is not in the alphabet. */
static WUBU_BL_UNUSED int wubu_bytelevel_cp_to_byte(uint32_t cp) {
    if (cp < 256u) return wubu_byte_is_visible((unsigned)cp) ? (int)cp : -1;
    if (cp < 256u + 68u) {
        unsigned want = (unsigned)(cp - 256u), n = 0u;
        for (unsigned b = 0u; b < 256u; b++) {
            if (wubu_byte_is_visible(b)) continue;
            if (n == want) return (int)b;
            n++;
        }
    }
    return -1;
}

#endif /* WUBU_BYTELEVEL_H */
