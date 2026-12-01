/* wubu_f16_bits_compat.h -- give MSVC the two compiler builtins the vendored conversion header uses.
 *
 * src/wubu_f16_bits.h is kept byte-identical to waefrebeorn/wubu-f16-bits, so that "is our copy the same as
 * upstream" stays answerable with a hash instead of a diff. It uses __builtin_clz, which is a GCC/Clang builtin;
 * MSVC has _BitScanReverse instead. This is the translation layer, and it lives here rather than in the vendored
 * file so the vendored file never drifts.
 *
 * __builtin_clz(x) counts LEADING ZEROS and is undefined for x == 0 -- the same contract as _BitScanReverse
 * (which returns 0 and leaves the index undefined for 0). Every call site in the header guards x != 0 first
 * (it is only reached when the mantissa is non-zero), so the contract is preserved, not widened.
 *
 * Also defines __SIZEOF_INT128__-gated code out on MSVC: the header already tests that macro, and MSVC does not
 * define it, so the binary128 rung is compiled away rather than broken. Nothing to do here for that.
 */
#ifndef WUBU_F16_BITS_COMPAT_H
#define WUBU_F16_BITS_COMPAT_H

#if defined(_MSC_VER) && !defined(__clang__)

#include <intrin.h>

#ifndef __builtin_clz

static __inline int wubu_f16_compat_clz32(unsigned int v)
{
    unsigned long index = 0;
    _BitScanReverse(&index, (unsigned long)v);   /* v != 0 by the caller's contract */
    return (int)(31u - index);
}

#define __builtin_clz(x) wubu_f16_compat_clz32((unsigned int)(x))

#endif /* __builtin_clz */

#endif /* _MSC_VER && !__clang__ */

#endif /* WUBU_F16_BITS_COMPAT_H */
