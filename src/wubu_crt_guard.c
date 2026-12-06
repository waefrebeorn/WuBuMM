/* wubu_crt_guard.c -- make MSVC's invalid-parameter path speak, in C, before it fastfails.
 *
 * Why: the CRT's default invalid-parameter handler calls _invoke_watson, which ends the process with
 * __fastfail(FAST_FAIL_INVALID_ARG) = 0xC0000409 and prints *nothing*. From the outside that is
 * indistinguishable from an /GS stack-cookie abort or abort(), which is exactly how a one-line
 * misuse (e.g. _msize() on a pointer that is not a heap block) cost hours and got blamed on CUDA.
 *
 * The handler receives the offending expression, function, file and line. Print them, then let the
 * CRT continue with its default behaviour only if the caller asks for that -- here we return, so a
 * bad capacity probe becomes a warning instead of a process kill, and the run keeps going.
 *
 * Install as the first thing main() does:
 *     #include "wubu_crt_guard.h"
 *     wubu_crt_guard_install();
 */

#include "wubu_crt_guard.h"

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>

static int g_wubu_crt_hits;

/* The CRT passes wide strings that are always non-NULL for the fields it has, but be defensive:
 * printing a NULL %ls is itself a crash, and a diagnostic that crashes is worse than none. */
static void wubu_invalid_parameter(const wchar_t *expression,
                                   const wchar_t *function,
                                   const wchar_t *file,
                                   unsigned int line,
                                   uintptr_t reserved)
{
    (void)reserved;
    g_wubu_crt_hits++;
    fprintf(stderr,
            "CRT-INVALID-PARAM #%d: expr=[%ls] func=[%ls] at [%ls:%u]\n"
            "CRT-INVALID-PARAM: the CRT would have called _invoke_watson and fastfailed "
            "(0xC0000409) here; continuing instead.\n",
            g_wubu_crt_hits,
            expression ? expression : L"(none)",
            function   ? function   : L"(none)",
            file       ? file       : L"(none)",
            line);
    fflush(stderr);
}

void wubu_crt_guard_install(void)
{
    _set_invalid_parameter_handler(wubu_invalid_parameter);
}

int wubu_crt_guard_hits(void)
{
    return g_wubu_crt_hits;
}
