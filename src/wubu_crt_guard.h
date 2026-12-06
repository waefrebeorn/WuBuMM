/* wubu_crt_guard.h -- declare the invalid-parameter guard (see wubu_crt_guard.c). */
#ifndef WUBU_CRT_GUARD_H
#define WUBU_CRT_GUARD_H

#ifdef __cplusplus
extern "C" {
#endif

/* Replace MSVC's silent _invoke_watson with a handler that prints the offending expression,
 * function, file and line, then returns so the process survives. */
void wubu_crt_guard_install(void);

/* How many invalid-parameter events have been reported (0 on MSVC, where the path is unreachable). */
int wubu_crt_guard_hits(void);

#ifdef __cplusplus
}
#endif

#endif /* WUBU_CRT_GUARD_H */
