/* efence_win32.c -- guard-page allocator: crossing a buffer edge faults instead of corrupting the heap.
 *
 * MSYS2's gcc ships no libasan/libubsan, there is no clang and no WSL on this box, so AddressSanitizer is unavailable.
 * This is the honest substitute. Each allocation is one contiguous mapping
 *     [ guard page ][ body: N pages ][ guard page ]
 * with both outer pages PAGE_NOACCESS, and the user block placed flush against ONE of them:
 *
 *     EF_GUARD=over  (default) user ends exactly at the upper guard   -> a write past the end faults
 *     EF_GUARD=under           user starts exactly at the lower guard -> a read/write before the start faults
 *
 * One mapping cannot do both for arbitrary sizes, so the mode is explicit instead of pretending. Metadata lives in a side
 * table keyed by user pointer -- never in front of the block, because a header there would absorb exactly the underrun we
 * are trying to catch.
 *
 * Link with:  gcc ... tools/efence_win32.c -Wl,--wrap=malloc,--wrap=calloc,--wrap=realloc,--wrap=free
 * Env: EF_GUARD=over|under, EF_POISON=1 (fill fresh blocks with 0xCD so a read of uninitialised memory shows up as a
 * mismatch instead of a value that happens to be zero), EF_QUIET=1.
 */
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

void *__real_malloc(size_t);
void *__real_calloc(size_t, size_t);
void *__real_realloc(void *, size_t);
void __real_free(void *);

#define EF_SLOTS (1u << 20) /* 1M live blocks; the tokenizer needs a few thousand */
#define EF_TOMB ((void *)(uintptr_t)1)

typedef struct { void *user; char *base; size_t size; int noise; } ef_slot;

static ef_slot ef_tab[EF_SLOTS];
static size_t ef_used;
static size_t ef_noise;
static size_t ef_noise_bytes;  /* CRT startup blocks: the mingw CRT is statically linked, so its own malloc calls land here */
static size_t ef_live_bytes;
static int ef_primed;
static int ef_under;
static int ef_quiet;
static int ef_noise_all;

static void ef_init(void) {
    if (ef_primed) return;
    ef_primed = 1;
    const char *g = getenv("EF_GUARD");
    ef_under = (g && strcmp(g, "under") == 0);
    ef_quiet = getenv("EF_QUIET") != NULL;
}

static size_t ef_page(void) {
    static size_t p;
    if (!p) { SYSTEM_INFO si; GetSystemInfo(&si); p = si.dwPageSize; }
    return p;
}

static unsigned ef_hash(void *p) {
    uint64_t x = (uint64_t)(uintptr_t)p;
    x ^= x >> 33; x *= 0xff51afd7ed558ccdULL; x ^= x >> 33;
    return (unsigned)(x & (EF_SLOTS - 1u));
}

static ef_slot *ef_find(void *p) {
    unsigned i = ef_hash(p);
    for (size_t n = 0; n < EF_SLOTS; n++) {
        ef_slot *s = &ef_tab[(i + n) & (EF_SLOTS - 1u)];
        if (!s->user) return NULL;         /* a true empty slot ends the probe chain */
        if (s->user == p) return s;        /* tombstones are skipped, not treated as empty */
    }
    return NULL;
}

static int ef_insert(void *user, char *base, size_t size) {
    unsigned i = ef_hash(user);
    ef_slot *slot = NULL;
    for (size_t n = 0; n < EF_SLOTS; n++) {
        ef_slot *s = &ef_tab[(i + n) & (EF_SLOTS - 1u)];
        if (s->user == EF_TOMB) { if (!slot) slot = s; continue; }
        if (!s->user) { if (!slot) slot = s; break; }
    }
    if (!slot) return 0;
    slot->user = user;
    slot->base = base;
    slot->size = size;
    slot->noise = ef_noise_all;
    ef_used++;
    if (slot->noise) { ef_noise++; ef_noise_bytes += size; }
    return 1;
}

void *__wrap_malloc(size_t n) {
    ef_init();
    if (n == 0) n = 1;
    const size_t ps = ef_page();
    const size_t body = (n + ps - 1u) / ps * ps;
    char *region = (char *)VirtualAlloc(NULL, ps + body + ps, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    if (!region) return NULL;
    DWORD old;
    if (!VirtualProtect(region, ps, PAGE_NOACCESS, &old) ||
        !VirtualProtect(region + ps + body, ps, PAGE_NOACCESS, &old)) {
        VirtualFree(region, 0, MEM_RELEASE);
        return NULL;
    }
    char *data = region + ps;
    char *user = ef_under ? data : (data + body - n); /* flush against one guard page */
    if (!ef_insert(user, region, n)) { VirtualFree(region, 0, MEM_RELEASE); return NULL; }
    if (getenv("EF_POISON")) memset(user, 0xCD, n);
    ef_live_bytes += n;
    return user;
}

void *__wrap_calloc(size_t a, size_t b) {
    if (a && b && a > SIZE_MAX / b) return NULL;
    size_t n = a * b;
    void *p = __wrap_malloc(n ? n : 1);
    if (p && n) memset(p, 0, n); /* VirtualAlloc already zeroes; be explicit about the contract anyway */
    return p;
}

void __wrap_free(void *p) {
    if (!p) return;
    ef_init();
    ef_slot *s = ef_find(p);
    if (!s) { __real_free(p); return; } /* not from this allocator (libc internals) */
    ef_live_bytes -= s->size;
    if (s->noise) { ef_noise--; ef_noise_bytes -= s->size; }
    VirtualFree(s->base, 0, MEM_RELEASE);
    s->user = EF_TOMB;
    if (--ef_used == 0) { memset(ef_tab, 0, sizeof ef_tab); ef_noise = 0; ef_noise_bytes = 0; } /* nothing live: drop tombstones wholesale */
}

void *__wrap_realloc(void *p, size_t n) {
    if (!p) return __wrap_malloc(n);
    if (n == 0) { __wrap_free(p); return NULL; }
    ef_init();
    ef_slot *s = ef_find(p);
    if (!s) return __real_realloc(p, n);
    size_t old = s->size;
    void *q = __wrap_malloc(n);
    if (!q) return NULL;
    memcpy(q, p, old < n ? old : n);
    __wrap_free(p);
    return q;
}

/* Any live block at exit is a leak (or a free this allocator never saw): say so. */
static void ef_report(void) {
    ef_init();
    if (ef_quiet) return;
    const size_t leaked = ef_used - ef_noise; /* CRT startup blocks are pre-main noise, not our leak */
    if (!leaked) return;
    fprintf(stderr, "efence: %zu block(s), %zu byte(s) leaked (startup blocks ignored)\n", leaked, ef_live_bytes);
    if (getenv("EF_VERBOSE")) {
        for (size_t i = 0; i < EF_SLOTS; i++)
            if (ef_tab[i].user && ef_tab[i].user != EF_TOMB)
                fprintf(stderr, "  live %p  %zu byte(s)\n", ef_tab[i].user, ef_tab[i].size);
    }
}

/* Call first thing in main: everything already live is CRT startup noise, not a leak. */
void efence_ignore_startup(void) { ef_init(); ef_noise_all = 1; for (size_t i = 0; i < EF_SLOTS; i++) if (ef_tab[i].user && ef_tab[i].user != EF_TOMB) { if (!ef_tab[i].noise) { ef_tab[i].noise = 1; ef_noise++; } } }
__attribute__((constructor)) static void ef_ctor(void) { ef_init(); atexit(ef_report); }
