#include "wubu_sha256.h"
#include <string.h>

struct wubu_sha256 { uint32_t h[8]; uint64_t len; uint8_t buf[64]; size_t fill; };

static uint64_t g_total;

static const uint32_t K[64] = {
 0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
 0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
 0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
 0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
 0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
 0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
 0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
 0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u };

#define ROR(x,n) (((x) >> (n)) | ((x) << (32 - (n))))

static void block(struct wubu_sha256 *s, const uint8_t *p) {
    uint32_t w[64];
    for (int i = 0; i < 16; i++)
        w[i] = ((uint32_t)p[i*4] << 24) | ((uint32_t)p[i*4+1] << 16) | ((uint32_t)p[i*4+2] << 8) | p[i*4+3];
    for (int i = 16; i < 64; i++) {
        uint32_t s0 = ROR(w[i-15],7) ^ ROR(w[i-15],18) ^ (w[i-15] >> 3);
        uint32_t s1 = ROR(w[i-2],17) ^ ROR(w[i-2],19)  ^ (w[i-2] >> 10);
        w[i] = w[i-16] + s0 + w[i-7] + s1;
    }
    uint32_t a=s->h[0],b=s->h[1],c=s->h[2],d=s->h[3],e=s->h[4],f=s->h[5],g=s->h[6],hh=s->h[7];
    for (int i = 0; i < 64; i++) {
        uint32_t S1 = ROR(e,6) ^ ROR(e,11) ^ ROR(e,25);
        uint32_t ch = (e & f) ^ (~e & g);
        uint32_t t1 = hh + S1 + ch + K[i] + w[i];
        uint32_t S0 = ROR(a,2) ^ ROR(a,13) ^ ROR(a,22);
        uint32_t mj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2 = S0 + mj;
        hh=g; g=f; f=e; e=d+t1; d=c; c=b; b=a; a=t1+t2;
    }
    s->h[0]+=a; s->h[1]+=b; s->h[2]+=c; s->h[3]+=d; s->h[4]+=e; s->h[5]+=f; s->h[6]+=g; s->h[7]+=hh;
}

static void init(struct wubu_sha256 *s) {
    static const uint32_t H0[8] = {0x6a09e667u,0xbb67ae85u,0x3c6ef372u,0xa54ff53au,
                                   0x510e527fu,0x9b05688cu,0x1f83d9abu,0x5be0cd19u};
    memcpy(s->h, H0, sizeof H0); s->len = 0; s->fill = 0;
}

static void update(struct wubu_sha256 *s, const void *data, size_t n) {
    const uint8_t *p = (const uint8_t *)data;
    s->len += (uint64_t)n;
    g_total += (uint64_t)n;
    while (n) {
        size_t take = 64 - s->fill; if (take > n) take = n;
        memcpy(s->buf + s->fill, p, take);
        s->fill += take; p += take; n -= take;
        if (s->fill == 64) { block(s, s->buf); s->fill = 0; }
    }
}

static void final(struct wubu_sha256 *s, uint8_t out[32]) {
    /* The padding below goes through update(), which advances the length counter. Save both
     * counters so padding does not corrupt the byte total that callers use for provenance. */
    const uint64_t saved_len = s->len, saved_total = g_total;
    uint64_t bits = s->len * 8;
    uint8_t pad = 0x80;
    update(s, &pad, 1);
    uint8_t z = 0;
    while (s->fill != 56) update(s, &z, 1);
    uint8_t L[8];
    for (int i = 0; i < 8; i++) L[i] = (uint8_t)(bits >> (56 - 8*i));
    update(s, L, 8);
    s->len = saved_len; g_total = saved_total;
    for (int i = 0; i < 8; i++) {
        out[i*4]   = (uint8_t)(s->h[i] >> 24);
        out[i*4+1] = (uint8_t)(s->h[i] >> 16);
        out[i*4+2] = (uint8_t)(s->h[i] >> 8);
        out[i*4+3] = (uint8_t)(s->h[i]);
    }
}

int wubu_sha256_buf(const void *data, size_t n, uint8_t out[32]) {
    struct wubu_sha256 s; init(&s); update(&s, data, n); final(&s, out); return 0;
}

void wubu_sha256_fp(const void *data, size_t n, char out17[17]) {
    static const char HX[] = "0123456789abcdef";
    uint8_t d[32]; wubu_sha256_buf(data, n, d);
    /* 8 digest bytes -> 16 hex chars -> out17[16] = NUL. The bound is 8, not 16: with 16 this
     * wrote 32 chars plus the terminator into a 17-byte buffer, so every caller overran its own
     * stack frame by 16 bytes. That is what produced 0xC0000409 at whatever large call happened
     * next (the crash "moving" between qknorm variants was this same overrun resurfacing), and it
     * is why ASan has to exist in this repo. The 16 visible chars are unchanged -- they always came
     * from d[0..7]; only the 16 bytes written past the end are gone. */
    for (int i = 0; i < 8; i++) { out17[i*2] = HX[d[i] >> 4]; out17[i*2+1] = HX[d[i] & 15]; }
    out17[16] = 0;
}

uint64_t wubu_sha256_total(void) { return g_total; }

/* wubu_sha256_file — stream a file through the digest in 1 MiB chunks.
 *
 * Model files here are 21-40 GB; hashing them by reading the whole file into memory (the only other
 * entry point, wubu_sha256_buf) is not possible on this box. Streaming also gives the same answer
 * when the file is being read over a slow disk, one chunk at a time.
 * Returns 0 on success; -1 if the file cannot be read. */
#include <stdio.h>

int wubu_sha256_file(const char *path, uint8_t out[32]) {
    FILE *f = path ? fopen(path, "rb") : NULL;
    if (!f) return -1;
    struct wubu_sha256 s;
    init(&s);
    static uint8_t chunk[1u << 20];
    size_t n;
    while ((n = fread(chunk, 1, sizeof(chunk), f)) > 0) update(&s, chunk, n);
    int bad = ferror(f);
    fclose(f);
    if (bad) return -1;
    final(&s, out);
    return 0;
}
