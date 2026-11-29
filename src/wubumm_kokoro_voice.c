/*
 * wubumm_kokoro_voice.c — see wubumm_kokoro_voice.h.
 *
 * Deliberately boring: one heap block, one bounds check, no parsing, no float
 * math. The table is 510x256 F32 = 522,240 bytes, so reading it whole is
 * cheaper than any lazy scheme and removes a failure mode.
 */
#include "wubumm_kokoro_voice.h"

#include <stdio.h>
#include <stdlib.h>

#define KOKORO_VOICE_DEFAULT_ROWS 510
#define KOKORO_VOICE_DEFAULT_DIM  256

struct wubumm_kokoro_voice {
    float *data;
    int rows;
    int dim;
};

static unsigned long g_row_calls = 0;

unsigned long wubumm_kokoro_voice_row_calls(void) { return g_row_calls; }

wubumm_kokoro_voice_t *wubumm_kokoro_voice_open(const char *path, int rows, int dim)
{
    if (!path) return NULL;
    if (rows <= 0) rows = KOKORO_VOICE_DEFAULT_ROWS;
    if (dim  <= 0) dim  = KOKORO_VOICE_DEFAULT_DIM;

    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return NULL; }
    long sz = ftell(f);
    if (sz < 0 || fseek(f, 0, SEEK_SET) != 0) { fclose(f); return NULL; }

    long want = (long)rows * (long)dim * (long)sizeof(float);
    if (sz != want) { fclose(f); return NULL; }     /* truncated/extra => refuse */

    float *buf = (float *)malloc((size_t)sz);
    if (!buf) { fclose(f); return NULL; }
    size_t got = fread(buf, 1, (size_t)sz, f);
    fclose(f);
    if (got != (size_t)sz) { free(buf); return NULL; }

    wubumm_kokoro_voice_t *v = (wubumm_kokoro_voice_t *)calloc(1, sizeof *v);
    if (!v) { free(buf); return NULL; }
    v->data = buf;
    v->rows = rows;
    v->dim  = dim;
    return v;
}

void wubumm_kokoro_voice_close(wubumm_kokoro_voice_t *v)
{
    if (!v) return;
    free(v->data);
    free(v);
}

int wubumm_kokoro_voice_rows(const wubumm_kokoro_voice_t *v) { return v ? v->rows : 0; }
int wubumm_kokoro_voice_dim(const wubumm_kokoro_voice_t *v)  { return v ? v->dim  : 0; }

const float *wubumm_kokoro_voice_row(const wubumm_kokoro_voice_t *v, int n_tokens)
{
    if (!v) return NULL;
    if (n_tokens < 1 || n_tokens >= v->rows) return NULL;
    g_row_calls++;
    return v->data + (size_t)n_tokens * (size_t)v->dim;
}
