/*
 * wubumm_kokoro_voice.h — Kokoro style-vector table (C11, self-contained).
 *
 * Kokoro-82M does not take a "speaker id"; it takes a style row out of a
 * per-voice table indexed by the TOKEN COUNT:
 *
 *     style = voice[len(phoneme_ids)]          // voice: [510, 1, 256] F32
 *
 * The shipped voices (models/kokoro/voices/<name>.pt) are torch pickles, which
 * we refuse to parse at runtime. tools/kokoro_voice_dump.py converts them once
 * to a raw little-endian F32 [rows, dim] block; this module owns that block.
 *
 * No dependency beyond libc. Rows are immutable once loaded, so the returned
 * pointer stays valid for the life of the handle and may be handed straight to
 * the duration/F0/generator stages.
 */
#ifndef WUBUMM_KOKORO_VOICE_H
#define WUBUMM_KOKORO_VOICE_H

#ifdef __cplusplus
extern "C" {
#endif

typedef struct wubumm_kokoro_voice wubumm_kokoro_voice_t;

/* Open <path> (raw F32, rows*dim floats). rows/dim come from the dump's
 * sidecar JSON; pass 0 for both to accept whatever the file size implies for a
 * Kokoro table (510 x 256). Returns NULL on any size/shape mismatch. */
wubumm_kokoro_voice_t *wubumm_kokoro_voice_open(const char *path, int rows, int dim);
void wubumm_kokoro_voice_close(wubumm_kokoro_voice_t *v);

int wubumm_kokoro_voice_rows(const wubumm_kokoro_voice_t *v);
int wubumm_kokoro_voice_dim(const wubumm_kokoro_voice_t *v);

/* The style row for a token sequence: index == n_tokens.
 * Valid indices are [1, rows-1] (Kokoro's own table starts at 1 because a
 * 0-token sequence has no style). Returns NULL when out of range. */
const float *wubumm_kokoro_voice_row(const wubumm_kokoro_voice_t *v, int n_tokens);

/* Diagnostics: how many opens/rows have been served (for tests). */
unsigned long wubumm_kokoro_voice_row_calls(void);

#ifdef __cplusplus
}
#endif

#endif /* WUBUMM_KOKORO_VOICE_H */
