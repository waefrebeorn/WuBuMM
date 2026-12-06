/* wubumm_qwen_bpe.h — byte-level BPE for the Qwen3-VL text encoder.
 *
 * The encoder used to feed raw ASCII bytes as vocabulary ids ("byte-level fallback"), which is not
 * Qwen tokenisation at all: the model never saw the prompt, all 92 "tokens" were single bytes, and the
 * resulting conditioning was useless. This module reads a HuggingFace tokenizer.json (vocab + merges)
 * and produces real token ids.
 */
#ifndef WUBUMM_QWEN_BPE_H
#define WUBUMM_QWEN_BPE_H

#include <stddef.h>

typedef struct wubumm_bpe wubumm_bpe;

/* Returns NULL on failure (message on stderr). */
wubumm_bpe *wubumm_bpe_load(const char *tokenizer_json_path);
void wubumm_bpe_free(wubumm_bpe *b);

/* Encodes `text` into `ids` (at most max_ids). Returns the token count, or -1 on error.
 * No BOS/EOS is added: the caller owns the template. */
int wubumm_bpe_encode(wubumm_bpe *b, const char *text, int *ids, int max_ids);

/* Convenience for debugging: <id> -> token string (NULL if unknown). */
const char *wubumm_bpe_token(wubumm_bpe *b, int id);

#endif
