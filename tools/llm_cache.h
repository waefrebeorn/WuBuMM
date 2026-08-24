#ifndef WUBUMM_LLM_CACHE_H
#define WUBUMM_LLM_CACHE_H
#include <stddef.h>
int wubumm_llm_cache_probe_path(char *path, size_t pathsz,
                                const int *tokens, int n_tokens); /* 1=hit */
int wubumm_llm_cache_load(const char *path, float *hiddens, int n_tokens);
int wubumm_llm_cache_store(const char *path, const float *hiddens, int n_tokens);
#endif
