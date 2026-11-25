/* wubumm_sol3.h - Sol3 hierarchical sparse attention routing (C11).
 *
 * Training-free sparse attention for the H3 DiT (arXiv:2611.32562). Opaque
 * handle, no globals, minimal includes. Layout is the engine's native
 * [token][head][dim] F32 throughout.
 */
#ifndef WUBUMM_SOL3_H
#define WUBUMM_SOL3_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct wubumm_sol3 wubumm_sol3;

typedef struct {
    int block;         /* key/query block size; the reference kernel uses 64 */
    float beta1;       /* exact-block threshold multiplier (upstream tau + 1) */
    float beta2;       /* difficulty threshold offset (upstream 0) */
    float beta3;       /* per-token selection multiplier (upstream 1) */
    int sink_tokens;   /* leading tokens that must always be exact (prefix) */
    int sink_start;    /* first token index of that prefix */
} wubumm_sol3_cfg;

typedef struct {
    double exact;          /* fraction of (query-block, key-block) pairs exact */
    double pure;           /* fraction represented by one block token */
    double mixed;          /* fraction refined per token */
    double selected_frac;  /* fraction of mixed-block tokens computed exactly */
} wubumm_sol3_stats;

/* Upstream defaults: beta1 = tau + 1.0, beta2 = 0, beta3 = 1, block = 64. */
wubumm_sol3_cfg wubumm_sol3_default_cfg(float tau);

wubumm_sol3 *wubumm_sol3_create(int tokens, int heads, int dim, const wubumm_sol3_cfg *cfg);
void wubumm_sol3_free(wubumm_sol3 *s);

/* Per DiT block, in this order: prepare(K,V) -> route(Q,K) -> forward(Q,K,V,O). */
int wubumm_sol3_prepare(wubumm_sol3 *s, const float *K, const float *V);
int wubumm_sol3_route(wubumm_sol3 *s, const float *Q, const float *K);
int wubumm_sol3_forward(wubumm_sol3 *s, const float *Q, const float *K,
                        const float *V, float *O);
void wubumm_sol3_get_stats(const wubumm_sol3 *s, wubumm_sol3_stats *out);

/* Dense fp32 reference (the oracle Sol3 is measured against). */
int wubumm_attn_dense_ref(const float *Q, const float *K, const float *V, float *O,
                          int tokens, int heads, int dim);

#ifdef __cplusplus
}
#endif
#endif /* WUBUMM_SOL3_H */
