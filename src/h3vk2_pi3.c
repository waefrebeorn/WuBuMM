/* h3vk2_pi3.c — see h3vk2_pi3.h. Split out of h3vk2_safetensors_v2.c. */
#include "h3vk2_pi3.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

wubumm_st_t *pi3_adapter = NULL;
static float pi3_scale = 1.0f;

void pi3_set_adapter(wubumm_st_t *adapter, float scale) {
    pi3_adapter = adapter;
    pi3_scale = scale;
}

int pi3_adapter_tensors(void) {
    return pi3_adapter ? pi3_adapter->num_tensors : 0;
}

static const char *pi3_alt_name(const char *n, char *buf, size_t sz) {
    if (!strncmp(n, "blocks.", 7)) {
        const char *rest = n + 7;
        const char *dot = strchr(rest, '.');
        if (!dot) return NULL;
        int bi = atoi(rest);
        const char *sub = dot + 1;
        if (!strncmp(sub, "attn.out_proj", 13))
            snprintf(buf, sz, "transformer_blocks.%d.attn.to_out.0%s", bi, sub + 13);
        else if (!strncmp(sub, "mlp.fc1", 7))
            snprintf(buf, sz, "transformer_blocks.%d.ff.net.0.proj%s", bi, sub + 7);
        else if (!strncmp(sub, "mlp.fc2", 7))
            snprintf(buf, sz, "transformer_blocks.%d.ff.net.2%s", bi, sub + 7);
        else if (!strncmp(sub, "adaln_proj.linear", 17))
            snprintf(buf, sz, "transformer_blocks.%d.adaln_proj.linear%s", bi, sub + 17);
        else return NULL;
        return buf;
    }
    if (!strncmp(n, "final_layer.", 12)) {
        const char *sub = n + 12;
        if (!strcmp(sub, "video_out.weight")) snprintf(buf, sz, "proj_out.weight");
        else if (!strcmp(sub, "video_out.bias")) snprintf(buf, sz, "proj_out.bias");
        else if (!strcmp(sub, "audio_out.weight")) snprintf(buf, sz, "audio_proj_out.weight");
        else if (!strcmp(sub, "audio_out.bias")) snprintf(buf, sz, "audio_proj_out.bias");
        else if (!strcmp(sub, "norm.weight")) snprintf(buf, sz, "norm_out.norm.weight");
        else if (!strcmp(sub, "adaln_proj.linear.weight")) snprintf(buf, sz, "norm_out.linear.weight");
        else if (!strcmp(sub, "adaln_proj.linear.bias")) snprintf(buf, sz, "norm_out.linear.bias");
        else return NULL;
        return buf;
    }
    return NULL;
}

/* Resolve a canonical tensor name against the adapter, following the alias.
 * Returns the key to use inside pi3_adapter, or NULL when the adapter has no such tensor
 * (the caller then falls back to the base checkpoint). */
const char *pi3_key(const char *name, char *buf, size_t sz) {
    if (!pi3_adapter) return NULL;
    if (wubumm_st_find(pi3_adapter, name)) return name;
    const char *alt = pi3_alt_name(name, buf, sz);
    if (alt && wubumm_st_find(pi3_adapter, alt)) return alt;
    return NULL;
}

int pi3_has(const char *name) {
    char buf[256];
    return pi3_key(name, buf, sizeof(buf)) != NULL;
}

int pi3_apply_lora(const char *base_name, float *w, int out_dim, int in_dim, int rank) {
    if (!pi3_adapter) return 0;
    char name[256], kb[256];
    snprintf(name, sizeof(name), "%s.lora_A.weight", base_name);
    const char *ka = pi3_key(name, kb, sizeof(kb));
    if (!ka) return 0;  /* blocks 46-49 ship full INT8 weights instead */
    int64_t ca = 0; float *a = wubumm_st_get_f32(pi3_adapter, ka, &ca);
    snprintf(name, sizeof(name), "%s.lora_B.weight", base_name);
    const char *kbb = pi3_key(name, kb, sizeof(kb));
    int64_t cb = 0; float *b = kbb ? wubumm_st_get_f32(pi3_adapter, kbb, &cb) : NULL;
    if (!a || !b) {
        fprintf(stderr, "FAIL: pi3 LoRA %s: lora_A weight present but %s\n",
                base_name, a ? "lora_B missing/unreadable" : "lora_A unreadable");
        free(a); free(b);
        return -1;
    }
    if (rank <= 0) {
        /* The adapter declares its own rank through the A tensor's element count. Trusting a caller
         * constant here silently skips any adapter whose rank is not that constant. */
        if (in_dim <= 0 || ca % in_dim != 0) {
            fprintf(stderr, "FAIL: pi3 LoRA %s: A has %lld elements, not a multiple of in_dim=%d\n",
                    base_name, (long long)ca, in_dim);
            free(a); free(b);
            return -1;
        }
        rank = (int)(ca / in_dim);
    }
    if (ca != (int64_t)rank * in_dim || cb != (int64_t)out_dim * rank) {
        fprintf(stderr, "FAIL: pi3 LoRA shape mismatch %s: A=%lld (want %lld) B=%lld (want %lld) rank=%d\n",
                base_name, (long long)ca, (long long)rank * in_dim,
                (long long)cb, (long long)out_dim * rank, rank);
        free(a); free(b);
        return -1;
    }
    for (int o = 0; o < out_dim; o++) {
        for (int i = 0; i < in_dim; i++) {
            double d = 0.0;
            for (int r = 0; r < rank; r++) d += (double)b[(size_t)o*rank+r] * a[(size_t)r*in_dim+i];
            w[(size_t)o*in_dim+i] += (float)(d * pi3_scale);
        }
    }
    free(a); free(b);
    return 1;
}
