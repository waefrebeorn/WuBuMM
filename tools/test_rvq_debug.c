/*
 * test_rvq_decoder_debug.c — Debug load of RVQ Depth Decoder weights
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "src/wubumm_st.h"

#define HIDDEN_DIM 4096
#define N_LAYERS 4
#define N_AUDIO_HEADS 7

int main(void)
{
    printf("=== RVQ Depth Decoder Weight Load Debug ===\n");

    const char *path = "D:/1aivoice/WuBuMM/models/MiniMax-Music3/rvq_depth_decoder/diffusion_pytorch_model.safetensors";
    wst_ctx_t *st = wst_open(path);
    if (!st) {
        fprintf(stderr, "ERROR: Failed to open %s\n", path);
        return 1;
    }
    printf("Opened: %s\n", path);
    printf("Total tensors: %lld\n", (long long)wst_n_tensors(st));

    /* Check all necessary tensors */
    const char *tensors[] = {
        "audio_embeddings.weight",
        "pos_embedding.weight",
        "projection.weight",
        "norm.weight",
        "audio_heads.0.weight", "audio_heads.1.weight", "audio_heads.2.weight",
        "audio_heads.3.weight", "audio_heads.4.weight", "audio_heads.5.weight",
        "audio_heads.6.weight",
        "layers.0.input_layernorm.weight", "layers.0.self_attn.to_q.weight",
        "layers.0.self_attn.to_k.weight", "layers.0.self_attn.to_v.weight",
        "layers.0.self_attn.to_out.weight", "layers.0.post_attention_layernorm.weight",
        "layers.0.gate_proj.weight", "layers.0.up_proj.weight", "layers.0.down_proj.weight",
    };
    int n_tensors = sizeof(tensors) / sizeof(tensors[0]);

    for (int i = 0; i < n_tensors; i++) {
        const wst_tensor_t *t = wst_find_tensor(st, tensors[i]);
        if (!t) {
            printf("  MISSING: %s\n", tensors[i]);
        } else {
            printf("  OK: %s (shape: [", tensors[i]);
            for (int j = 0; j < t->n_dims; j++) {
                printf("%llu", (unsigned long long)t->shape[j]);
                if (j < t->n_dims - 1) printf(", ");
            }
            printf("], dtype=%d)\n", t->dtype);
        }
    }

    wst_close(st);

    /* Check layer 1 tensors */
    printf("\nLayer 1 tensors:\n");
    st = wst_open(path);
    for (int i = 0; i < 9; i++) {
        char key[128];
        if (i == 0) snprintf(key, sizeof key, "layers.0.input_layernorm.weight");
        else if (i == 1) snprintf(key, sizeof key, "layers.0.self_attn.to_q.weight");
        else if (i == 2) snprintf(key, sizeof key, "layers.0.self_attn.to_k.weight");
        else if (i == 3) snprintf(key, sizeof key, "layers.0.self_attn.to_v.weight");
        else if (i == 4) snprintf(key, sizeof key, "layers.0.self_attn.to_out.weight");
        else if (i == 5) snprintf(key, sizeof key, "layers.0.post_attention_layernorm.weight");
        else if (i == 6) snprintf(key, sizeof key, "layers.0.gate_proj.weight");
        else if (i == 7) snprintf(key, sizeof key, "layers.0.up_proj.weight");
        else snprintf(key, sizeof key, "layers.0.down_proj.weight");

        const wst_tensor_t *t = wst_find_tensor(st, key);
        if (t) {
            printf("  Found %s at offset %llu\n", key, (unsigned long long)t->offset);
        } else {
            printf("  MISSING: %s\n", key);
        }
    }
    wst_close(st);

    printf("\n=== Weight load OK ===\n");
    return 0;
}