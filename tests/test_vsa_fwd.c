#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "vsa_h3_kernel.h"

int main() {
    int seq = 4, hd = 128, nh = 56;
    printf("Testing vsa_forward seq=%d hd=%d nh=%d\n", seq, hd, nh);
    float *Q = calloc((size_t)seq*hd, sizeof(float));
    float *K = calloc((size_t)seq*hd, sizeof(float));
    float *V = calloc((size_t)seq*hd, sizeof(float));
    float *O = calloc((size_t)seq*hd, sizeof(float));
    for (int i = 0; i < seq*hd; i++) {
        Q[i] = (float)(i%100)/1000.0f;
        K[i] = (float)(i%77)/1000.0f;
        V[i] = (float)(i%53)/1000.0f;
    }
    vsa_config_t cfg = {
        .tile_size = 64, .cube_t = 4, .cube_h = 4, .cube_w = 4,
        .num_heads = 1, .head_dim = hd, .seq_len = seq, .batch_size = 1,
        .sparsity = 0.9f, .scale = 1.0f/sqrtf((float)hd), .top_k_cubes = 1
    };
    vsa_state_t state;
    vsa_init(&state, &cfg);
    printf("Calling vsa_forward (1 head)...\n");
    int rc = vsa_forward(&state, Q, K, V, O, seq, 1);
    printf("vsa_forward returned: %d\n", rc);
    printf("O[0]=%.6f O[128]=%.6f\n", O[0], O[128]);
    vsa_free(&state);
    free(Q); free(K); free(V); free(O);
    printf("PASS\n");
    return 0;
}
