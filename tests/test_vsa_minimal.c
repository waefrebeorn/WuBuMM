#include <stdio.h>
#include "vsa_h3_kernel.h"

int main() {
    printf("Testing vsa_init with seq_len=4...\n");
    vsa_config_t cfg = {
        .tile_size = 64, .cube_t = 4, .cube_h = 4, .cube_w = 4,
        .num_heads = 56, .head_dim = 128, .seq_len = 4, .batch_size = 1,
        .sparsity = 0.9f, .scale = 1.0f/11.3137f, .top_k_cubes = 1
    };
    vsa_state_t state;
    int rc = vsa_init(&state, &cfg);
    printf("vsa_init returned: %d\n", rc);
    vsa_free(&state);
    printf("PASS\n");
    return 0;
}
