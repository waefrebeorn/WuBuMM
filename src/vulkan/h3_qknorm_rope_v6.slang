// h3_qknorm_rope_v6.slang — GPU QK norm + RoPE (no shared memory, scalar)
// Each workgroup handles ONE (token, head) pair, 1 thread
// Dispatch: (N*HEADS, 1, 1)
// Push: {N, HEADS, HDIM, ROPE_DIM, STRIDE}
// Binding 0: Q [N*STRIDE] float (in-place)
// Binding 1: K [N*STRIDE] float (in-place)
// Binding 2: cos_sin [N*ROPE_DIM*2] float

[[vk::binding(0)]] RWStructuredBuffer<float> Q;
[[vk::binding(1)]] RWStructuredBuffer<float> K;
[[vk::binding(2)]] StructuredBuffer<float> cos_sin;
[[vk::push_constant]] uint params[5];

[numthreads(1, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID, uint3 gid : SV_GroupID) {
    uint N = params[0];
    uint HEADS = params[1];
    uint HDIM = params[2];
    uint ROPE_DIM = params[3];
    uint STRIDE = params[4];

    uint linear = gid.x;
    uint total_workgroups = N * HEADS;
    if (linear >= total_workgroups) return;

    uint h = linear % HEADS;
    uint n = linear / HEADS;

    uint base = n * STRIDE + h * HDIM;

    // RMSNorm
    float q_sum = 0.0;
    float k_sum = 0.0;
    for (uint d = 0; d < HDIM; d++) {
        float qv = Q[base + d];
        float kv = K[base + d];
        q_sum += qv * qv;
        k_sum += kv * kv;
    }

    float q_scale = 1.0 / sqrt(q_sum / (float)HDIM + 1e-5);
    float k_scale = 1.0 / sqrt(k_sum / (float)HDIM + 1e-5);

    // Normalize + RoPE
    for (uint d = 0; d < ROPE_DIM / 2; d++) {
        uint d2 = d + ROPE_DIM / 2;
        float cs = cos_sin[n * ROPE_DIM * 2 + d];
        float ss = cos_sin[n * ROPE_DIM * 2 + ROPE_DIM + d];

        float q0 = Q[base + d] * q_scale;
        float q1 = Q[base + d2] * q_scale;
        float k0 = K[base + d] * k_scale;
        float k1 = K[base + d2] * k_scale;

        Q[base + d]  = q0 * cs - q1 * ss;
        Q[base + d2] = q1 * cs + q0 * ss;
        K[base + d]  = k0 * cs - k1 * ss;
        K[base + d2] = k1 * cs + k0 * ss;
    }

    // Normalize remaining dims
    for (uint d = ROPE_DIM; d < HDIM; d++) {
        Q[base + d] *= q_scale;
        K[base + d] *= k_scale;
    }
}
