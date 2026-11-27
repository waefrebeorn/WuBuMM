// h3_qknorm_rope_v3.slang — GPU QK norm + RoPE (scalar version)
// Each workgroup handles ONE (token, head, dim) — scalar dispatch
// Dispatch: (N*HEADS, HDIM, 1) workgroups, 1 thread each
//
// Push: {total_tokens, HEADS, HDIM, ROPE_DIM, STRIDE}
// Binding 0: Q [N*STRIDE] float (input/output — in-place)
// Binding 1: K [N*STRIDE] float (input/output — in-place)
// Binding 2: cos_sin [N*ROPE_DIM*2] float (precomputed cos/sin)

[[vk::binding(0)]] RWStructuredBuffer<float> Q;
[[vk::binding(1)]] RWStructuredBuffer<float> K;
[[vk::binding(2)]] StructuredBuffer<float> cos_sin;
[[vk::push_constant]] uint params[6];

[numthreads(1, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID, uint3 gid : SV_GroupID) {
    uint N = params[0];
    uint HEADS = params[1];
    uint HDIM = params[2];
    uint ROPE_DIM = params[3];
    uint STRIDE = params[4];
    uint mode = params[5];  // 0 = norm+rope, 1 = norm only

    // Decode the linear group ID into (n, h, d)
    uint linear = gid.x;
    uint d = linear % HDIM;
    uint h = (linear / HDIM) % HEADS;
    uint n = linear / (HDIM * HEADS);

    if (n >= N || h >= HEADS || d >= HDIM) return;

    uint offset = n * STRIDE + h * HDIM + d;

    // For normalization, we need the sum of squares across all dims
    // Since this is a scalar dispatch, we compute the sum inline
    float q_sum = 0.0;
    float k_sum = 0.0;
    for (uint i = 0; i < HDIM; i++) {
        uint o = n * STRIDE + h * HDIM + i;
        float qv = Q[o];
        float kv = K[o];
        q_sum += qv * qv;
        k_sum += kv * kv;
    }

    // RMSNorm
    float q_scale = 1.0 / sqrt(q_sum / (float)HDIM + 1e-5);
    float k_scale = 1.0 / sqrt(k_sum / (float)HDIM + 1e-5);

    // Load and normalize
    float q_val = Q[offset] * q_scale;
    float k_val = K[offset] * k_scale;

    // Apply RoPE on first ROPE_DIM dims
    if (d < ROPE_DIM) {
        float cs = cos_sin[n * ROPE_DIM * 2 + d];
        float ss = cos_sin[n * ROPE_DIM * 2 + ROPE_DIM + d];

        uint half = ROPE_DIM / 2;
        if (d < half) {
            uint d2 = d + half;
            uint o2 = n * STRIDE + h * HDIM + d2;
            float q2 = Q[o2] * q_scale;
            float k2 = K[o2] * k_scale;
            Q[offset]  = q_val * cs - q2 * ss;
            Q[o2] = q2 * cs + q_val * ss;
            K[offset]  = k_val * cs - k2 * ss;
            K[o2] = k2 * cs + k_val * ss;
            return;
        }
    }

    // Write back (non-RoPE dims)
    Q[offset] = q_val;
    K[offset] = k_val;
}
