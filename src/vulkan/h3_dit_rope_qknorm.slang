// h3_dit_rope_qknorm.slang — Apply per-head RMSNorm + RoPE to Q and K for H3 DiT
//
// Input:  Q [N, IH] and K [N, IH] (interleaved heads: h0_q(128), h0_k(128), h1_q(128), ...)
//         cos_sin [N, 96] (RoPE cos/sin for each token)
// Output: Q [N, IH] and K [N, IH] (modified in-place)
//
// Parameters: N=784, HEADS=56, HDIM=128, ROPE_DIM=96

[[vk::binding(0, 0)]] StructuredBuffer<float> Q;
[[vk::binding(1, 0)]] StructuredBuffer<float> K;
[[vk::binding(2, 0)]] StructuredBuffer<float> cos_sin;  // [N, ROPE_DIM]
[[vk::binding(3, 0)]] RWStructuredBuffer<float> Q_out;
[[vk::binding(4, 0)]] RWStructuredBuffer<float> K_out;

[[vk::push_constant]] struct PushConstants {
    uint N;       // num tokens (784)
    uint HEADS;   // 56
    uint HDIM;    // 128
    uint ROPE_DIM; // 96
} pc;

[shader("compute")]
[numthreads(128, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    uint idx = dtid.x;
    uint N = pc.N;
    uint HEADS = pc.HEADS;
    uint HDIM = pc.HDIM;
    uint ROPE_DIM = pc.ROPE_DIM;
    uint IH = HEADS * HDIM; // 7168

    // Each thread processes one element
    uint flat_idx = idx;
    if (flat_idx >= N * IH) return;

    uint token = flat_idx / IH;
    uint inner = flat_idx % IH;
    uint head = inner / HDIM;
    uint dim = inner % HDIM;

    // QK norm: per-head RMSNorm (no weight, elementwise_affine=False)
    // Compute RMS for this token+head
    float ss = 0.0;
    uint base = token * IH + head * HDIM;
    for (uint d = 0; d < HDIM; d++) {
        float v = Q[base + d];
        ss += v * v;
    }
    ss /= float(HDIM);
    float scale = rsqrt(ss + 1e-5);

    float q_val = Q[flat_idx] * scale;
    float k_val = K[flat_idx] * scale;

    // RoPE: rotate first ROPE_DIM dimensions
    if (dim < ROPE_DIM) {
        uint half = ROPE_DIM / 2;
        uint freq_idx = dim % half;
        // cos_sin layout: [token, 0..half-1] = cos, [token, half..ROPE_DIM-1] = sin
        float c = cos_sin[token * ROPE_DIM + freq_idx];
        float s = cos_sin[token * ROPE_DIM + half + freq_idx];

        if (dim < half) {
            // First half: [q0, q1, ..., q47] and [q48, ..., q95]
            float q_first = q_val;
            float q_second = Q[base + half + dim];
            q_val = q_first * c - q_second * s;

            float k_first = k_val;
            float k_second = K[base + half + dim];
            k_out_val = k_first * c - k_second * s;
        } else {
            // Second half
            uint pair_idx = dim - half;
            float q_first = Q[base + pair_idx];
            float q_second = q_val;
            q_val = q_first * c - q_second * s;

            float k_first = K[base + pair_idx];
            float k_second = k_val;
            k_out_val = k_first * c - k_second * s;
        }

        Q_out[flat_idx] = q_val;
        K_out[flat_idx] = k_out_val;
    } else {
        // Pass-through for dimensions >= ROPE_DIM
        Q_out[flat_idx] = q_val;
        K_out[flat_idx] = k_val;
    }
}
