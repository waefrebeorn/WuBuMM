// h3_qknorm_rope.slang — QK norm + RoPE for H3 DiT
// One workgroup per (token, head). 128 threads per workgroup.
// Thread i handles dim i of the 128-dim head.
//
// Phase 1: Load Q/K, compute RMSNorm reduction
// Phase 2: Apply RMSNorm + RoPE using shared memory for rotation pairs
//
// Push constants: [total_tokens, HEADS, HDIM(128), ROPE_DIM(96)]
// Bindings:
//   0: Q [total_tokens * HEADS * HDIM] float (in/out)
//   1: K [total_tokens * HEADS * HDIM] float (in/out)
//   2: cos_sin [total_tokens * ROPE_DIM] float

[[vk::binding(0)]] RWStructuredBuffer<float> Q;
[[vk::binding(1)]] RWStructuredBuffer<float> K;
[[vk::binding(2)]] StructuredBuffer<float> cos_sin;
[[vk::push_constant]] uint params[4];

groupshared float sh_q[128];
groupshared float sh_k[128];
groupshared float sh_q_ss[128];
groupshared float sh_k_ss[128];

[numthreads(128, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID, uint3 gid : SV_GroupID) {
    uint total_tokens = params[0];
    uint HEADS = params[1];
    uint HDIM = params[2];
    uint ROPE_DIM = params[3];

    uint head = gid.x;
    uint token = gid.y;
    if (head >= HEADS || token >= total_tokens) return;

    uint d = tid.x;
    uint base = token * (HEADS * HDIM) + head * HDIM;
    uint cs_base = token * ROPE_DIM;

    // Phase 1: Load into shared memory + compute squared sums
    float qv = Q[base + d];
    float kv = K[base + d];
    sh_q[d] = qv;
    sh_k[d] = kv;
    sh_q_ss[d] = qv * qv;
    sh_k_ss[d] = kv * kv;
    GroupMemoryBarrierWithGroupSync();

    // Tree reduction for RMSNorm
    for (uint stride = 64; stride > 0; stride >>= 1) {
        if (d < stride) {
            sh_q_ss[d] += sh_q_ss[d + stride];
            sh_k_ss[d] += sh_k_ss[d + stride];
        }
        GroupMemoryBarrierWithGroupSync();
    }

    float q_scale = rsqrt(sh_q_ss[0] / float(HDIM) + 1e-5f);
    float k_scale = rsqrt(sh_k_ss[0] / float(HDIM) + 1e-5f);

    // Phase 2: Apply RMSNorm
    float q_normed = sh_q[d] * q_scale;
    float k_normed = sh_k[d] * k_scale;

    // Phase 3: Apply RoPE to first ROPE_DIM dims
    if (d < ROPE_DIM) {
        uint axis = d / 32;
        uint ax_d = d % 32;
        uint freq = ax_d % 16;
        bool is_second_half = (ax_d >= 16);

        uint pair_first = axis * 32 + freq;
        uint pair_second = pair_first + 16;

        float c = cos_sin[cs_base + axis * 32 + freq];
        float s = cos_sin[cs_base + axis * 32 + 16 + freq];

        // Read the rotation pair from shared memory (already normed)
        float q0 = sh_q[pair_first] * q_scale;
        float q1 = sh_q[pair_second] * q_scale;
        float k0 = sh_k[pair_first] * k_scale;
        float k1 = sh_k[pair_second] * k_scale;

        if (!is_second_half) {
            // Write first half of pair
            Q[base + pair_first] = q0 * c - q1 * s;
            K[base + pair_first] = k0 * c - k1 * s;
        } else {
            // Write second half of pair
            Q[base + pair_second] = q1 * c + q0 * s;
            K[base + pair_second] = k1 * c + k0 * s;
        }
    } else {
        // Dims >= ROPE_DIM: just write normed values
        Q[base + d] = q_normed;
        K[base + d] = k_normed;
    }
}
