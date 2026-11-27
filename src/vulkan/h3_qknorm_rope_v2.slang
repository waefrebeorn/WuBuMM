// h3_qknorm_rope_v2.slang — GPU QK norm + RoPE (simple version)
// Each workgroup handles one (token, head) pair, 128 threads for HDIM=128
//
// Push: {total_tokens, HEADS, HDIM, ROPE_DIM, STRIDE}
// Binding 0: Q [N*STRIDE] float (input/output — in-place)
// Binding 1: K [N*STRIDE] float (input/output — in-place)
// Binding 2: cos_sin [N*ROPE_DIM*2] float (precomputed cos/sin)

[[vk::binding(0)]] RWStructuredBuffer<float> Q;
[[vk::binding(1)]] RWStructuredBuffer<float> K;
[[vk::binding(2)]] StructuredBuffer<float> cos_sin;
[[vk::push_constant]] uint params[5];

groupshared float sh_q[128];
groupshared float sh_k[128];

[numthreads(128, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID, uint3 gid : SV_GroupID) {
    uint N = params[0];
    uint HEADS = params[1];
    uint HDIM = params[2];
    uint ROPE_DIM = params[3];
    uint STRIDE = params[4];

    uint n = gid.x;
    uint h = gid.y;
    uint d = tid.x;

    if (n >= N || h >= HEADS || d >= HDIM) return;

    uint offset = n * STRIDE + h * HDIM + d;

    // Load Q and K
    float q_val = Q[offset];
    float k_val = K[offset];

    // Store to shared memory for reduction
    sh_q[d] = q_val;
    sh_k[d] = k_val;
    GroupMemoryBarrierWithGroupSync();

    // Compute sum of squares via sequential reduction in thread 0
    // This is slow but correct
    if (d == 0) {
        float q_sum = 0.0;
        float k_sum = 0.0;
        for (uint i = 0; i < HDIM; i++) {
            q_sum += sh_q[i] * sh_q[i];
            k_sum += sh_k[i] * sh_k[i];
        }
        // Store sums in sh_q[0] and sh_k[0]
        sh_q[0] = q_sum;
        sh_k[0] = k_sum;
    }
    GroupMemoryBarrierWithGroupSync();

    float q_sum = sh_q[0];
    float k_sum = sh_k[0];

    // RMSNorm
    float q_scale = 1.0 / sqrt(q_sum / (float)HDIM + 1e-5);
    float k_scale = 1.0 / sqrt(k_sum / (float)HDIM + 1e-5);

    // Normalize
    sh_q[d] = q_val * q_scale;
    sh_k[d] = k_val * k_scale;
    GroupMemoryBarrierWithGroupSync();

    // Apply RoPE on first ROPE_DIM dims
    if (d < ROPE_DIM) {
        float cs = cos_sin[n * ROPE_DIM * 2 + d];
        float ss = cos_sin[n * ROPE_DIM * 2 + ROPE_DIM + d];

        uint half = ROPE_DIM / 2;
        if (d < half) {
            uint d2 = d + half;
            float q0 = sh_q[d], q1 = sh_q[d2];
            float k0 = sh_k[d], k1 = sh_k[d2];
            sh_q[d]  = q0 * cs - q1 * ss;
            sh_q[d2] = q1 * cs + q0 * ss;
            sh_k[d]  = k0 * cs - k1 * ss;
            sh_k[d2] = k1 * cs + k0 * ss;
        }
    }
    GroupMemoryBarrierWithGroupSync();

    // Write back
    Q[offset] = sh_q[d];
    K[offset] = sh_k[d];
}
