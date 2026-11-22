// h3_qknorm_rope_v4.slang — GPU QK norm + RoPE (linear dispatch)
// Dispatch: (N*HEADS, 1, 1) workgroups with 128 threads each
// Each workgroup handles one (token, head) pair
//
// Push: {N, HEADS, HDIM, ROPE_DIM, STRIDE, N*HEADS}
// Binding 0: Q [N*STRIDE] float (in-place)
// Binding 1: K [N*STRIDE] float (in-place)
// Binding 2: cos_sin [N*ROPE_DIM*2] float

[[vk::binding(0)]] RWStructuredBuffer<float> Q;
[[vk::binding(1)]] RWStructuredBuffer<float> K;
[[vk::binding(2)]] StructuredBuffer<float> cos_sin;
[[vk::binding(3)]] StructuredBuffer<float> qk_w; // [q_norm(HD), k_norm(HD)]
[[vk::push_constant]] uint params[6];

groupshared float sh_q[128];
groupshared float sh_k[128];

[numthreads(128, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID, uint3 gid : SV_GroupID, uint3 ltid : SV_GroupThreadID) {
    uint N = params[0];
    uint HEADS = params[1];
    uint HDIM = params[2];
    uint ROPE_DIM = params[3];
    uint STRIDE = params[4];
    uint total_workgroups = params[5];

    uint linear = gid.x;
    if (linear >= total_workgroups) return;

    uint h = linear % HEADS;
    uint n = linear / HEADS;
    uint d = ltid.x;  // LOCAL thread id (0..127); SV_DispatchThreadID would include gid.x*128

    if (d >= HDIM) return;

    uint offset = n * STRIDE + h * HDIM + d;

    // Load Q and K
    float q_val = Q[offset];
    float k_val = K[offset];

    // Store to shared memory
    sh_q[d] = q_val;
    sh_k[d] = k_val;
    GroupMemoryBarrierWithGroupSync();

    // Thread 0 computes sums
    if (d == 0) {
        float q_sum = 0.0;
        float k_sum = 0.0;
        for (uint i = 0; i < HDIM; i++) {
            q_sum += sh_q[i] * sh_q[i];
            k_sum += sh_k[i] * sh_k[i];
        }
        sh_q[0] = q_sum;
        sh_k[0] = k_sum;
    }
    GroupMemoryBarrierWithGroupSync();

    float q_scale = 1.0 / sqrt(sh_q[0] / (float)HDIM + 1e-5);
    float k_scale = 1.0 / sqrt(sh_k[0] / (float)HDIM + 1e-5);

    // Normalize, then apply the learned per-head-dim Q/K norm weights (spec).
    sh_q[d] = q_val * q_scale * qk_w[d];
    sh_k[d] = k_val * k_scale * qk_w[HDIM + d];
    GroupMemoryBarrierWithGroupSync();

    // Apply RoPE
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
