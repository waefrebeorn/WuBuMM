// h3_vae_attention.slang — Full softmax attention for H3 VAE decoder
// N=3141 tokens, HEADS=32, HDIM=64, STRIDE=2048
// Compatible with all GPUs (no wave operations)
//
// Dispatch: (HEADS, N) workgroups
// Workgroup: 128 threads
// Shared memory: N floats (scores) + 128 floats (reduction) + 2 floats (max, sum)

[[vk::binding(0)]] StructuredBuffer<float> Q;
[[vk::binding(1)]] StructuredBuffer<float> K;
[[vk::binding(2)]] StructuredBuffer<float> V;
[[vk::binding(3)]] RWStructuredBuffer<float> Out;
[[vk::push_constant]] uint params[4];

groupshared float sh_scores[3141];
groupshared float sh_reduce[128];
groupshared float sh_max;
groupshared float sh_sum;

[numthreads(128, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID, uint3 gid : SV_GroupID) {
    uint N = params[0];
    uint HEADS = params[1];
    uint HDIM = params[2];
    uint STRIDE = params[3];

    uint h = gid.x;
    uint qi = gid.y;
    uint d = tid.x;

    if (h >= HEADS || qi >= N) return;

    uint q_offset = qi * STRIDE + h * HDIM;
    float inv_sqrt_hd = 1.0 / sqrt((float)HDIM);

    // Pass 1: Compute Q*K^T scores
    for (uint k = d; k < N; k += 128) {
        uint k_offset = k * STRIDE + h * HDIM;
        float dot = 0.0;
        for (uint dd = 0; dd < HDIM; dd++) {
            dot += Q[q_offset + dd] * K[k_offset + dd];
        }
        sh_scores[k] = dot * inv_sqrt_hd;
    }
    GroupMemoryBarrierWithGroupSync();

    // Pass 2: Online softmax — find max
    float max_val = -1e30;
    for (uint k = d; k < N; k += 128) {
        if (sh_scores[k] > max_val) max_val = sh_scores[k];
    }
    sh_reduce[d] = max_val;
    GroupMemoryBarrierWithGroupSync();

    // Tree reduction for max
    for (uint stride = 64; stride > 0; stride >>= 1) {
        if (d < stride) {
            if (sh_reduce[d + stride] > sh_reduce[d]) sh_reduce[d] = sh_reduce[d + stride];
        }
        GroupMemoryBarrierWithGroupSync();
    }
    max_val = sh_reduce[0];
    GroupMemoryBarrierWithGroupSync();

    // Pass 3: Compute exp and local sum
    float local_sum = 0.0;
    for (uint k = d; k < N; k += 128) {
        float exp_val = exp(sh_scores[k] - max_val);
        sh_scores[k] = exp_val;
        local_sum += exp_val;
    }
    sh_reduce[d] = local_sum;
    GroupMemoryBarrierWithGroupSync();

    // Tree reduction for sum
    for (uint stride = 64; stride > 0; stride >>= 1) {
        if (d < stride) sh_reduce[d] += sh_reduce[d + stride];
        GroupMemoryBarrierWithGroupSync();
    }
    float inv_sum = 1.0 / sh_reduce[0];
    GroupMemoryBarrierWithGroupSync();

    // Normalize scores
    for (uint k = d; k < N; k += 128) {
        sh_scores[k] *= inv_sum;
    }
    GroupMemoryBarrierWithGroupSync();

    // Pass 4: Weighted sum of values
    uint out_offset = qi * STRIDE + h * HDIM;
    for (uint dd = d; dd < HDIM; dd += 128) {
        float sum = 0.0;
        for (uint k = 0; k < N; k++) {
            sum += sh_scores[k] * V[k * STRIDE + h * HDIM + dd];
        }
        Out[out_offset + dd] = sum;
    }
}
