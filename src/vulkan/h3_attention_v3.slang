// h3_attention_v3.slang — Full softmax attention for H3
// N=784 tokens, HEADS=56, HDIM=128, STRIDE=7168
//
// Dispatch: (N, HEADS) = (784, 56) workgroups = 43904 total
// Workgroup: 128 threads
// Shared memory: N floats (scores) + N floats (exp_scores) = 2*784*4 = 6272 bytes
//
// Push: {N, HEADS, HDIM, STRIDE}
// Binding 0: Q [N*STRIDE] float
// Binding 1: K [N*STRIDE] float
// Binding 2: V [N*STRIDE] float
// Binding 3: Out [N*STRIDE] float

[[vk::binding(0)]] StructuredBuffer<float> Q;
[[vk::binding(1)]] StructuredBuffer<float> K;
[[vk::binding(2)]] StructuredBuffer<float> V;
[[vk::binding(3)]] RWStructuredBuffer<float> Out;
[[vk::push_constant]] uint params[4];

// Shared memory: scores array of N floats
groupshared float sh_scores[800];
groupshared float sh_max;
groupshared float sh_sum;

[numthreads(128, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID, uint3 gid : SV_GroupID) {
    uint N = params[0];
    uint HEADS = params[1];
    uint HDIM = params[2];
    uint STRIDE = params[3];

    uint qi = gid.x;
    uint h  = gid.y;
    uint d  = tid.x;

    if (qi >= N || h >= HEADS) return;

    uint q_offset = qi * STRIDE + h * HDIM;
    float inv_sqrt_hd = 1.0 / sqrt((float)HDIM);

    // Initialize shared max
    if (d == 0) sh_max = -1e30;
    GroupMemoryBarrierWithGroupSync();

    // Pass 1: Compute scores for all keys
    // Each thread handles keys k = d, d+128, d+256, ... < N
    for (uint k = d; k < N; k += 128) {
        uint k_offset = k * STRIDE + h * HDIM;
        float dot = 0.0;
        for (uint dd = 0; dd < HDIM; dd++) {
            dot += Q[q_offset + dd] * K[k_offset + dd];
        }
        float score = dot * inv_sqrt_hd;
        sh_scores[k] = score;
        // Atomic max for floating point (approximate: use compare-and-swap or just reduce later)
        // For simplicity, we'll do a reduction after storing all scores
    }
    GroupMemoryBarrierWithGroupSync();

    // Find max score via reduction (all threads participate)
    // Each thread finds max of its subset
    float local_max = -1e30;
    for (uint k = d; k < N; k += 128) {
        if (sh_scores[k] > local_max) local_max = sh_scores[k];
    }
    // Reduce across threads
    // Use a simple approach: thread 0 reads all scores
    // Actually, let's do a proper reduction
    // Store local_max in sh_scores[d] (reuse memory)
    if (d < 128) {
        // Only first 128 threads (all of them since numthreads=128)
    }

    // Simple approach: thread 0 finds max of all N scores
    if (d == 0) {
        float m = -1e30;
        for (uint k = 0; k < N; k++) {
            if (sh_scores[k] > m) m = sh_scores[k];
        }
        sh_max = m;
    }
    GroupMemoryBarrierWithGroupSync();

    float gmax = sh_max;

    // Pass 2: compute exp(score - max) and sum
    // Each thread handles its subset of keys
    float local_sum = 0.0;
    for (uint k = d; k < N; k += 128) {
        float e = exp(sh_scores[k] - gmax);
        sh_scores[k] = e;  // reuse scores array for exp values
        local_sum += e;
    }

    // Reduce sum: thread 0 sums all
    if (d == 0) {
        float s = 0.0;
        for (uint k = 0; k < N; k++) s += sh_scores[k];
        sh_sum = s;
    }
    GroupMemoryBarrierWithGroupSync();

    float gsum = 1.0 / (sh_sum + 1e-10);

    // Pass 3: weighted sum of V
    // Each thread computes one dimension d of the output
    if (d < HDIM) {
        float acc = 0.0;
        for (uint k = 0; k < N; k++) {
            uint v_offset = k * STRIDE + h * HDIM;
            acc += sh_scores[k] * V[v_offset + d];
        }
        uint o_offset = qi * STRIDE + h * HDIM;
        Out[o_offset + d] = acc * gsum;
    }
}
