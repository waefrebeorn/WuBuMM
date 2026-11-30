// h3_vae_attention_gpu.slang — GPU attention for VAE decoder
// seq=3141 tokens, HEADS=32, HDIM=64
// Non-causal full self-attention with pre-applied RoPE
//
// Push: {start_q, end_q, HEADS, HDIM, STRIDE, N}
// Binding 0: Q [N*STRIDE] float
// Binding 1: K [N*STRIDE] float
// Binding 2: V [N*STRIDE] float
// Binding 3: Out [N*STRIDE] float

[[vk::binding(0)]] StructuredBuffer<float> Q;
[[vk::binding(1)]] StructuredBuffer<float> K;
[[vk::binding(2)]] StructuredBuffer<float> V;
[[vk::binding(3)]] RWStructuredBuffer<float> Out;
[[vk::push_constant]] uint params[6];

// Max seq = 3141, but we allocate for worst case
groupshared float sh_scores[3141];
groupshared float sh_max;
groupshared float sh_sum;

[numthreads(256, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint start_q = params[0];
    uint end_q = params[1];
    uint HEADS = params[2];
    uint HDIM = params[3];
    uint STRIDE = params[4];
    uint N = params[5];

    uint qi = start_q + gid.x;
    uint h = gid.y;
    uint d = gtid.x;   /* thread WITHIN the group: SV_DispatchThreadID is global, so using it
                          here made d run to 256*N and gated every write on d < HDIM */

    if (qi >= end_q || h >= HEADS) return;

    uint q_offset = qi * STRIDE + h * HDIM;
    float inv_sqrt = 1.0 / sqrt((float)HDIM);

    /* Pass 1: compute QK dot products, find max */
    float local_max = -1e30;
    for (uint k = d; k < N; k += 256) {
        uint k_offset = k * STRIDE + h * HDIM;
        float dot = 0.0;
        [unroll]
        for (uint dd = 0; dd < HDIM; dd++) {
            dot += Q[q_offset + dd] * K[k_offset + dd];
        }
        float score = dot * inv_sqrt;
        sh_scores[k] = score;
        if (score > local_max) local_max = score;
    }
    GroupMemoryBarrierWithGroupSync();

    /* Reduce max via thread 0 */
    if (d == 0) {
        float m = -1e30;
        for (uint k = 0; k < N; k++) {
            if (sh_scores[k] > m) m = sh_scores[k];
        }
        sh_max = m;
    }
    GroupMemoryBarrierWithGroupSync();

    float gmax = sh_max;

    /* Pass 2: compute exp and sum */
    float local_sum = 0.0;
    for (uint k = d; k < N; k += 256) {
        float e = exp(sh_scores[k] - gmax);
        sh_scores[k] = e;
        local_sum += e;
    }
    GroupMemoryBarrierWithGroupSync();

    /* Reduce sum */
    if (d == 0) {
        float s = 0.0;
        for (uint k = 0; k < N; k++) s += sh_scores[k];
        sh_sum = s;
    }
    GroupMemoryBarrierWithGroupSync();

    float gsum = 1.0 / (sh_sum + 1e-10);

    /* Pass 3: weighted sum of V */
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
