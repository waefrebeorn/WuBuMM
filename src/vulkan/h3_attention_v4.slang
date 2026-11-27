// h3_attention_v4.slang — Full softmax attention for H3 with wave intrinsics
// N=800 tokens, HEADS=56, HDIM=128, STRIDE=7168
//
// WaveActiveMax/WaveActiveSum reduce barriers from 4 to 2
// Eliminates serial thread-0 loop over N=800 elements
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

groupshared float sh_scores[800];
groupshared float sh_max_sum[2];  // [0]=max, [1]=sum

[numthreads(128, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID, uint3 gid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
    uint N = params[0];
    uint HEADS = params[1];
    uint HDIM = params[2];
    uint STRIDE = params[3];

    uint qi = gid.x;
    uint h  = gid.y;
    uint d  = tid.x;
    uint li = lid.x;

    if (qi >= N || h >= HEADS) return;

    uint q_offset = qi * STRIDE + h * HDIM;
    float inv_sqrt_hd = 1.0 / sqrt((float)HDIM);

    // Pass 1: Compute Q·K^T scores for all keys
    // Each thread handles keys k = d, d+128, d+256, ... < N
    float local_max = -1e30;
    for (uint k = d; k < N; k += 128) {
        uint k_offset = k * STRIDE + h * HDIM;
        float dot = 0.0;
        [unroll]
        for (uint dd = 0; dd < HDIM; dd++) {
            dot += Q[q_offset + dd] * K[k_offset + dd];
        }
        float score = dot * inv_sqrt_hd;
        sh_scores[k] = score;
        if (score > local_max) local_max = score;
    }

    // Wave-level max reduction (wave size = 32 on Turing)
    float wave_max = WaveActiveMax(local_max);

    // First lane of each wave writes to shared memory
    uint wave_id = li / 32;
    uint lane_in_wave = WaveGetLaneIndex();
    if (lane_in_wave == 0) {
        sh_max_sum[wave_id] = wave_max;  // reuse first 4 slots
    }
    GroupMemoryBarrierWithGroupSync();

    // Final max reduction across 4 waves
    if (li < 4) {
        float m = sh_max_sum[li];
        float final_max = WaveActiveMax(m);
        if (li == 0) sh_max_sum[0] = final_max;
    }
    GroupMemoryBarrierWithGroupSync();

    float gmax = sh_max_sum[0];

    // Pass 2: Compute exp(score - max) and sum
    float local_sum = 0.0;
    for (uint k = d; k < N; k += 128) {
        float e = exp(sh_scores[k] - gmax);
        sh_scores[k] = e;
        local_sum += e;
    }

    // Wave-level sum reduction
    float wave_sum = WaveActiveSum(local_sum);
    if (lane_in_wave == 0) {
        sh_max_sum[wave_id] = wave_sum;
    }
    GroupMemoryBarrierWithGroupSync();

    // Final sum reduction
    if (li < 4) {
        float s = sh_max_sum[li];
        float final_sum = WaveActiveSum(s);
        if (li == 0) sh_max_sum[1] = final_sum;
    }
    GroupMemoryBarrierWithGroupSync();

    float gsum = 1.0 / (sh_max_sum[1] + 1e-10);

    // Pass 3: Weighted sum of V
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
