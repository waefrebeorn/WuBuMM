// h3_attention_v2.slang — Per-head softmax attention
// Each workgroup computes attention for ONE head
// Workgroup: (N, 1, 1) threads — one per query token
//
// Push: {N, D, head_idx, 0}
// Buffers: Q [N*H*D], K [N*H*D], V [N*H*D], Output [N*H*D]

#version 450

layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(push_constant) uniform PushConstants {
    uint N;       // number of tokens
    uint D;       // head dim (128)
    uint head;    // which head to compute
    uint pad;
};

layout(set = 0, binding = 0) readonly buffer QBuf { float q[]; };
layout(set = 0, binding = 1) readonly buffer KBuf { float k[]; };
layout(set = 0, binding = 2) readonly buffer VBuf { float v[]; };
layout(set = 0, binding = 3) buffer OutBuf { float out_arr[]; };

void main() {
    uint qi = gl_GlobalInvocationID.x;
    if (qi >= N) return;
    
    float scale = 1.0 / sqrt(float(D));
    uint head_offset = head * D;
    
    // Compute attention scores for this query against all keys
    // scores[j] = sum_d(Q[qi, d] * K[j, d]) * scale
    float max_score = -1e30;
    float scores[256]; // max N=256... but N=784!
    
    // For N=784 we can't store all scores in registers
    // Need to use a two-pass approach or shared memory
    
    // Actually, let's use a different strategy:
    // 1. Compute all scores, track max
    // 2. Compute exp(score - max), track sum
    // 3. Compute weighted sum of V
    
    // Pass 1: compute scores and find max
    float max_val = -1e30;
    for (uint j = 0; j < N; j++) {
        float dot = 0.0;
        for (uint d = 0; d < D; d++) {
            dot += q[(qi * gl_NumWorkGroups.z + head) * D + d] * 
                   k[(j * gl_NumWorkGroups.z + head) * D + d];
        }
        float score = dot * scale;
        if (score > max_val) max_val = score;
        // Can't store all scores... need shared memory or global memory
    }
}
