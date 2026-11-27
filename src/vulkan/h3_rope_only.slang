// h3_rope_only.slang — Apply RoPE to Q or K (no RMSNorm)
// Simple element-wise operation, no shared memory needed
//
// Push: {N, HEADS, HDIM, ROPE_DIM}
// Binding 0: Q or K [N*HEADS*HDIM] float (in/out)
// Binding 1: cos_sin [N*ROPE_DIM] float
//
// cos_sin layout per token: [cos_t(16), sin_t(16), cos_h(16), sin_h(16), cos_w(16), sin_w(16)]
// Applied to Q/K dims: [t(0..31), h(32..63), w(64..95)]

[[vk::binding(0)]] RWStructuredBuffer<float> QK;
[[vk::binding(1)]] StructuredBuffer<float> cos_sin;
[[vk::push_constant]] uint params[4];

[numthreads(128, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID, uint3 gid : SV_GroupID) {
    uint N = params[0];
    uint HEADS = params[1];
    uint HDIM = params[2];
    uint ROPE_DIM = params[3];

    uint n = gid.x;      // token index
    uint h = gid.y;      // head index

    if (n >= N || h >= HEADS) return;

    uint base = n * HEADS * HDIM + h * HDIM;
    uint cs_base = n * ROPE_DIM;

    // Apply RoPE to first ROPE_DIM dims
    // 3 axes × 16 freqs = 48 dims
    for (int ax = 0; ax < 3; ax++) {
        for (int f = 0; f < 16; f++) {
            float c = cos_sin[cs_base + ax * 32 + f];
            float s = cos_sin[cs_base + ax * 32 + 16 + f];
            uint d0 = ax * 32 + f;
            uint d1 = d0 + 16;
            float v0 = QK[base + d0];
            float v1 = QK[base + d1];
            QK[base + d0] = v0 * c - v1 * s;
            QK[base + d1] = v1 * c + v0 * s;
        }
    }
}
