// h3_vae_attention_simple.slang — Simplified attention for VAE
// Just computes Q*K^T, writes scores to output
// Softmax and scores*V done on CPU (they're O(seq^2) not O(seq^2 * HD))
//
// Dispatch: (HEADS, N) workgroups
// Workgroup: 1 thread (simple, no shared memory needed)
//
// Push: {N, HEADS, HDIM, STRIDE}
// Binding 0: Q [N*STRIDE] float
// Binding 1: K [N*STRIDE] float
// Binding 2: Out [N*N*HEADS] float (scores[HEADS, N, N])

[[vk::binding(0)]] StructuredBuffer<float> Q;
[[vk::binding(1)]] StructuredBuffer<float> K;
[[vk::binding(2)]] RWStructuredBuffer<float> Out;
[[vk::push_constant]] uint params[4];

[numthreads(1, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID, uint3 gid : SV_GroupID) {
    uint N = params[0];
    uint HEADS = params[1];
    uint HDIM = params[2];
    uint STRIDE = params[3];

    uint h = gid.x;
    uint qi = gid.y;

    if (h >= HEADS || qi >= N) return;

    uint q_offset = qi * STRIDE + h * HDIM;
    float inv_sqrt_hd = 1.0 / sqrt((float)HDIM);

    for (uint k = 0; k < N; k++) {
        uint k_offset = k * STRIDE + h * HDIM;
        float dot = 0.0;
        for (uint dd = 0; dd < HDIM; dd++) {
            dot += Q[q_offset + dd] * K[k_offset + dd];
        }
        Out[h * N * N + qi * N + k] = dot * inv_sqrt_hd;
    }
}
