// h3_vae_gpu.slang — Chunked GPU attention for VAE decoder
// Processes Q in chunks to avoid TDR from large shared memory
// Each workgroup handles one (head, q_chunk) pair
//
// Push: {Q_CHUNK, N, HEADS, HDIM, STRIDE, q_start}
// Binding 0: Q [Q_CHUNK*STRIDE] float
// Binding 1: K [N*STRIDE] float
// Binding 2: V [N*STRIDE] float
// Binding 3: Out [Q_CHUNK*STRIDE] float

[[vk::binding(0)]] StructuredBuffer<float> Q;
[[vk::binding(1)]] StructuredBuffer<float> K;
[[vk::binding(2)]] StructuredBuffer<float> V;
[[vk::binding(3)]] RWStructuredBuffer<float> Out;
[[vk::push_constant]] uint params[6];

groupshared float sh_scores[256];
groupshared float sh_max;
groupshared float sh_sum;

[numthreads(256, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID, uint3 gid : SV_GroupID) {
    uint Q_CHUNK = params[0];
    uint N = params[1];
    uint HEADS = params[2];
    uint HDIM = params[3];
    uint STRIDE = params[4];
    uint q_start = params[5];
    
    uint h = gid.x;
    uint qi = gid.y;
    
    if (h >= HEADS || qi >= Q_CHUNK) return;
    
    uint global_q = q_start + qi;
    uint q_offset = qi * STRIDE + h * HDIM;
    float inv_sqrt_hd = 1.0 / sqrt((float)HDIM);
    
    // Compute scores for this query against all K
    float max_score = -1e30;
    for (uint k = 0; k < N; k++) {
        uint k_offset = k * STRIDE + h * HDIM;
        float dot = 0.0;
        unroll
        for (uint dd = 0; dd < HDIM; dd += 4) {
            dot += Q[q_offset + dd] * K[k_offset + dd];
            dot += Q[q_offset + dd + 1] * K[k_offset + dd + 1];
            dot += Q[q_offset + dd + 2] * K[k_offset + dd + 2];
            dot += Q[q_offset + dd + 3] * K[k_offset + dd + 3];
        }
        sh_scores[k] = dot * inv_sqrt_hd;
        if (sh_scores[k] > max_score) max_score = sh_scores[k];
    }
    
    // Online softmax
    float sum_exp = 0.0;
    for (uint k = 0; k < N; k++) {
        sh_scores[k] = exp(sh_scores[k] - max_score);
        sum_exp += sh_scores[k];
    }
    
    // Weighted sum of V
    uint out_offset = qi * STRIDE + h * HDIM;
    for (uint dd = 0; dd < HDIM; dd++) {
        float sum = 0.0;
        for (uint k = 0; k < N; k++) {
            sum += sh_scores[k] * V[k * STRIDE + h * HDIM + dd];
        }
        Out[out_offset + dd] = sum / sum_exp;
    }
}
