// h3_sla_attention.slang — Sparse-Linear Attention for H3 DiT
// Replaces full O(N^2) attention with sparse top-k blocks + linear attention
//
// Algorithm:
//   1. Mean-pool Q,K into blocks on CPU → select top-k key blocks → upload LUT
//   2. Precompute linear attention accumulators H=K^T@V, Z=sum(K) on CPU
//   3. GPU per (query_token, head):
//      a. Sparse: online softmax QK^T @ V over TOPK*BLK selected key tokens
//      b. Linear: O_lin = Q@H / (Q@Z + eps)
//      c. O = O_sparse + O_linear
//
// Push: {start_q, end_q, HEADS, HDIM, STRIDE, N, TOPK, BLK}
// Binding 0: Q [N*STRIDE] float
// Binding 1: K [N*STRIDE] float
// Binding 2: V [N*STRIDE] float
// Binding 3: LUT [N_Q_BLOCKS * TOPK] int (selected key block indices)
// Binding 4: H_acc [HEADS * HDIM * HDIM] float (K^T @ V per head)
// Binding 5: Z_acc [HEADS * HDIM] float (sum(K) per head)
// Binding 6: Out [N*STRIDE] float
//
// Dispatch: (end_q - start_q, HEADS, 1) workgroups, 128 threads each
// Same dispatch pattern as h3_attention_v6.slang

[[vk::binding(0)]] StructuredBuffer<float> Q;
[[vk::binding(1)]] StructuredBuffer<float> K;
[[vk::binding(2)]] StructuredBuffer<float> V;
[[vk::binding(3)]] StructuredBuffer<int> LUT;
[[vk::binding(4)]] StructuredBuffer<float> H_acc;
[[vk::binding(5)]] StructuredBuffer<float> Z_acc;
[[vk::binding(6)]] RWStructuredBuffer<float> Out;
[[vk::push_constant]] uint params[8];

// Shared memory
groupshared float sh_scores[384];     // QK scores for sparse tokens (max 6*64=384)
groupshared float sh_max;
groupshared float sh_sum;
groupshared float sh_partial[4];       // For cross-wave reduction (4 waves of 32)

[numthreads(128, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID, uint3 gid : SV_GroupID) {
    uint start_q = params[0];
    uint end_q = params[1];
    uint HEADS = params[2];
    uint HDIM = params[3];
    uint STRIDE = params[4];
    uint N = params[5];
    uint TOPK = params[6];
    uint BLK = params[7];

    uint qi = start_q + gid.x;
    uint h = gid.y;
    uint d = tid.x;

    if (qi >= end_q || qi >= N || h >= HEADS) return;

    uint q_offset = qi * STRIDE + h * HDIM;
    float inv_sqrt_d = 1.0 / sqrt((float)HDIM);
    uint q_block = qi / BLK;

    // Total number of sparse key tokens to process
    uint n_sparse_tokens = TOPK * BLK;
    if (n_sparse_tokens > 384) n_sparse_tokens = 384;

    // === PASS 1: Compute QK dot products for sparse tokens ===
    for (uint s = 0; s < n_sparse_tokens; s++) {
        // Determine actual key token index from LUT
        uint kb_idx = s / BLK;
        uint k_local = s % BLK;
        int kb = LUT[q_block * TOPK + kb_idx];
        uint ki = (kb >= 0) ? ((uint)kb * BLK + k_local) : N;  // N = invalid

        float partial = 0.0;
        if (ki < N && d < HDIM) {
            uint k_offset = ki * STRIDE + h * HDIM;
            partial = Q[q_offset + d] * K[k_offset + d];
        }

        // Cross-wave reduction: WaveActiveSum gives sum within wave (32 threads)
        // Need to sum across all 4 waves (128 threads / 32 wave size = 4 waves)
        float wave_sum = WaveActiveSum(partial);

        // First thread of each wave writes to shared memory
        uint wave_id = d / 32;
        uint lane_id = d % 32;
        if (lane_id == 0) {
            sh_partial[wave_id] = wave_sum;
        }
        GroupMemoryBarrierWithGroupSync();

        // Thread 0 sums the partial results from all waves
        if (d == 0) {
            float total = sh_partial[0] + sh_partial[1] + sh_partial[2] + sh_partial[3];
            sh_scores[s] = total * inv_sqrt_d;
        }
        GroupMemoryBarrierWithGroupSync();
    }

    // === PASS 2: Softmax (find max) ===
    if (d == 0) {
        float m = -1e30;
        for (uint s = 0; s < n_sparse_tokens; s++) {
            if (sh_scores[s] > m) m = sh_scores[s];
        }
        sh_max = m;
    }
    GroupMemoryBarrierWithGroupSync();

    float gmax = sh_max;

    // === PASS 3: Compute exp and sum ===
    if (d == 0) {
        float sum = 0.0;
        for (uint s = 0; s < n_sparse_tokens; s++) {
            float e = exp(sh_scores[s] - gmax);
            sh_scores[s] = e;
            sum += e;
        }
        sh_sum = sum;
    }
    GroupMemoryBarrierWithGroupSync();

    float gsum = 1.0 / (sh_sum + 1e-10);

    // === PASS 4: Weighted sum of V for sparse tokens + Linear attention ===
    if (d < HDIM) {
        float acc = 0.0;
        for (uint s = 0; s < n_sparse_tokens; s++) {
            uint kb_idx = s / BLK;
            uint k_local = s % BLK;
            int kb = LUT[q_block * TOPK + kb_idx];
            uint ki = (kb >= 0) ? ((uint)kb * BLK + k_local) : N;

            if (ki < N) {
                uint v_offset = ki * STRIDE + h * HDIM;
                acc += sh_scores[s] * V[v_offset + d];
            }
        }
        acc *= gsum;

        // === LINEAR ATTENTION ===
        // O_lin = Q @ H / (Q @ Z + eps)
        uint h_base = h * HDIM * HDIM;
        uint z_base = h * HDIM;

        float qH = 0.0;
        float qZ = 0.0;
        for (uint dd = 0; dd < HDIM; dd++) {
            float q_val = Q[q_offset + dd];
            qH += q_val * H_acc[h_base + dd * HDIM + d];
            qZ += q_val * Z_acc[z_base + dd];
        }
        float linear_out = qH / (qZ + 1e-5);

        // === COMBINE ===
        uint o_offset = qi * STRIDE + h * HDIM;
        Out[o_offset + d] = acc + linear_out;
    }
}
