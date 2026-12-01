// h3_attention_v6_online.slang — attention over ALL N keys with an ONLINE (streaming) softmax.
//
// REPLACES the score-row-in-shared-memory kernel in h3_attention_v6.slang, which declared
//     groupshared float sh_scores[1024];
// and indexed it by the runtime token count (its own header said "N=800 tokens"). At 448x256, N = 784, so it
// fitted and produced a correct latent. At 1344x768, N = 7056, so it wrote ~6000 floats past the end of the
// array and read them back as softmax weights: every token attended with essentially arbitrary weights, which is
// exactly the 16-pixel confetti seen at 768p. Chunking queries upstream (start_q/end_q) never helped, because a
// workgroup attends over all N keys regardless of which queries it owns.
//
// A larger constant would be the same bug with a later expiry date. Instead the keys are consumed in tiles of
// CT (which fits shared memory) and the softmax is accumulated online:
//     m_new = max(m_run, max(tile))
//     s_new = s_run * exp(m_run - m_new) + sum(exp(tile - m_new))
//     acc   = acc   * exp(m_run - m_new) + sum(exp(tile - m_new) * V)
// This is the exact full softmax for any N, in fixed shared memory, with each QK dot still computed once.
//
// Push: {start_q, end_q, HEADS, HDIM, STRIDE, N}; Q/K/V/Out are [N*STRIDE] floats.
// Dispatch: (end_q - start_q) x HEADS workgroups, 128 threads; thread d owns output element d of the head.

[[vk::binding(0)]] StructuredBuffer<float> Q;
[[vk::binding(1)]] StructuredBuffer<float> K;
[[vk::binding(2)]] StructuredBuffer<float> V;
[[vk::binding(3)]] RWStructuredBuffer<float> Out;
[[vk::push_constant]] uint params[6];

#define CT 1024    /* key tile in shared memory; NOT a bound on N */

groupshared float sh_scores[CT];
groupshared float sh_partial[128];
groupshared float sh_max;
groupshared float sh_sum;

[numthreads(128, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID, uint3 gid : SV_GroupID, uint3 ltid : SV_GroupThreadID) {
    uint start_q = params[0];
    uint end_q   = params[1];
    uint HEADS   = params[2];
    uint HDIM    = params[3];
    uint STRIDE  = params[4];
    uint N       = params[5];

    uint qi = start_q + gid.x;
    uint h  = gid.y;
    uint d  = ltid.x;

    if (qi >= end_q || h >= HEADS) return;

    uint q_offset = qi * STRIDE + h * HDIM;
    float inv_sqrt = 1.0 / sqrt((float)HDIM);

    float run_max = -3.0e38;
    float run_sum = 0.0;
    float acc     = 0.0;

    for (uint k0 = 0; k0 < N; k0 += CT) {
        uint klen = N - k0;
        if (klen > CT) klen = CT;

        /* ---- tile pass 1: raw scores ---- */
        float local_max = -3.0e38;
        for (uint j = d; j < klen; j += 128) {
            uint k_offset = (k0 + j) * STRIDE + h * HDIM;
            float dot = 0.0;
            for (uint dd = 0; dd < HDIM; dd++) dot += Q[q_offset + dd] * K[k_offset + dd];
            float score = dot * inv_sqrt;
            sh_scores[j] = score;
            if (score > local_max) local_max = score;
        }
        GroupMemoryBarrierWithGroupSync();

        /* ---- tile max ---- */
        sh_partial[d] = local_max;
        GroupMemoryBarrierWithGroupSync();
        for (uint stride = 64; stride > 0; stride >>= 1) {
            if (d < stride) sh_partial[d] = max(sh_partial[d], sh_partial[d + stride]);
            GroupMemoryBarrierWithGroupSync();
        }
        if (d == 0) sh_max = sh_partial[0];
        GroupMemoryBarrierWithGroupSync();

        float new_max = max(run_max, sh_max);
        /* exp(-3e38 - anything) == 0, so an empty accumulator stays empty by construction on the first tile. */
        float rescale = exp(run_max - new_max);

        /* ---- tile pass 2: exponentials against the running max ---- */
        float local_sum = 0.0;
        for (uint j = d; j < klen; j += 128) {
            float e = exp(sh_scores[j] - new_max);
            sh_scores[j] = e;
            local_sum += e;
        }
        GroupMemoryBarrierWithGroupSync();

        /* ---- tile sum ---- */
        sh_partial[d] = local_sum;
        GroupMemoryBarrierWithGroupSync();
        for (uint stride = 64; stride > 0; stride >>= 1) {
            if (d < stride) sh_partial[d] += sh_partial[d + stride];
            GroupMemoryBarrierWithGroupSync();
        }
        if (d == 0) sh_sum = sh_partial[0];
        GroupMemoryBarrierWithGroupSync();

        run_sum = run_sum * rescale + sh_sum;

        /* ---- tile pass 3: weighted V ---- */
        if (d < HDIM) {
            float a = 0.0;
            for (uint j = 0; j < klen; j++) {
                uint v_offset = (k0 + j) * STRIDE + h * HDIM;
                a += sh_scores[j] * V[v_offset + d];
            }
            acc = acc * rescale + a;
        }
        run_max = new_max;

        GroupMemoryBarrierWithGroupSync();   /* sh_scores is reused by the next tile */
    }

    if (d < HDIM) {
        uint o_offset = qi * STRIDE + h * HDIM;
        Out[o_offset + d] = acc / (run_sum + 1e-10);
    }
}
