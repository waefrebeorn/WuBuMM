// h3_vae_repack.slang -- token-major <-> head-major repack for the GEMM attention path.
//
// The shared GEMM kernel treats A as [M][K] row-major and B as [N][K] row-major (verified in gemm_tiled.slang
// lines 60-90). A per-head GEMM therefore needs that head's rows CONTIGUOUS, i.e. head-major memory:
//     token-major:  x[s * DIM + h * HD + d]
//     head-major:   x[h * N * HD + s * HD + d]
// With head-major q and k, S = Q @ K^T is a plain GEMM with no transpose (B already carries the [N][K] shape
// that K^T needs). The output of P @ V is naturally head-major too, so it is repacked back once.
//
// Bindings: 0 src [N*DIM]  1 dst [N*DIM]
// Push: { N, DIM, HEADS, HD, dir }   dir=0 token->head, dir=1 head->token
[[vk::binding(0)]] StructuredBuffer<float> SRC;
[[vk::binding(1)]] RWStructuredBuffer<float> DST;
[[vk::push_constant]] uint params[5];

[numthreads(256, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint N = params[0], DIM = params[1], HEADS = params[2], HD = params[3], dir = params[4];
    uint i = tid.x;                       // flat token-major index
    if (i >= N * DIM) return;
    uint s = i / DIM;
    uint r = i % DIM;
    uint h = r / HD;
    uint d = r % HD;
    uint j = (dir == 0) ? (h * N * HD + s * HD + d)   /* token-major -> head-major */
                        : (s * DIM  + h * HD + d);    /* head-major -> token-major, src indexed head-major */
    if (dir == 0) DST[j] = SRC[i];
    else {
        uint si = h * N * HD + s * HD + d;            /* source is head-major */
        DST[i] = SRC[si];
    }
}
