// gemm.slang — Tiled matrix multiply compute shader for WuBuMM.
// C[M,K] = A[M,N] * B[N,K] (all row-major, FP32)
//
// Uses 16x16 work groups with shared memory tiling.
// Each thread computes one element of C.

[[vk::binding(0)]] StructuredBuffer<float> A;
[[vk::binding(1)]] StructuredBuffer<float> B;
[[vk::binding(2)]] RWStructuredBuffer<float> C;

struct Params {
    uint M;
    uint N;
    uint K;
    uint pad;
};
[[vk::push_constant]] Params params;

groupshared float Asub[16][16];
groupshared float Bsub[16][16];

[numthreads(16, 16, 1)]
void main3D(uint3 tid : SV_DispatchThreadID, uint3 lid : SV_GroupThreadID) {
    uint row = tid.x;  // M dimension
    uint col = tid.y;  // K dimension

    float sum = 0.0;
    uint numTiles = (params.N + 15) / 16;

    for (uint t = 0; t < numTiles; t++) {
        // Load tile from A and B into shared memory
        uint tiledCol = t * 16 + lid.y;
        uint tiledRow = t * 16 + lid.x;

        Asub[lid.x][lid.y] = (row < params.M && tiledCol < params.N) ?
            A[row * params.N + tiledCol] : 0.0;
        Bsub[lid.x][lid.y] = (tiledRow < params.N && col < params.K) ?
            B[tiledRow * params.K + col] : 0.0;

        GroupMemoryBarrierWithGroupSync();

        // Compute partial dot product
        for (uint k = 0; k < 16; k++) {
            sum += Asub[lid.x][k] * Bsub[k][lid.y];
        }

        GroupMemoryBarrierWithGroupSync();
    }

    if (row < params.M && col < params.K) {
        C[row * params.K + col] = sum;
    }
}
