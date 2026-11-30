// h3_vae_transpose_k.slang -- K^T for attention-as-GEMM.
//
// The attention path is being rebuilt as two GEMMs (scores = Q @ K^T, out = P @ V) so it can run on the
// tiled GEMM kernel at ~178 GFLOPS instead of the bespoke shader's 68 GFLOPS. Our GEMM wants B as [K,N]
// row-major, but K is stored [N, D]; this kernel materialises K^T [D, N] once per head.
//
// Push: { D, N }            Binding 0: K [N*D]        Binding 1: KT [D*N]
[[vk::binding(0)]] StructuredBuffer<float> K;
[[vk::binding(1)]] RWStructuredBuffer<float> KT;
[[vk::push_constant]] uint params[2];

[numthreads(16, 16, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint d = tid.x;          // 0..D-1
    uint n = tid.y;          // 0..N-1
    uint D = params[0], N = params[1];
    if (d >= D || n >= N) return;
    KT[d * N + n] = K[n * D + d];
}
