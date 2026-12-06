// h3_vae_transpose_k_f16.slang -- f16 transpose for coopmat attention-as-GEMM (VAE).
//
// The f32 twin (h3_vae_transpose_k.slang) materialises V^T [D x N] for the tiled GEMM.
// The coopmat attention path needs the same transpose in f16, into a PADDED stride
// (keys padded to a 128 multiple for the v10/v13 tiles): dst[d*stride+n] = src[n*D+d]
// for n < N. Pad columns (n >= N) are never written here; the caller zeroes the dst
// buffer first so padded PV contributions are exactly 0 * 0.
//
// Push: { D, N, stride }   Binding 0: src [N*D] f16   Binding 1: dst [D*stride] f16
[[vk::binding(0)]] StructuredBuffer<float16_t> K;
[[vk::binding(1)]] RWStructuredBuffer<float16_t> KT;
[[vk::push_constant]] uint params[3];

[numthreads(16, 16, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint d = tid.x;          // 0..D-1
    uint n = tid.y;          // 0..N-1
    uint D = params[0], N = params[1], S = params[2];
    if (d >= D || n >= N) return;
    KT[d * S + n] = K[n * D + d];
}
