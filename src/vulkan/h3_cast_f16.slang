// h3_cast_f16.slang -- f32 -> f16 elementwise cast, so the activation side of a GEMM can be half too.
//
// gemm_tiled_f16 needs BOTH operands in half. Weights are packed on the host at upload (the checkpoint is
// already fp16, we only widen it today), but activations live on the GPU, so they need a cast pass.
// Cost at our shapes: 3.7 M elements per block = 14.7 MB read + 7.4 MB written, i.e. ~2 ms at measured DMA.
// Bindings: 0 src f32 [n]   1 dst f16 [n]
// Push: { n }
[[vk::binding(0)]] StructuredBuffer<float> SRC;
[[vk::binding(1)]] RWStructuredBuffer<half> DST;
[[vk::push_constant]] uint params[1];

[numthreads(256, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint n = params[0];
    uint i = tid.x;
    if (i < n) DST[i] = (half)SRC[i];
}
