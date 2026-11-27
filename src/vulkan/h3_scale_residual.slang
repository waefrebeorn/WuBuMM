// h3_scale_residual.slang — Fused scale + residual for VAE decoder
[[vk::binding(0)]] RWStructuredBuffer<float> X;
[[vk::binding(1)]] StructuredBuffer<float> Scale;
[[vk::binding(2)]] StructuredBuffer<float> Residual;
struct Params { uint num_elements; uint hidden; uint pad0; uint pad1; };
[[vk::push_constant]] Params params;

[numthreads(256, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint gid = tid.x;
    if (gid >= params.num_elements) return;
    float s = Scale[gid % params.hidden];
    X[gid] = X[gid] + s * Residual[gid];
}
