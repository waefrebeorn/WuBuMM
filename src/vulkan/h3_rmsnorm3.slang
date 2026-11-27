// h3_rmsnorm3.slang — 3-buffer RMSNorm (separate input/output)
// HLSL-style to match existing working shaders
[[vk::binding(0)]] StructuredBuffer<float> X;
[[vk::binding(1)]] StructuredBuffer<float> Weight;
[[vk::binding(2)]] RWStructuredBuffer<float> Out;
struct Params { uint n_rows; uint hidden; uint pad; };
[[vk::push_constant]] Params params;

[numthreads(256, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint row = tid.x;
    if (row >= params.n_rows) return;

    uint base = row * params.hidden;

    float ss = 0.0;
    for (uint i = 0; i < params.hidden; i++) {
        float val = X[base + i];
        ss += val * val;
    }
    float rms = sqrt(ss / float(params.hidden) + 1e-6);

    for (uint i = 0; i < params.hidden; i++) {
        Out[base + i] = (X[base + i] / rms) * Weight[i];
    }
}
