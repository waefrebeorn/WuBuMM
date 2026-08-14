// gemv.slang — Matrix-vector multiply for WuBuMM inference.
// y[M] = W[M,K] * x[K]
// One thread per output element.

[[vk::binding(0)]] StructuredBuffer<float> W;
[[vk::binding(1)]] StructuredBuffer<float> x;
[[vk::binding(2)]] RWStructuredBuffer<float> y;

struct Params {
    uint M;
    uint K;
    uint pad;
    uint pad2;
};
[[vk::push_constant]] Params params;

[numthreads(256, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint row = tid.x;
    if (row >= params.M) return;

    float sum = 0.0;
    for (uint k = 0; k < params.K; k++) {
        sum += W[row * params.K + k] * x[k];
    }
    y[row] = sum;
}
