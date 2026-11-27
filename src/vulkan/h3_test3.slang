// h3_test3.slang — 2 buffers, 3 push constants
[[vk::binding(0)]] StructuredBuffer<float> X;
[[vk::binding(1)]] RWStructuredBuffer<float> Out;
struct Params { uint n_rows; uint hidden; uint pad; };
[[vk::push_constant]] Params params;

[numthreads(256, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint row = tid.x;
    if (row >= params.n_rows) return;
    Out[row] = X[row];
}
