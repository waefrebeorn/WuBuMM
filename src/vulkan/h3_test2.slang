// h3_test2.slang — 2 buffers, simple operation
[[vk::binding(0)]] StructuredBuffer<float> X;
[[vk::binding(1)]] RWStructuredBuffer<float> Out;
struct Params { uint num_elements; };
[[vk::push_constant]] Params params;

[numthreads(256, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint gid = tid.x;
    if (gid >= params.num_elements) return;
    Out[gid] = X[gid];
}
