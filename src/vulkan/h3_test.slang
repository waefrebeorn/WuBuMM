// h3_test.slang — Trivial test shader
[[vk::binding(0)]] RWStructuredBuffer<float> X;
struct Params { uint num_elements; };
[[vk::push_constant]] Params params;

[numthreads(256, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint gid = tid.x;
    if (gid >= params.num_elements) return;
    X[gid] = X[gid];
}
