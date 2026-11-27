// clip_activations.slang — Clip activations to [-clip_val, clip_val]
// Binding 0: data [N] float (in-place)
// Push: {num_elements}

[[vk::binding(0)]] RWStructuredBuffer<float> data;
[[vk::push_constant]] uint params[1];

[numthreads(256, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint num = params[0];
    uint idx = tid.x;
    if (idx >= num) return;
    float clip_val = 100.0f;
    if (data[idx] > clip_val) data[idx] = clip_val;
    else if (data[idx] < -clip_val) data[idx] = -clip_val;
}
