import numpy as np
from safetensors.torch import load_file

# Load the QKV weight from checkpoint
sd = load_file("D:/code/Wan2GP/ckpts/MiniMax-H3-Turbo-MERGED.safetensors")
qkv_raw = sd["blocks.0.attn.qkv_proj.weight"]
qkv_scale = sd["blocks.0.attn.qkv_proj.weight_scale"].float().numpy()
qkv_deq = qkv_raw.float().numpy() * qkv_scale

# The C code uploads bw.qkv to the GPU
# bw.qkv is loaded as: wubumm_st_get_f32_direct(st, "blocks.0.attn.qkv_proj.weight", bw.qkv, 3*IH*H)
# But wait — the checkpoint stores this as INT8, not F32!
# Does wubumm_st_get_f32_direct handle INT8->F32 conversion?

print(f"qkv_raw dtype: {qkv_raw.dtype}")
print(f"qkv_raw shape: {qkv_raw.shape}")
print(f"qkv_scale shape: {qkv_scale.shape}")

# Check: is the weight stored as INT8 in the checkpoint?
# If so, wubumm_st_get_f32_direct might not handle it correctly
# Let me check the checkpoint key names
qkv_keys = [k for k in sd.keys() if "qkv" in k]
print(f"\nQKV keys: {qkv_keys}")

# Check the dtype of the weight in the checkpoint
print(f"\nWeight dtype: {sd['blocks.0.attn.qkv_proj.weight'].dtype}")
print(f"Scale dtype: {sd['blocks.0.attn.qkv_proj.weight_scale'].dtype}")

# The C code does:
# 1. load_st_i8(st, "blocks.0.attn.qkv_proj.weight", tmp, 3*wq_bytes)  -- loads raw INT8
# 2. wubumm_st_get_f32_direct(st, "blocks.0.attn.qkv_proj.weight_scale", sc, 3*IH)  -- loads scale
# 3. Dequantizes: bw->qkv[row*H+col] = (float)(int8_t)tmp[row*H+col] * sc[row]

# But wait — the C code allocates bw->qkv as float* and loads INT8 into tmp (int8_t*)
# Then dequantizes into bw->qkv. This should be correct.

# Let me verify by checking if the C code's QKV weight matches Python
# The C code saves the weight before upload (we can add a debug print)

# Actually, let me check: does the C code's weight loading match?
# The C code uses load_st_i8 which expects ST_DTYPE_I8
# But what if the checkpoint stores the weight as a different dtype?

# Check the actual dtype in the safetensors file
print(f"\nActual dtype code: {sd['blocks.0.attn.qkv_proj.weight'].dtype}")
# torch.int8 = dtype code 1 (ST_DTYPE_I8)
# torch.float32 = dtype code 1 (but different in safetensors)

# Let me check if there's a mismatch
print(f"\nFirst 10 raw values: {qkv_raw.flatten()[:10]}")
print(f"First 10 scale values: {qkv_scale[:10]}")
print(f"First 10 dequantized: {qkv_deq.flatten()[:10]}")
