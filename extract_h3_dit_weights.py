#!/usr/bin/env python3
"""Extract H3 DiT weights from FL2VA checkpoint for C11 inference.
Handles: video-only AdaLN, QKV splitting, FFN splitting, INT8 raw bytes + scales."""
import json, struct, os
import numpy as np

ckpt_path = r"D:\code\Wan2GP\ckpts\MiniMax-H3-FL2VA-pruned_rank8_int8_convrot.safetensors"
out_dir = r"C:\Users\eman5\WuBuMM\build\h3_q8_weights"
os.makedirs(out_dir, exist_ok=True)

print("Reading checkpoint header...")
with open(ckpt_path, "rb") as f:
    hs = struct.unpack("<Q", f.read(8))[0]
    header = json.loads(f.read(hs).decode('utf-8'))
    data_start = 8 + hs

print(f"Header: {hs} bytes, {len(header)} tensors")

def read_raw(name, dtype="f32"):
    """Read raw tensor data."""
    info = header[name]
    offsets = info["data_offsets"]
    with open(ckpt_path, "rb") as f:
        f.seek(data_start + offsets[0])
        raw = f.read(offsets[1] - offsets[0])
    if dtype == "f32":
        return np.frombuffer(raw, dtype=np.float32).copy()
    elif dtype == "bf16":
        u16 = np.frombuffer(raw, dtype=np.uint16)
        return ((u16.astype(np.uint32) << 16).view(np.float32)).copy()
    elif dtype == "i8":
        return raw  # raw bytes
    elif dtype == "u8":
        return raw
    return raw

def save_f32(arr, name):
    arr.astype(np.float32).tofile(os.path.join(out_dir, name))
    print(f"  {name}: {arr.shape}")

def save_bytes(data, name):
    with open(os.path.join(out_dir, name), "wb") as f:
        f.write(data)
    print(f"  {name}: {len(data)} bytes")

H = 5376
IH = 7168   # 56*128
FD = 14336  # FFN hidden
TE = 8

# Video patch projection
print("Extracting video patch proj...")
video_patch_w = read_raw("video_patch_proj.weight", "f32")
video_patch_b = read_raw("video_patch_proj.bias", "f32")
save_f32(video_patch_w.reshape(H, 96), "video_patch_proj_weight.f32")
save_f32(video_patch_b, "video_patch_proj_bias.f32")

# AdaLN t_table
print("Extracting AdaLN t_table...")
adaln_table = read_raw("adaln_t_table", "f32")
save_f32(adaln_table, "adaln_t_table.f32")

# Per-block weights
for bl in range(50):
    print(f"Block {bl}...")
    
    # AdaLN: video-only [32268, 8] from full [96768, 8]
    adaln_full_w = read_raw(f"blocks.{bl}.adaln_proj.linear.weight", "f32")
    adaln_full_b = read_raw(f"blocks.{bl}.adaln_proj.linear.bias", "f32")
    # Reshape to [96768, 8] -> take first 6*H = 32268 rows
    adaln_w = adaln_full_w.reshape(-1, TE)[:6*H]  # [32268, 8]
    adaln_b = adaln_full_b[:6*H]     # [32268]
    save_f32(adaln_w, f"block_{bl}_adaln_video_w.f32")
    save_f32(adaln_b, f"block_{bl}_adaln_video_b.f32")
    
    # QKV: combined INT8 [21504, 5376] -> split to Q, K, V
    qkv_raw = read_raw(f"blocks.{bl}.attn.qkv_proj.weight", "i8")
    qkv = np.frombuffer(qkv_raw, dtype=np.int8).reshape(21504, 5376)
    save_bytes(qkv[:7168].tobytes(), f"block_{bl}_q.i8")
    save_bytes(qkv[7168:14336].tobytes(), f"block_{bl}_k.i8")
    save_bytes(qkv[14336:].tobytes(), f"block_{bl}_v.i8")
    
    # QKV scales
    qkv_scale = read_raw(f"blocks.{bl}.attn.qkv_proj.weight_scale", "f32")
    save_f32(qkv_scale[:7168], f"block_{bl}_q.scale")
    save_f32(qkv_scale[7168:14336], f"block_{bl}_k.scale")
    save_f32(qkv_scale[14336:], f"block_{bl}_v.scale")
    
    # Output projection INT8 [5376, 7168]
    out_raw = read_raw(f"blocks.{bl}.attn.out_proj.weight", "i8")
    out_arr = np.frombuffer(out_raw, dtype=np.int8).reshape(5376, 7168)
    save_bytes(out_arr.tobytes(), f"block_{bl}_out.i8")
    out_scale = read_raw(f"blocks.{bl}.attn.out_proj.weight_scale", "f32")
    save_f32(out_scale, f"block_{bl}_out.scale")
    
    # FFN fc1 INT8 [28672, 5376] -> gate [14336, 5376] + up [14336, 5376]
    fc1_raw = read_raw(f"blocks.{bl}.mlp.fc1.weight", "i8")
    fc1 = np.frombuffer(fc1_raw, dtype=np.int8).reshape(28672, 5376)
    save_bytes(fc1[:14336].tobytes(), f"block_{bl}_ffg.i8")
    save_bytes(fc1[14336:].tobytes(), f"block_{bl}_ff1.i8")
    fc1_scale = read_raw(f"blocks.{bl}.mlp.fc1.weight_scale", "f32")
    save_f32(fc1_scale[:14336], f"block_{bl}_ffg.scale")
    save_f32(fc1_scale[14336:], f"block_{bl}_ff1.scale")
    
    # FFN fc2 INT8 [5376, 14336] = down
    fc2_raw = read_raw(f"blocks.{bl}.mlp.fc2.weight", "i8")
    fc2 = np.frombuffer(fc2_raw, dtype=np.int8).reshape(5376, 14336)
    save_bytes(fc2.tobytes(), f"block_{bl}_ff2.i8")
    fc2_scale = read_raw(f"blocks.{bl}.mlp.fc2.weight_scale", "f32")
    save_f32(fc2_scale, f"block_{bl}_ff2.scale")

# Final layer
print("Extracting final layer...")
save_f32(read_raw("final_layer.norm.weight", "f32"), "final_layer_norm_weight.f32")
final_w = read_raw("final_layer.video_out.weight", "f32")
save_f32(final_w.reshape(96, 5376), "final_layer_video_out_weight.f32")
save_f32(read_raw("final_layer.video_out.bias", "f32"), "final_layer_video_out_bias.f32")

print(f"\nDone! Files in {out_dir}")
print(f"Total files: {len(os.listdir(out_dir))}")
