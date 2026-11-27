import sys; sys.path.insert(0, "D:/code/Wan2GP")
from safetensors.torch import load_file
sd = load_file("D:/code/Wan2GP/ckpts/MiniMax-H3-Turbo-MERGED.safetensors")
w = sd["final_layer.video_out.weight"]
print(f"dtype: {w.dtype}, shape: {w.shape}")
# Check if there's an FP16 version
for k in sd:
    if 'final_layer' in k:
        print(f"  {k}: {sd[k].dtype} {sd[k].shape}")
