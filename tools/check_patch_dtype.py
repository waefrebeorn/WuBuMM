import sys
sys.path.insert(0, "D:/code/Wan2GP")
from safetensors.torch import load_file
sd = load_file("D:/code/Wan2GP/ckpts/MiniMax-H3-Turbo-MERGED.safetensors")
print(f"video_patch_proj.weight: {sd['video_patch_proj.weight'].dtype}")
print(f"video_patch_proj.bias: {sd['video_patch_proj.bias'].dtype}")
