from safetensors.torch import load_file
sd = load_file("D:/code/Wan2GP/ckpts/MiniMax-H3-Turbo-MERGED.safetensors")
final_keys = [k for k in sd.keys() if "final" in k]
print("Final layer keys:")
for k in final_keys:
    print(f"  {k}: {sd[k].shape}")
