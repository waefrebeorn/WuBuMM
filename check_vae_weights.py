
import json, struct

with open(r"D:\code\Wan2GP\ckpts\MiniMax-H3-video_vae_fp16.safetensors", 'rb') as f:
    json_len = struct.unpack('Q', f.read(8))[0]
    header = json.loads(f.read(json_len))
    
# Print all tensor names
names = sorted(header.keys())
print(f"Total tensors: {len(names)}")
for name in names[:30]:
    info = header[name]
    print(f"  {name}: shape={info.get('shape')}, dtype={info.get('dtype')}")
print("...")
for name in names[-10:]:
    info = header[name]
    print(f"  {name}: shape={info.get('shape')}, dtype={info.get('dtype')}")
