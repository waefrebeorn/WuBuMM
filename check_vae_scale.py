
import json, struct
import numpy as np

with open(r"D:\code\Wan2GP\ckpts\MiniMax-H3-video_vae_fp16.safetensors", 'rb') as f:
    json_len = struct.unpack('Q', f.read(8))[0]
    header = json.loads(f.read(json_len))
    data_offset = 8 + json_len
    
    # Load scale1 and scale2 for block 0
    for name in ["decoder.transformer_blocks.0.scale1", "decoder.transformer_blocks.0.scale2",
                 "decoder.transformer_blocks.0.norm1.weight", "decoder.transformer_blocks.0.attn.to_out.weight"]:
        info = header[name]
        shape = info['shape']
        dtype = info['dtype']
        offsets = info['data_offsets']
        start = data_offset + offsets[0]
        end = data_offset + offsets[1]
        nelems = 1
        for s in shape:
            nelems *= s
        
        if dtype == 'F16':
            raw = np.frombuffer(open(r"D:\code\Wan2GP\ckpts\MiniMax-H3-video_vae_fp16.safetensors", 'rb').read()[start:end], dtype=np.float16)
            raw = raw.astype(np.float32)
        else:
            raw = np.frombuffer(open(r"D:\code\Wan2GP\ckpts\MiniMax-H3-video_vae_fp16.safetensors", 'rb').read()[start:end], dtype=np.float32)
        
        print(f"{name}:")
        print(f"  shape={shape}, dtype={dtype}")
        print(f"  range=[{raw.min():.6f}, {raw.max():.6f}], mean={raw.mean():.6f}, std={raw.std():.6f}")
        print(f"  first 10: {raw[:10]}")
        print()
