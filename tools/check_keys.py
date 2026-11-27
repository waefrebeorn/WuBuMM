import sys
sys.path.insert(0, "D:/code/Wan2GP")
from safetensors.torch import load_file
sd = load_file("D:/code/Wan2GP/ckpts/MiniMax-H3-video_vae_fp16.safetensors")
pq_keys = [k for k in sd if 'post_quant' in k or 'quant_conv' in k]
print('post_quant keys:', pq_keys)
decoder_keys = sorted([k for k in sd if k.startswith('decoder.')])
print('decoder keys (first 20):', decoder_keys[:20])
print('Total decoder keys:', len(decoder_keys))
