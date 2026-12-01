"""Convert the official FP32 VAE shards into ComfyUI's key layout and save as one file.

Layouts verified weight-for-weight against our fp16 copy (see knowledge/wubumm/VAE_DECODER_HANDOFF_2026-12-01.md):
  qkv fusion is HEAD-INTERLEAVED, 32 heads x 64 dim  (block-major cat([q,k,v]) is wrong)
  SwiGLU projection is stored [up;gate] by ComfyUI but [gate;up] officially, so the halves swap
  ff.net.2 -> ff.w2, attn.to_out.0 -> attn.to_out
Keys ComfyUI needs but the official export omits are taken from the fp16 copy (unused by decode).
"""
import glob, sys
import torch
from safetensors.torch import load_file, save_file

HEADS, HDIM = 32, 64
sd = {}
for s in sorted(glob.glob('D:/wubummtmp/vae_fp32/diffusion_pytorch_model-*.safetensors')):
    sd.update(load_file(s))
conv = {}
for k, v in sd.items():
    if '.attn.to_q.' in k or '.attn.to_k.' in k or '.attn.to_v.' in k:
        continue
    if '.ff.net.0.proj.' in k:
        half = v.shape[0] // 2
        conv[k.replace('.ff.net.0.proj.', '.ff.w1.')] = torch.cat([v[half:], v[:half]], 0)
        continue
    conv[k.replace('.attn.to_out.0.', '.attn.to_out.').replace('.ff.net.2.', '.ff.w2.')] = v
for b in sorted({k.split('.attn.')[0] for k in sd if '.attn.to_q.weight' in k}):
    for part in ('weight', 'bias'):
        q = sd[f'{b}.attn.to_q.{part}']; kk = sd[f'{b}.attn.to_k.{part}']; vv = sd[f'{b}.attn.to_v.{part}']
        if part == 'weight':
            fused = torch.stack([q.reshape(HEADS, HDIM, -1), kk.reshape(HEADS, HDIM, -1), vv.reshape(HEADS, HDIM, -1)], 1).reshape(-1, q.shape[1])
        else:
            fused = torch.stack([q.reshape(HEADS, HDIM), kk.reshape(HEADS, HDIM), vv.reshape(HEADS, HDIM)], 1).reshape(-1)
        conv[f'{b}.attn.to_qkv.{part}'] = fused
ref = load_file('C:/AI_NVMe/models/h3/vae/minimax_h3_video_vae_fp16.safetensors')
for k in ref:
    if k not in conv:
        conv[k] = ref[k].float()
save_file({k: v.contiguous().float() for k, v in conv.items()}, 'D:/wubummtmp/vae_fp32/comfy_fp32.safetensors')
print('saved', len(conv), 'tensors')
