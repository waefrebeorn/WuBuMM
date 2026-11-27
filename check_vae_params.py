
from safetensors.torch import load_file
import torch

sd = load_file(r"D:\code\Wan2GP\ckpts\MiniMax-H3-video_vae_fp16.safetensors", device="cpu")
print(f"latents_mean: {sd['latents_mean']}")
print(f"latents_std: {sd['latents_std']}")
print(f"post_quant_conv.weight shape: {sd['post_quant_conv.weight'].shape}")
print(f"quant_conv.weight shape: {sd['quant_conv.weight'].shape}")
