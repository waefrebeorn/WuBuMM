#!/usr/bin/env python3
"""Run DiT by directly importing transformer.py, bypassing __init__.py chain."""
import sys, os
import importlib.util
import numpy as np

os.chdir("D:/code/Wan2GP")
sys.path.insert(0, "D:/code/Wan2GP")

# Patch problematic transformers imports
import types
import transformers

# Create dummy masking_utils
if not hasattr(transformers, 'masking_utils'):
    masking_utils = types.ModuleType('transformers.masking_utils')
    masking_utils.create_causal_mask = lambda *a, **kw: None
    sys.modules['transformers.masking_utils'] = masking_utils
    transformers.masking_utils = masking_utils

# Create dummy modeling_rope_utils items
if hasattr(transformers, 'modeling_rope_utils'):
    if not hasattr(transformers.modeling_rope_utils, 'dynamic_rope_update'):
        transformers.modeling_rope_utils.dynamic_rope_update = lambda *a, **kw: None
    if not hasattr(transformers.modeling_rope_utils, 'ROPE_INIT_FUNCTIONS'):
        transformers.modeling_rope_utils.ROPE_INIT_FUNCTIONS = {}

# Also patch the ideogram4 module to avoid importing qwen3_vl
ideogram4_mod = types.ModuleType('models.ideogram4')
ideogram4_qwen = types.ModuleType('models.ideogram4.qwen3_vl_transformers')
ideogram4_qwen.Qwen3VLTextModel = None
ideogram4_qwen.Qwen3VLVisionModel = None
sys.modules['models.ideogram4'] = ideogram4_mod
sys.modules['models.ideogram4.qwen3_vl_transformers'] = ideogram4_qwen

# Patch models.minimax_h3 to avoid importing handler/main/text_encoder
minimax_h3_mod = types.ModuleType('models.minimax_h3')
sys.modules['models.minimax_h3'] = minimax_h3_mod

# Also create the interrupt module
interrupt_mod = types.ModuleType('models.minimax_h3.interrupt')
class GenerationInterrupted(Exception):
    pass
interrupt_mod.GenerationInterrupted = GenerationInterrupted
sys.modules['models.minimax_h3.interrupt'] = interrupt_mod

# Create the sol_attention module
sol_attn_mod = types.ModuleType('models.minimax_h3.sol_attention')
class DummySolAttention:
    def __init__(self, *a, **kw): pass
    def use_for_layer(self, *a, **kw): return False
    def __call__(self, *a, **kw): return None
sol_attn_mod.MiniMaxH3SolAttention = DummySolAttention
sys.modules['models.minimax_h3.sol_attention'] = sol_attn_mod

# Create the packing module
packing_mod = types.ModuleType('models.minimax_h3.components.packing')
packing_mod.MINIMAX_H3_AUDIO_TAG = 0
packing_mod.MINIMAX_H3_KEYFRAME_NOISE_AUG = 0.5
packing_mod.MINIMAX_H3_TEXT_TAG = 2
packing_mod.MINIMAX_H3_VIDEO_TAG = 1
packing_mod.patchify_video_latents = lambda *a, **kw: None
packing_mod.unpatchify_video_tokens = lambda *a, **kw: None
packing_mod.build_packed_sequence = lambda *a, **kw: None
packing_mod.build_ref2va_packed_sequence = lambda *a, **kw: None
packing_mod.build_row_timesteps = lambda *a, **kw: None
packing_mod.unpack_audio_tokens = lambda *a, **kw: None
packing_mod.MiniMaxH3PreparedReference = lambda *a, **kw: None
sys.modules['models.minimax_h3.components'] = types.ModuleType('models.minimax_h3.components')
sys.modules['models.minimax_h3.components.packing'] = packing_mod

# Create the pdd module
pdd_mod = types.ModuleType('models.minimax_h3.pdd')
pdd_mod.MiniMaxH3ParallelHead = lambda *a, **kw: None
sys.modules['models.minimax_h3.pdd'] = pdd_mod

# Now load transformer.py directly
spec = importlib.util.spec_from_file_location(
    "models.minimax_h3.transformer",
    "D:/code/Wan2GP/models/minimax_h3/transformer.py",
    submodule_search_locations=[]
)
transformer_mod = importlib.util.module_from_spec(spec)
transformer_mod.__package__ = 'models.minimax_h3'

# Patch the attention module to avoid importing shared.attention
shared_mod = types.ModuleType('shared')
shared_attn = types.ModuleType('shared.attention')
def pay_attention(qkv_list, **kwargs):
    """Simple softmax attention."""
    q, k, v = qkv_list
    scale = 1.0 / (q.shape[-1] ** 0.5)
    attn = torch.einsum('bqhd,bkhd->bqhk', q, k) * scale
    attn = torch.softmax(attn, dim=-1)
    out = torch.einsum('bqhk,bkhd->bqhd', attn, v)
    return out
shared_attn.pay_attention = pay_attention
sys.modules['shared'] = shared_mod
sys.modules['shared.attention'] = shared_attn

# Patch shared.sol_attn
shared_sol = types.ModuleType('shared.sol_attn')
shared_sol.qk_rms_norm_rope_ = lambda *a, **kw: None
sys.modules['shared.sol_attn'] = shared_sol

# Now execute the transformer module
spec.loader.exec_module(transformer_mod)

print("=== Direct DiT Reference ===")

import torch
import torch.nn.functional as F
from safetensors.torch import load_file

# Load checkpoint
sd = load_file("D:/code/Wan2GP/ckpts/MiniMax-H3-Turbo-MERGED.safetensors")

device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.bfloat16
H = 5376
HEADS = 56
HDIM = 128
FD = 14336

print(f"Device: {device}, dtype: {dtype}")

DiTBlock = transformer_mod.DiTBlock
FinalLayer = transformer_mod.FinalLayer

# Build only 1 DiT block for verification
print("Loading block 0...")
block = DiTBlock(
    hidden=H, heads=HEADS, head_dim=HDIM, ffn=FD,
    time_dim=8, eps=1e-5, qk_eps=1e-5,
    dtype=dtype, device=device,
)
state_dict = {}
prefix = "blocks.0."
for k, v in sd.items():
    if k.startswith(prefix):
        state_dict[k[len(prefix):]] = v.to(dtype).to(device)
block.load_state_dict(state_dict, strict=False)
block.eval()
print(f"Block 0: loaded {len(state_dict)} keys")

# Build final layer
print("Loading final layer...")
final_layer = FinalLayer(
    hidden=H, time_dim=8, video_dim=96, audio_dim=32, eps=1e-5,
    dtype=dtype, device=device,
)
final_state = {}
for k, v in sd.items():
    if k.startswith("final_layer."):
        final_state[k[len("final_layer."):]] = v.to(dtype).to(device)
final_layer.load_state_dict(final_state, strict=False)
final_layer.eval()

# Generate input
np.random.seed(42)
latent = np.random.randn(7, 16, 28, 24).astype(np.float32)
patches_list = []
for t in range(7):
    for h in range(0, 16, 2):
        for w in range(0, 28, 2):
            patch = latent[t, h:h+2, w:w+2, :].flatten()
            patches_list.append(patch)
patches_np = np.stack(patches_list)

W_pp = sd["video_patch_proj.weight"].to(dtype).to(device)
b_pp = sd["video_patch_proj.bias"].to(dtype).to(device)
adaln_table = sd["adaln_t_table"].to(dtype).to(device)

def compute_sigmas(steps, shift=12.0):
    return [shift * (1.0 - i/steps) / (1.0 + (shift-1.0) * (1.0 - i/steps)) for i in range(steps+1)]

sigmas = compute_sigmas(1)  # Just 1 step for verification
num_steps = 1
patches = torch.from_numpy(patches_np).to(dtype).to(device)  # [784, 96]

for step in range(num_steps):
    sigma, sigma_next = sigmas[step], sigmas[step+1]
    print(f"\nStep {step+1}/{num_steps} (sigma={sigma:.4f})")
    
    x = patches.to(dtype).to(device) @ W_pp.T + b_pp
    # Remove batch dimension - Wan2GP expects [seq_len, H]
    x = x.squeeze(0)  # [784, 5376]
    print(f"  x shape: {x.shape}, range=[{x.min().item():.4f}, {x.max().item():.4f}]")
    
    t_idx = min(int((1.0 - sigma) * 1024), 1024)
    emb = F.silu(adaln_table[t_idx])
    
    segments = [(0, 784, 0)]  # (start, stop, row) - all video tokens use row 0
    
    with torch.no_grad():
        x = block([x], emb, segments, rope=None)
        x = x[0]
    
    print(f"  After block: range=[{x.min().item():.4f}, {x.max().item():.4f}]")
    
    with torch.no_grad():
        # Get final layer params
        final_norm_w = sd["final_layer.norm.weight"].to(dtype).to(device)
        final_w = sd["final_layer.video_out.weight"].to(dtype).to(device)
        final_b = sd["final_layer.video_out.bias"].to(dtype).to(device)
        adaln_final_w = sd["final_layer.adaln_proj.linear.weight"].to(dtype).to(device)
        adaln_final_b = sd["final_layer.adaln_proj.linear.bias"].to(dtype).to(device)
        
        # AdaLN for final layer
        adaln_final = adaln_final_w @ emb + adaln_final_b
        shift_final, scale_final = adaln_final[0], adaln_final[1]
        
        # Modulate
        h = F.rms_norm(x, [H], weight=final_norm_w, eps=1e-6)
        h = h * (1.0 + scale_final.unsqueeze(0)) + shift_final.unsqueeze(0)
        
        # Project to video dim
        video_vel = h @ final_w.T + final_b
    
    print(f"  Video velocity: range=[{video_vel.min().item():.4f}, {video_vel.max().item():.4f}]")
    
    step_size = sigma - sigma_next
    patches = patches + video_vel * step_size
    print(f"  Patches: range=[{patches.min().item():.4f}, {patches.max().item():.4f}]")

patches_np = patches.cpu().float().numpy()
print(f"\nFinal: shape={patches_np.shape}, range=[{patches_np.min():.4f}, {patches_np.max():.4f}]")

with open("C:/Users/eman5/WuBuMM/build/h3_ref_dit_output.bin", "wb") as f:
    header = np.array([patches_np.shape[0], patches_np.shape[1]], dtype=np.int32)
    f.write(header.tobytes())
    f.write(patches_np.tobytes())

print("Saved: h3_ref_dit_output.bin")
