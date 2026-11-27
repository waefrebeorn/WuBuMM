import sys, os
os.chdir("D:/code/Wan2GP")
sys.path.insert(0, "D:/code/Wan2GP")

import numpy as np
import torch
from safetensors.torch import load_file

# Load the same latent
with open("C:/Users/eman5/WuBuMM/build/h3_dit_fp32_test.bin","rb") as f:
    dims = np.frombuffer(f.read(8), dtype=np.int32)
    latent = np.frombuffer(f.read(), dtype=np.float32).reshape(dims[0], dims[1])

# Load VAE
sd = load_file("D:/code/Wan2GP/ckpts/MiniMax-H3-video_vae_fp16.safetensors")

# Import decoder
import math
import torch.nn as nn
import torch.nn.functional as F

class RotaryEmbeddingND(nn.Module):
    def __init__(self, dim, rotary_base=100.0, n_dim=3):
        super().__init__()
        self.n_dim = n_dim
        self.angle_scale = 2.0 * math.pi
        inv_freq = 1 / rotary_base ** torch.arange(0, 1, 2 * n_dim / dim, dtype=torch.float32)
        self.register_buffer("inv_freq", inv_freq, persistent=False)
    def forward(self, img_ids):
        angles = self.angle_scale * img_ids[:, :, :, None].float() * self.inv_freq[None, None, None, :]
        angles = angles.flatten(2, 3)
        c, s = torch.cos(angles), torch.sin(angles)
        table = torch.stack([c, -s, s, c], dim=-1).reshape(*angles.shape[:2], 1, angles.shape[-1], 2, 2)
        return table.to(img_ids.dtype)

def create_token_ids(patch_dims, device, dtype):
    coords_list = []
    for dim_size in patch_dims:
        coords = torch.arange(0.5, dim_size, dtype=dtype, device=device)
        coords = coords / dim_size
        coords = 2.0 * coords - 1.0
        coords_list.append(coords)
    coords = torch.stack(torch.meshgrid(*coords_list, indexing="ij"), dim=-1)
    return coords.flatten(0, len(patch_dims) - 1).unsqueeze(0)

def apply_rope_split_half(q, k, rope_emb):
    rot = rope_emb.shape[-3] * 2
    q_rot = q[..., :rot]
    k_rot = k[..., :rot]
    q_shape = q_rot.shape
    k_shape = k_rot.shape
    q_pairs = q_rot.reshape(*q_shape[:-1], rot // 2, 2)
    k_pairs = k_rot.reshape(*k_shape[:-1], rot // 2, 2)
    q_pairs = q_pairs.unsqueeze(-2)
    k_pairs = k_pairs.unsqueeze(-2)
    q_rotated = torch.matmul(q_pairs, rope_emb).squeeze(-2)
    k_rotated = torch.matmul(k_pairs, rope_emb).squeeze(-2)
    q_out = q.clone()
    k_out = k.clone()
    q_out[..., :rot] = q_rotated.reshape(q_shape)
    k_out[..., :rot] = k_rotated.reshape(k_shape)
    return q_out, k_out

class FeedForward(nn.Module):
    def __init__(self, dim, mult=4, bias=True):
        super().__init__()
        inner_dim = dim * mult
        self.w1 = nn.Linear(dim, inner_dim * 2, bias=bias)
        self.w2 = nn.Linear(inner_dim, dim, bias=bias)
    def forward(self, x):
        gate, x = self.w1(x).chunk(2, dim=-1)
        return self.w2(F.silu(gate).mul_(x))

class Attention(nn.Module):
    def __init__(self, heads, dim_head, bias=True, eps=1e-5):
        super().__init__()
        self.dim_head = dim_head
        self.heads = heads
        inner_dim = dim_head * heads
        self.norm_q = nn.RMSNorm(dim_head, eps=eps, elementwise_affine=False)
        self.norm_k = nn.RMSNorm(dim_head, eps=eps, elementwise_affine=False)
        self.to_qkv = nn.Linear(inner_dim, inner_dim * 3, bias=bias)
        self.to_out = nn.Linear(inner_dim, inner_dim, bias=bias)
    def forward(self, x, rotary_pos_emb=None):
        batch_size, seq_len, _ = x.shape
        qkv = self.to_qkv(x)
        qkv = qkv.view(batch_size, seq_len, -1, 3 * self.dim_head)
        query, key, value = torch.chunk(qkv, 3, dim=-1)
        query = self.norm_q(query.float()).to(query.dtype)
        key = self.norm_k(key.float()).to(key.dtype)
        if rotary_pos_emb is not None:
            rot = rotary_pos_emb.shape[-3] * 2
            query[..., :rot], key[..., :rot] = apply_rope_split_half(
                query[..., :rot], key[..., :rot], rotary_pos_emb)
        query = query.transpose(1, 2)
        key = key.transpose(1, 2)
        value = value.transpose(1, 2)
        scale = 1.0 / math.sqrt(self.dim_head)
        attn_weights = torch.matmul(query, key.transpose(-2, -1)) * scale
        attn_weights = F.softmax(attn_weights, dim=-1)
        out = torch.matmul(attn_weights, value)
        out = out.transpose(1, 2).contiguous().view(batch_size, seq_len, -1)
        return self.to_out(out)

class TransformerBlock(nn.Module):
    def __init__(self, heads, dim_head, bias=True, eps=1e-5):
        super().__init__()
        dim = heads * dim_head
        self.norm1 = nn.RMSNorm(dim, elementwise_affine=True, eps=eps)
        self.attn = Attention(heads=heads, dim_head=dim_head, bias=bias, eps=eps)
        self.scale1 = nn.Parameter(torch.zeros(dim))
        self.norm2 = nn.RMSNorm(dim, elementwise_affine=True, eps=eps)
        self.ff = FeedForward(dim=dim, bias=bias)
        self.scale2 = nn.Parameter(torch.zeros(dim))
    def forward(self, x, rotary_pos_emb=None):
        branch = self.attn(self.norm1(x.to(self.norm1.weight.dtype)).to(x.dtype), rotary_pos_emb)
        x = x.addcmul_(branch, self.scale1.to(x.dtype))
        branch = self.ff(self.norm2(x.to(self.norm2.weight.dtype)).to(x.dtype))
        return x.addcmul_(branch, self.scale2.to(x.dtype))

class ViT3DDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        dim = 2048
        self.patch_size = 16
        self.patch_size_t = 4
        self.out_channels = 3
        self.num_register_tokens = 4
        self.pos_embed = RotaryEmbeddingND(int(64 * 0.75), 100.0, n_dim=3)
        self.x_embedder = nn.Linear(24, dim)
        self.post_quant_conv_w = nn.Parameter(torch.empty(24, 24))
        self.post_quant_conv_b = nn.Parameter(torch.empty(24))
        self.register_tokens = nn.Parameter(torch.empty(1, 4, dim))
        self.mask_token = nn.Parameter(torch.empty(1, 1, dim))
        self.transformer_blocks = nn.ModuleList(
            [TransformerBlock(heads=32, dim_head=64, bias=True, eps=1e-5) for _ in range(36)]
        )
        self.norm_out = nn.LayerNorm(dim, elementwise_affine=True, eps=1e-5)
        self.proj_out = nn.Linear(dim, 3 * 4 * 16 * 16)
    def forward(self, x):
        B, C, latent_T, latent_H, latent_W = x.shape
        # post_quant_conv
        z = torch.zeros(B, C, latent_T, latent_H, latent_W, device=x.device, dtype=x.dtype)
        for c_out in range(24):
            for c_in in range(24):
                z[:, c_out] += x[:, c_in] * self.post_quant_conv_w[c_out, c_in]
            z[:, c_out] += self.post_quant_conv_b[c_out]
        h = self.x_embedder(z.flatten(2).transpose(1, 2))
        num_patches = h.shape[1]
        num_suffix = 1 + self.num_register_tokens
        h = torch.cat([h, self.register_tokens.expand(B, -1, -1), torch.zeros_like(h[:, 0:1, :])], dim=1)
        img_ids = create_token_ids((latent_T, latent_H, latent_W), x.device, x.dtype).expand(B, -1, -1)
        suffix_ids = torch.zeros((B, num_suffix, 3), device=x.device, dtype=img_ids.dtype)
        img_ids = torch.cat([img_ids, suffix_ids], dim=1)
        rotary_pos_emb = self.pos_embed(img_ids)
        for block in self.transformer_blocks:
            h = block(h, rotary_pos_emb)
        output = self.proj_out(self.norm_out(h))
        output = output[:, :num_patches, :]
        output = output.view(B, latent_T, latent_H, latent_W, self.out_channels, self.patch_size_t, self.patch_size, self.patch_size)
        output = output.permute(0, 4, 1, 5, 2, 6, 3, 7).contiguous()
        output = output.reshape(B, self.out_channels, latent_T * self.patch_size_t, latent_H * self.patch_size, latent_W * self.patch_size)
        return output

model = ViT3DDecoder()
state_dict = {}
for k, v in sd.items():
    if k.startswith("decoder."):
        state_dict[k[len("decoder."):]] = v
    elif k == "post_quant_conv.weight":
        state_dict["post_quant_conv_w"] = v.squeeze(-1).squeeze(-1).squeeze(-1)
    elif k == "post_quant_conv.bias":
        state_dict["post_quant_conv_b"] = v
model.load_state_dict(state_dict, strict=False)
model.eval()

# Prepare input
latent_t = torch.from_numpy(latent.copy()).reshape(1, 7, 16, 28, 24).permute(0, 4, 1, 2, 3).float()

with torch.no_grad():
    output = model(latent_t)

out_np = output.numpy()[0]  # [3, 28, 256, 448]
C, Tpt, Hph, Wpw = out_np.shape
T,pt,H,ph,W,pw = 7,4,16,16,28,16
patches = out_np.reshape(C, T, pt, H, ph, W, pw).transpose(1, 3, 5, 0, 2, 4, 6)

# Check seams
seams_h = []
for t in range(T):
    for h in range(H):
        for w in range(W-1):
            edge_r = patches[t,h,w,:,:,:,pw-1]
            edge_l = patches[t,h,w+1,:,:,:,0]
            seams_h.append(np.abs(edge_r - edge_l).mean())

seams_v = []
for t in range(T):
    for h in range(H-1):
        for w in range(W):
            edge_b = patches[t,h,w,:,:,ph-1,:]
            edge_t = patches[t,h+1,w,:,:,0,:]
            seams_v.append(np.abs(edge_b - edge_t).mean())

interior = []
for t in range(2):
    for h in range(H):
        for w in range(W):
            patch = patches[t,h,w]
            for c in range(C):
                interior.append(np.abs(patch[c,:,:,:-1] - patch[c,:,:,1:]).mean())

print(f"Wan2GP VAE (with post_quant_conv):")
print(f"  Seams H: {np.mean(seams_h):.4f}")
print(f"  Seams V: {np.mean(seams_v):.4f}")
print(f"  Interior: {np.mean(interior):.4f}")
print(f"  Ratio H: {np.mean(seams_h)/np.mean(interior):.2f}x")
print(f"  Ratio V: {np.mean(seams_v)/np.mean(interior):.2f}x")

# Save for comparison
np.save("C:/Users/eman5/WuBuMM/build/wan2gp_vae_output2.npy", out_np)
