#!/usr/bin/env python3
"""Flow forward with attention layers."""
import torch
import torch.nn.functional as F

dav = torch.load('D:/1aivoice/WuBuMM/models/MiniMax-Music3/dav.pth', map_location='cpu', weights_only=True)

def flow_step_forward(z_in, dav, fi):
    """Single flow step with attention+FFN."""
    pre = torch.sigmoid(F.conv1d(z_in.unsqueeze(0), 
        dav[f'flow.flows.{fi*2}.pre.weight'], dav[f'flow.flows.{fi*2}.pre.bias']).squeeze(0))
    h = pre  # [256, T]
    
    for li in range(4):
        # Attention sub-layer
        q = F.conv1d(h.unsqueeze(0), dav[f'flow.flows.{fi*2}.enc.attn_layers.{li}.conv_q.weight'],
                    dav[f'flow.flows.{fi*2}.enc.attn_layers.{li}.conv_q.bias']).squeeze(0)
        k = F.conv1d(h.unsqueeze(0), dav[f'flow.flows.{fi*2}.enc.attn_layers.{li}.conv_k.weight'],
                    dav[f'flow.flows.{fi*2}.enc.attn_layers.{li}.conv_k.bias']).squeeze(0)
        v = F.conv1d(h.unsqueeze(0), dav[f'flow.flows.{fi*2}.enc.attn_layers.{li}.conv_v.weight'],
                    dav[f'flow.flows.{fi*2}.enc.attn_layers.{li}.conv_v.bias']).squeeze(0)
        
        # Relative attention with window size 9
        T = h.shape[1]
        half_d = 128
        ws = 4  # window: +-4
        
        # Compute attention scores
        # q, k: [256, T] -> split into 2 halves of 128
        q1, q2 = q[:half_d], q[half_d:]
        k1, k2 = k[:half_d], k[half_d:]
        
        rel_k = dav[f'flow.flows.{fi*2}.enc.attn_layers.{li}.emb_rel_k'].squeeze(0)  # [9, 128]
        rel_v = dav[f'flow.flows.{fi*2}.enc.attn_layers.{li}.emb_rel_v'].squeeze(0)  # [9, 128]
        
        attn_out = torch.zeros_like(h)
        
        for t in range(T):
            t_min = max(0, t - ws)
            t_max = min(T - 1, t + ws)
            nj = t_max - t_min + 1
            
            # Scores: q[t] . k[j] + q1[t] . rel_k[j-t]
            scores = torch.zeros(nj)
            for j_idx, j in enumerate(range(t_min, t_max + 1)):
                rel_idx = j - t + ws  # 0..8
                # First half: q1 . k1 + q1 . rel_k
                scores[j_idx] = (q1[:, t] * k1[:, j]).sum() + (q1[:, t] * rel_k[rel_idx]).sum()
                # Second half: q2 . k2
                scores[j_idx] += (q2[:, t] * k2[:, j]).sum()
            
            # Softmax
            scores = F.softmax(scores, dim=0)
            
            # Weighted sum of values
            for j_idx, j in enumerate(range(t_min, t_max + 1)):
                rel_idx = j - t + ws
                # v[j] has 256 channels, rel_v has 128 (first half only)
                val = v[:, j].clone()
                val[:half_d] += rel_v[rel_idx]
                attn_out[:, t] += scores[j_idx] * val
        
        # Output projection
        h = h + F.conv1d(attn_out.unsqueeze(0), 
                        dav[f'flow.flows.{fi*2}.enc.attn_layers.{li}.conv_o.weight'],
                        dav[f'flow.flows.{fi*2}.enc.attn_layers.{li}.conv_o.bias']).squeeze(0)
        
        # FFN sub-layer
        tmp = torch.sigmoid(F.conv1d(h.unsqueeze(0),
            dav[f'flow.flows.{fi*2}.enc.ffn_layers.{li}.conv_1.weight'],
            dav[f'flow.flows.{fi*2}.enc.ffn_layers.{li}.conv_1.bias'], padding=2).squeeze(0))
        h = F.conv1d(tmp.unsqueeze(0),
            dav[f'flow.flows.{fi*2}.enc.ffn_layers.{li}.conv_2.weight'],
            dav[f'flow.flows.{fi*2}.enc.ffn_layers.{li}.conv_2.bias'], padding=2).squeeze(0)
        
        # LayerNorm
        h = F.layer_norm(h.T, [256],
            dav[f'flow.flows.{fi*2}.enc.norm_layers_1.{li}.gamma'],
            dav[f'flow.flows.{fi*2}.enc.norm_layers_1.{li}.beta']).T
        h = F.layer_norm(h.T, [256],
            dav[f'flow.flows.{fi*2}.enc.norm_layers_2.{li}.gamma'],
            dav[f'flow.flows.{fi*2}.enc.norm_layers_2.{li}.beta']).T
    
    post = F.conv1d(h.unsqueeze(0), dav[f'flow.flows.{fi*2}.post.weight'],
        dav[f'flow.flows.{fi*2}.post.bias']).squeeze(0)
    return z_in + post

# Test
torch.manual_seed(42)
z = torch.randn(32, 2)
z_out = flow_step_forward(z, dav, 0)
print(f'Forward: z range=[{z.min():.4f}, {z.max():.4f}], z_out range=[{z_out.min():.4f}, {z_out.max():.4f}]')
