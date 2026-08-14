# tools/test_dav_dec.py - PyTorch reference for DAV decoder with flow inverse.
import torch
import torch.nn.functional as F

def load_dav(path='D:/1aivoice/WuBuMM/models/MiniMax-Music3/dav.pth'):
    return torch.load(path, map_location='cpu', weights_only=True)

def flow_step_forward(z, dav, fidx):
    """Single flow step. z: [1, 64, T]. Processes 2 groups of 32 independently."""
    pre_w = dav[f'flow.flows.{fidx}.pre.weight']    # [256, 32, 1]
    pre_b = dav[f'flow.flows.{fidx}.pre.bias']      # [256]
    post_w = dav[f'flow.flows.{fidx}.post.weight']  # [32, 256, 1]
    post_b = dav[f'flow.flows.{fidx}.post.bias']    # [32]

    # Process each group
    groups_out = []
    for g in range(2):
        zg = z[:, g*32:(g+1)*32, :]  # [1, 32, T]
        # Pre: 32 -> 256
        hg = F.conv1d(zg, pre_w, pre_b)  # [1, 256, T]
        hg = F.silu(hg)
        # 4 sub-layers
        for li in range(4):
            # FFN
            ffn1_w = dav[f'flow.flows.{fidx}.enc.ffn_layers.{li}.conv_1.weight']  # [1024, 256, 5]
            ffn1_b = dav[f'flow.flows.{fidx}.enc.ffn_layers.{li}.conv_1.bias']
            ffn2_w = dav[f'flow.flows.{fidx}.enc.ffn_layers.{li}.conv_2.weight']  # [256, 1024, 5]
            ffn2_b = dav[f'flow.flows.{fidx}.enc.ffn_layers.{li}.conv_2.bias']
            ffn_out = F.silu(F.conv1d(hg, ffn1_w, ffn1_b, padding=2))  # [1, 1024, T]
            ffn_out = F.conv1d(ffn_out, ffn2_w, ffn2_b, padding=2)  # [1, 256, T]
            hg = hg + ffn_out  # residual
            # Two norm layers
            for norm_i in [1, 2]:
                gamma = dav[f'flow.flows.{fidx}.enc.norm_layers_{norm_i}.{li}.gamma']
                beta = dav[f'flow.flows.{fidx}.enc.norm_layers_{norm_i}.{li}.beta']
                hg = gamma[None, :, None] * (hg - hg.mean(dim=-1, keepdim=True)) / (hg.std(dim=-1, keepdim=True) + 1e-5) + beta[None, :, None]
        # Post: 256 -> 32
        post_g = F.conv1d(hg, post_w, post_b)  # [1, 32, T]
        groups_out.append(zg + post_g)  # residual add
    return torch.cat(groups_out, dim=1)

def flow_forward(z, dav):
    for fidx in [0, 2, 4, 6]:
        z = flow_step_forward(z, dav, fidx)
    return z

def main():
    dav = load_dav()
    torch.manual_seed(42)
    z = torch.randn(1, 64, 2)
    z_out = flow_forward(z, dav)
    print(f"Input: shape={list(z.shape)}, range=[{z.min():.4f}, {z.max():.4f}]")
    print(f"Output: shape={list(z_out.shape)}, range=[{z_out.min():.4f}, {z_out.max():.4f}]")
    print(f"Delta: {(z_out - z).abs().mean():.6f}")

if __name__ == '__main__':
    main()
