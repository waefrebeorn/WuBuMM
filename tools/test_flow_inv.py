# Flow inverse with damping: z_in^{k+1} = alpha*(z_out - f(z_in^k)) + (1-alpha)*z_in^k
import torch
import torch.nn.functional as F

def load_dav(path='D:/1aivoice/WuBuMM/models/MiniMax-Music3/dav.pth'):
    return torch.load(path, map_location='cpu', weights_only=True)

def flow_step_fwd(z_in, dav, fi, li):
    """Single flow step forward."""
    pre = F.conv1d(z_in.unsqueeze(0), dav[f'flow_flows_{fi}_pre_weight'],
                   dav[f'flow_flows_{fi}_pre_bias']).squeeze(0)
    pre = torch.sigmoid(pre)
    h = pre
    for layer in range(4):
        tmp = F.conv1d(h.unsqueeze(0), dav[f'flow_flows_{fi}_enc_ffn_layers_{layer}_conv_1_weight'],
                      dav[f'flow_flows_{fi}_enc_ffn_layers_{layer}_conv_1_bias'], padding=2).squeeze(0)
        tmp = torch.sigmoid(tmp)
        h = F.conv1d(tmp.unsqueeze(0), dav[f'flow_flows_{fi}_enc_ffn_layers_{layer}_conv_2_weight'],
                    dav[f'flow_flows_{fi}_enc_ffn_layers_{layer}_conv_2_bias'], padding=2).squeeze(0)
        h = F.layer_norm(h, [256], dav[f'flow_flows_{fi}_enc_norm_layers_1_{layer}_gamma'],
                        dav[f'flow_flows_{fi}_enc_norm_layers_1_{layer}_beta'])
        h = F.layer_norm(h, [256], dav[f'flow_flows_{fi}_enc_norm_layers_2_{layer}_gamma'],
                        dav[f'flow_flows_{fi}_enc_norm_layers_2_{layer}_beta'])
    post = F.conv1d(h.unsqueeze(0), dav[f'flow_flows_{fi}_post_weight'],
                   dav[f'flow_flows_{fi}_post_bias']).squeeze(0)
    return z_in + post

def flow_step_inv(z_out, dav, fi, alpha=0.5, n_iter=20):
    """Single flow step inverse with damping."""
    z_in = z_out.clone()
    for _ in range(n_iter):
        f_z = flow_step_fwd(z_in, dav, fi, 0) - z_in  # f(z_in)
        z_in = alpha * (z_out - f_z) + (1 - alpha) * z_in
    return z_in

def main():
    dav = load_dav()
    
    # Create test input
    T = 2
    z_in_orig = torch.randn(32, T)
    
    # Forward
    z_out = flow_step_fwd(z_in_orig, dav, 0, 0)
    print(f"Forward: z_in range [{z_in_orig.min():.3f}, {z_in_orig.max():.3f}]")
    print(f"Forward: z_out range [{z_out.min():.3f}, {z_out.max():.3f}]")
    print(f"Forward: delta = {(z_out - z_in_orig).abs().mean():.4f}")
    
    # Inverse with different alphas
    for alpha in [0.1, 0.2, 0.3, 0.5, 0.8]:
        z_recovered = flow_step_inv(z_out, dav, 0, alpha=alpha, n_iter=30)
        err = (z_recovered - z_in_orig).abs().mean()
        residual = (flow_step_fwd(z_recovered, dav, 0, 0) - z_out).abs().mean()
        print(f"alpha={alpha:.1f}: recovery err={err:.4f}, residual={residual:.4f}")

if __name__ == "__main__":
    main()
