# Flow inverse - per-step with many iterations
import torch
import torch.nn.functional as F

def load_dav(path='D:/1aivoice/WuBuMM/models/MiniMax-Music3/dav.pth'):
    return torch.load(path, map_location='cpu', weights_only=True)

def flow_step_fwd(zg, dav, fidx):
    pre_w = dav[f'flow.flows.{fidx}.pre.weight']
    pre_b = dav[f'flow.flows.{fidx}.pre.bias']
    post_w = dav[f'flow.flows.{fidx}.post.weight']
    post_b = dav[f'flow.flows.{fidx}.post.bias']
    h = F.silu(F.conv1d(zg, pre_w, pre_b))
    for li in range(4):
        ffn1_w = dav[f'flow.flows.{fidx}.enc.ffn_layers.{li}.conv_1.weight']
        ffn1_b = dav[f'flow.flows.{fidx}.enc.ffn_layers.{li}.conv_1.bias']
        ffn2_w = dav[f'flow.flows.{fidx}.enc.ffn_layers.{li}.conv_2.weight']
        ffn2_b = dav[f'flow.flows.{fidx}.enc.ffn_layers.{li}.conv_2.bias']
        h = h + F.conv1d(F.silu(F.conv1d(h, ffn1_w, ffn1_b, padding=2)), ffn2_w, ffn2_b, padding=2)
        for ni in [1, 2]:
            g = dav[f'flow.flows.{fidx}.enc.norm_layers_{ni}.{li}.gamma']
            b_n = dav[f'flow.flows.{fidx}.enc.norm_layers_{ni}.{li}.beta']
            h = g[None,:,None] * (h - h.mean(dim=-1,keepdim=True)) / (h.std(dim=-1,keepdim=True)+1e-5) + b_n[None,:,None]
    return zg + F.conv1d(h, post_w, post_b)

def flow_fwd(z, dav):
    for fidx in [0, 2, 4, 6]:
        z = torch.cat([flow_step_fwd(z[:,:32,:], dav, fidx), flow_step_fwd(z[:,32:,:], dav, fidx)], dim=1)
    return z

def flow_step_inv(zg_out, dav, fidx, n_iter=100):
    """Invert one flow step using fixed-point with optimal damping."""
    zg = zg_out.clone()
    best_err = float('inf')
    best_zg = zg.clone()
    for i in range(n_iter):
        zg_new = flow_step_fwd(zg, dav, fidx)
        err = (zg_new - zg_out).abs().mean()
        if err < best_err:
            best_err = err
            best_zg = zg.clone()
        if err < 1e-4:
            break
        # Adaptive damping: start small, increase
        alpha = min(0.5, 0.05 + i * 0.01)
        zg = zg - alpha * (zg_new - zg_out)
    return best_zg

def flow_inv(z_out, dav, n_iter=100):
    z = z_out.clone()
    for fidx in [6, 4, 2, 0]:
        z[:,:32,:] = flow_step_inv(z[:,:32,:], dav, fidx, n_iter)
        z[:,32:,:] = flow_step_inv(z[:,32:,:], dav, fidx, n_iter)
    return z

dav = load_dav()
torch.manual_seed(42)
z = torch.randn(1, 64, 4)
z_out = flow_fwd(z, dav)

z_rec = flow_inv(z_out, dav, n_iter=100)
err = (z - z_rec).abs().mean()
print(f"Inverse error (100 iter per step): {err:.6f}")
print(f"Forward delta: {(z_out-z).abs().mean():.4f}")

# Check per-step
z_step = z_out.clone()
for fidx in [6, 4, 2, 0]:
    z_before = z_step.clone()
    z_step[:,:32,:] = flow_step_inv(z_step[:,:32,:], dav, fidx, 100)
    z_step[:,32:,:] = flow_step_inv(z_step[:,32:,:], dav, fidx, 100)
    step_err = (z_step - z_before).abs().mean()
    print(f"  Step {fidx}: delta={step_err:.4f}")
