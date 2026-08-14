# Check bijectivity: does z_out uniquely determine z_in?
import torch
import torch.nn.functional as F

def load_dav(path='D:/1aivoice/WuBuMM/models/MiniMax-Music3/dav.pth'):
    return torch.load(path, map_location='cpu', weights_only=True)

def flow_fwd(z, dav):
    for fidx in [0, 2, 4, 6]:
        z = torch.cat([flow_step_fwd(z[:,:32,:], dav, fidx),
                       flow_step_fwd(z[:,32:,:], dav, fidx)], dim=1)
    return z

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

dav = load_dav()

# Test: two different z_in should produce two different z_out
torch.manual_seed(42)
z1 = torch.randn(1, 64, 4)
z2 = torch.randn(1, 64, 4)
z1_out = flow_fwd(z1, dav)
z2_out = flow_fwd(z2, dav)
print(f"||z1 - z2|| = {(z1-z2).abs().mean():.4f}")
print(f"||z1_out - z2_out|| = {(z1_out-z2_out).abs().mean():.4f}")
print(f"Ratio: {(z1_out-z2_out).abs().mean() / (z1-z2).abs().mean():.4f}")

# Test: same z_in always produces same z_out (deterministic)
z3_out_1 = flow_fwd(z1, dav)
z3_out_2 = flow_fwd(z1, dav)
print(f"Deterministic: {(z3_out_1 - z3_out_2).abs().max():.8f}")

# Test: can we use least-squares to invert?
# z_out = z_in + f(z_in)
# z_out - z_in = f(z_in)
# If we approximate f(z_in) ≈ f(z_out) (first-order), then:
# z_in ≈ z_out - f(z_out)
def flow_step_func(zg, dav, fidx):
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
    return F.conv1d(h, post_w, post_b)

# First-order approximation
z_approx = z1_out.clone()
for fidx in [6, 4, 2, 0]:
    z_approx[:,:32,:] -= flow_step_func(z_approx[:,:32,:], dav, fidx)
    z_approx[:,32:,:] -= flow_step_func(z_approx[:,32:,:], dav, fidx)
err_approx = (z1 - z_approx).abs().mean()
print(f"\nFirst-order approx error: {err_approx:.6f}")
print(f"Forward delta: {(z1_out-z1).abs().mean():.4f}")
