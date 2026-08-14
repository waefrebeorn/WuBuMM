# Flow inverse via Newton's method with exact Jacobian
# Each flow step: z_out = z_in + f(z_in) where f = post(FFN(pre(z_in)))
# Inverse: solve g(z_in) = z_in + f(z_in) - z_out = 0
# Newton: z_in = z_in - J_g^{-1} * g(z_in) where J_g = I + J_f

import torch
import torch.nn.functional as F
import numpy as np

MODEL_DIR = r"D:/1aivoice/WuBuMM/models/MiniMax-Music3"
DAV_PATH = MODEL_DIR + "/dav.pth"

def load_dav():
    return torch.load(DAV_PATH, map_location="cpu", weights_only=True)

def flow_step_forward(z_in, dav, fi, compute_jac=False):
    """Single flow step forward. z_in: [32, T]"""
    pre = torch.sigmoid(F.conv1d(z_in.unsqueeze(0), 
        dav[f'flow.flows.{fi*2}.pre.weight'], dav[f'flow.flows.{fi*2}.pre.bias']).squeeze(0))
    h = pre
    for li in range(4):
        # Attention (simplified - just FFN for now)
        tmp = torch.sigmoid(F.conv1d(h.unsqueeze(0),
            dav[f'flow.flows.{fi*2}.enc.ffn_layers.{li}.conv_1.weight'],
            dav[f'flow.flows.{fi*2}.enc.ffn_layers.{li}.conv_1.bias'], padding=2).squeeze(0))
        h = F.conv1d(tmp.unsqueeze(0),
            dav[f'flow.flows.{fi*2}.enc.ffn_layers.{li}.conv_2.weight'],
            dav[f'flow.flows.{fi*2}.enc.ffn_layers.{li}.conv_2.bias'], padding=2).squeeze(0)
        h = F.layer_norm(h.T, [256],
            dav[f'flow.flows.{fi*2}.enc.norm_layers_1.{li}.gamma'],
            dav[f'flow.flows.{fi*2}.enc.norm_layers_1.{li}.beta']).T
        h = F.layer_norm(h.T, [256],
            dav[f'flow.flows.{fi*2}.enc.norm_layers_2.{li}.gamma'],
            dav[f'flow.flows.{fi*2}.enc.norm_layers_2.{li}.beta']).T
    post = F.conv1d(h.unsqueeze(0), dav[f'flow.flows.{fi*2}.post.weight'],
        dav[f'flow.flows.{fi*2}.post.bias']).squeeze(0)
    return z_in + post

def flow_step_inverse_newton(z_out, dav, fi, n_iter=20, lr=1.0):
    """Invert a single flow step using Newton's method."""
    z_in = z_out.clone()
    T = z_out.shape[1]
    
    for it in range(n_iter):
        # Compute g(z_in) = z_in + f(z_in) - z_out
        z_in.requires_grad_(True)
        z_forward = flow_step_forward(z_in, dav, fi)
        g = z_forward - z_out  # [32, T]
        
        # Compute Jacobian J_g = I + J_f for each time step
        # J_g[:, :, i, :] = d(g[:, t]) / d(z_in[:, i])
        # Since the flow is temporal (1D conv), each output time step
        # depends on a local window of input time steps.
        
        # For simplicity, compute full Jacobian
        d = 32 * T
        J = torch.zeros(d, d)
        for i in range(d):
            if z_in.grad is not None:
                z_in.grad.zero_()
            g.flatten()[i].backward(retain_graph=True)
            J[i] = z_in.grad.flatten().clone()
        
        # Newton update: z_in = z_in - J^{-1} * g
        g_flat = g.flatten()
        delta = torch.linalg.solve(J, g_flat)
        z_in = (z_in.flatten() - lr * delta).reshape(32, T)
        z_in = z_in.detach()
        
        err = g.abs().max().item()
        if it % 5 == 0:
            print(f"  iter {it}: err={err:.6f}")
        if err < 1e-6:
            break
    
    return z_in

def main():
    dav = load_dav()
    
    # Test: forward then inverse
    T = 2
    z_orig = torch.randn(32, T)
    
    # Forward
    z_out = flow_step_forward(z_orig, dav, 0)
    print(f"Forward: z_orig range=[{z_orig.min():.4f}, {z_orig.max():.4f}]")
    print(f"Forward: z_out range=[{z_out.min():.4f}, {z_out.max():.4f}]")
    
    # Inverse
    z_recovered = flow_step_inverse_newton(z_out, dav, 0, n_iter=10)
    err = (z_recovered - z_orig).abs().max()
    print(f"Inverse: recovery err={err:.6f}")
    
    # Verify: forward(recovered) should equal z_out
    z_check = flow_step_forward(z_recovered, dav, 0)
    check_err = (z_check - z_out).abs().max()
    print(f"Verify: forward(recovered) err={check_err:.6f}")

if __name__ == "__main__":
    main()
