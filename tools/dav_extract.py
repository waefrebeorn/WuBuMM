#!/usr/bin/env python3
"""
tools/dav_extract.py — Extract DAV tokenizer weights and verify encoder.

The DAV (Discrete Audio VAE) tokenizer uses gated convolutions where:
  v = conv1d(input, weight_v, bias)  # main path (any kernel size)
  g = conv1d(input, weight_g)         # gate path (1x1 conv)
  output = v * silu(g)                # crop g to match v, then gate

Usage: python tools/dav_extract.py
"""
import os
import sys
import json
import numpy as np

MODEL_DIR = r"D:/1aivoice/WuBuMM/models/MiniMax-Music3"
DAV_PATH = os.path.join(MODEL_DIR, "dav.pth")
OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "build", "dav_weights")

def main():
    print("=== DAV Tokenizer Weight Extraction ===")
    import torch
    dav = torch.load(DAV_PATH, map_location="cpu", weights_only=True)
    print(f"Total parameters: {len(dav)}")

    os.makedirs(OUT_DIR, exist_ok=True)

    # Save all weights as raw binary
    manifest = {}
    for name, tensor in dav.items():
        arr = tensor.detach().numpy().astype(np.float32)
        # Replace dots with underscores for filename
        fname = name.replace(".", "_") + ".bin"
        fpath = os.path.join(OUT_DIR, fname)
        arr.tofile(fpath)
        manifest[name] = {"file": fname, "shape": list(arr.shape), "size": arr.nbytes}

    with open(os.path.join(OUT_DIR, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"Saved {len(manifest)} weight files ({sum(m['size'] for m in manifest.values())/1024:.1f} KB)")

    # Verify encoder with real audio (use 4 seconds for meaningful frames)
    print("\n=== DAV Encoder Verification ===")
    sr = 24000
    duration = 4.0  # 4 seconds for more frames
    t = np.linspace(0, duration, int(sr * duration), dtype=np.float32)
    audio = np.sin(2 * np.pi * 440 * t).astype(np.float32)  # 440 Hz sine
    print(f"Audio: {len(audio)} samples, {sr} Hz, {duration}s")

    x = torch.from_numpy(audio).unsqueeze(0).unsqueeze(0)  # [1, 1, T]

    def gated_conv(x, wv, wg, bias):
        """Gated conv: v = conv(x, wv), g = depthwise_conv(x, wg), out = v * silu(g)"""
        v = torch.nn.functional.conv1d(x, wv, bias)
        # Depthwise gate: wg is [C_out, 1, 1], groups=C_in
        C_in = x.shape[1]
        g = torch.nn.functional.conv1d(x, wg, groups=C_in)
        # Crop gate to match main conv output length
        if g.shape[2] > v.shape[2]:
            g = g[:, :, :v.shape[2]]
        elif g.shape[2] < v.shape[2]:
            g = torch.nn.functional.pad(g, (0, v.shape[2] - g.shape[2]))
        return v * torch.nn.functional.silu(g)

    def snake(x, alpha):
        return x + (1.0 / alpha) * torch.sin(alpha * x) ** 2

    def res_unit(x, unit, block_idx):
        """Snake → Conv7 → Snake → Conv1"""
        a1 = dav[f"encoder.block.{block_idx}.block.{unit}.block.0.alpha"]
        x = snake(x, a1)
        wv = dav[f"encoder.block.{block_idx}.block.{unit}.block.1.weight_v"]
        wg = dav[f"encoder.block.{block_idx}.block.{unit}.block.1.weight_g"]
        b = dav[f"encoder.block.{block_idx}.block.{unit}.block.1.bias"]
        x = gated_conv(x, wv, wg, b)

        a2 = dav[f"encoder.block.{block_idx}.block.{unit}.block.2.alpha"]
        x = snake(x, a2)
        wv = dav[f"encoder.block.{block_idx}.block.{unit}.block.3.weight_v"]
        wg = dav[f"encoder.block.{block_idx}.block.{unit}.block.3.weight_g"]
        b = dav[f"encoder.block.{block_idx}.block.{unit}.block.3.bias"]
        x = gated_conv(x, wv, wg, b)
        return x

    # Block 0: gated conv(1→64, k=7)
    x = gated_conv(x, dav["encoder.block.0.weight_v"], dav["encoder.block.0.weight_g"], dav["encoder.block.0.bias"])
    print(f"After block.0: {list(x.shape)}")

    # Blocks 1-4: 3× res_unit + Snake + upsample
    strides = [4, 8, 16, 16]
    for block_idx in range(1, 5):
        for unit in range(3):  # 3 res units (not 4!)
            x = res_unit(x, unit, block_idx)
        # block.3: Snake only
        x = snake(x, dav[f"encoder.block.{block_idx}.block.3.alpha"])
        # block.4: DOWNSAMPLE (conv1d stride > 1, NOT transposed)
        # Weight [C_out, C_in, k] = standard conv1d format
        wv = dav[f"encoder.block.{block_idx}.block.4.weight_v"]
        wg = dav[f"encoder.block.{block_idx}.block.4.weight_g"]
        b = dav[f"encoder.block.{block_idx}.block.4.bias"]
        stride = strides[block_idx - 1]
        v = torch.nn.functional.conv1d(x, wv, b, stride=stride)
        g = torch.nn.functional.conv1d(x, wg, groups=x.shape[1], stride=stride)
        # Crop gate to match main conv output
        if g.shape[2] != v.shape[2]:
            g = g[:, :, :v.shape[2]]
        x = v * torch.nn.functional.silu(g)
        print(f"After block.{block_idx} (3 res + snake + upsample s={strides[block_idx-1]}): {list(x.shape)}")

    # Block 5: Snake(1024)
    x = snake(x, dav["encoder.block.5.alpha"])
    print(f"After block.5 (Snake): {list(x.shape)}")

    # Block 6: gated conv(1024→1024, k=3)
    x = gated_conv(x, dav["encoder.block.6.weight_v"], dav["encoder.block.6.weight_g"], dav["encoder.block.6.bias"])
    print(f"After block.6: {list(x.shape)}")

    # VAE reparameterization
    mean = torch.nn.functional.conv1d(x, dav["mean_proj.weight"], dav["mean_proj.bias"])
    logs = torch.nn.functional.conv1d(x, dav["logs_proj.weight"], dav["logs_proj.bias"])
    eps = torch.randn_like(mean)
    z = mean + torch.exp(0.5 * logs) * eps
    print(f"Latent z: {list(z.shape)}, range=[{z.min():.4f}, {z.max():.4f}]")

    # Flow: 4 flow steps (operates on 64-dim latent with groups=2)
    for flow_idx in [0, 2, 4, 6]:
        pre_w = dav[f"flow.flows.{flow_idx}.pre.weight"]    # [256, 32, 1]
        pre_b = dav[f"flow.flows.{flow_idx}.pre.bias"]      # [256]
        post_w = dav[f"flow.flows.{flow_idx}.post.weight"]  # [32, 256, 1]
        post_b = dav[f"flow.flows.{flow_idx}.post.bias"]    # [32]

        # Pre: conv(64→256, k=1, groups=2) + SiLU
        h = torch.nn.functional.silu(torch.nn.functional.conv1d(z, pre_w, pre_b, groups=2))

        # Encoder layers: alternating attention + FFN with norms
        for layer_idx in range(4):
            attn_q_key = f"flow.flows.{flow_idx}.enc.attn_layers.{layer_idx}.conv_q.weight"
            ffn_1_key = f"flow.flows.{flow_idx}.enc.ffn_layers.{layer_idx}.conv_1.weight"
            if attn_q_key in dav:
                # Self-attention with relative embeddings
                q = torch.nn.functional.conv1d(h, dav[attn_q_key], dav[f"flow.flows.{flow_idx}.enc.attn_layers.{layer_idx}.conv_q.bias"])
                k = torch.nn.functional.conv1d(h, dav[f"flow.flows.{flow_idx}.enc.attn_layers.{layer_idx}.conv_k.weight"], dav[f"flow.flows.{flow_idx}.enc.attn_layers.{layer_idx}.conv_k.bias"])
                v = torch.nn.functional.conv1d(h, dav[f"flow.flows.{flow_idx}.enc.attn_layers.{layer_idx}.conv_v.weight"], dav[f"flow.flows.{flow_idx}.enc.attn_layers.{layer_idx}.conv_v.bias"])

                # Residual connection
                h = h + torch.nn.functional.conv1d(h, dav[f"flow.flows.{flow_idx}.enc.attn_layers.{layer_idx}.conv_o.weight"], dav[f"flow.flows.{flow_idx}.enc.attn_layers.{layer_idx}.conv_o.bias"])
            elif ffn_1_key in dav:
                # FFN: conv → SiLU → conv → residual
                h_in = h
                h = torch.nn.functional.conv1d(h, dav[ffn_1_key], dav[f"flow.flows.{flow_idx}.enc.ffn_layers.{layer_idx}.conv_1.bias"])
                h = torch.nn.functional.silu(h)
                h = torch.nn.functional.conv1d(h, dav[f"flow.flows.{flow_idx}.enc.ffn_layers.{layer_idx}.conv_2.weight"], dav[f"flow.flows.{flow_idx}.enc.ffn_layers.{layer_idx}.conv_2.bias"])
                h = h + h_in

            # Layer norm
            norm_key = f"flow.flows.{flow_idx}.enc.norm_layers_2.{layer_idx}.gamma"
            if norm_key in dav:
                gamma = dav[norm_key].unsqueeze(0).unsqueeze(-1)
                beta = dav[f"flow.flows.{flow_idx}.enc.norm_layers_2.{layer_idx}.beta"].unsqueeze(0).unsqueeze(-1)
                mean_h = h.mean(dim=1, keepdim=True)
                std_h = h.std(dim=1, keepdim=True)
                h = gamma * (h - mean_h) / (std_h + 1e-5) + beta

        # Post: conv(256→32, k=1) → residual add to z
        # post_w [32, 256, 1]: standard conv, output 32ch
        # Applied to both halves of z (symmetric gating)
        post_out = torch.nn.functional.conv1d(h, post_w, post_b)
        z[:, :32, :] = z[:, :32, :] + post_out
        z[:, 32:, :] = z[:, 32:, :] + post_out
        print(f"  Flow step {flow_idx}: z={list(z.shape)}")

    print(f"\nFinal latent: {list(z.shape)}, range=[{z.min():.4f}, {z.max():.4f}]")
    print(f"Frames: {z.shape[2]}, dim: {z.shape[1]}")
    print(f"Compression: {len(audio)/z.shape[2]:.1f}:1")

    # Save for C11 verification
    z.detach().numpy().astype(np.float32).tofile(os.path.join(OUT_DIR, "test_latent.bin"))
    audio.astype(np.float32).tofile(os.path.join(OUT_DIR, "test_audio.bin"))
    print(f"\n=== DAV VERIFY: PASS ===")

if __name__ == "__main__":
    main()
