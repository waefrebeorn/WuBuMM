#!/usr/bin/env python3
"""Reference oracle for ONE H3 DiT block (vendor MiniMaxH3DiTBlock + comfy_kitchen).

Feeds the engine's own block-0 input dump through the released ComfyUI runtime and
compares against the engine's block-0 output, so a mismatch localizes to the
block math (AdaLN order, attention, RoPE layout, FFN) rather than conditioning.

Usage:
  dit_block_ref.py <dit.safetensors> <block_in.bin> <cos_sin.bin> <engine_out.bin>
                   [--block 0] [--t 0] [--n-text 100] [--n-audio 84] [--dtype fp16]
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
from safetensors import safe_open

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "reference", "ComfyUI-RH-MiniMax-H3",
                                 "minimax_h3_nodes", "vendor"))
sys.path.insert(0, os.path.join(REPO, "reference", "ComfyUI-RH-MiniMax-H3"))

from minimax_h3_nodes.runtime.dit._impl import (  # noqa: E402
    MiniMaxH3DiTBlock, MiniMaxH3DiTConfig)

GROUP = 256
Q_LAYERS = ("attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2")


def dequant(name, f, device, dtype):
    q = f.get_tensor(name + ".weight").to(device)
    scale = f.get_tensor(name + ".weight_scale").to(device).reshape(-1).float()
    if device.type == "cuda":
        from comfy_kitchen.backends.cuda import dequantize_int8_convrot_weight
        w = dequantize_int8_convrot_weight(q, scale, GROUP)
    else:
        h4 = torch.tensor([[1, 1, 1, -1], [1, 1, -1, 1],
                           [1, -1, 1, 1], [-1, 1, 1, 1]], dtype=torch.float32)
        h = h4
        for _ in range(3):
            h = torch.kron(h, h4)
        h = (h / 16.0).to(q.device)
        w = (q.float() * scale[:, None]).reshape(q.shape[0], q.shape[1] // GROUP, GROUP)
        w = torch.matmul(w, h.t()).reshape(q.shape)
    return w.to(dtype)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dit")
    ap.add_argument("block_in")
    ap.add_argument("cos_sin")
    ap.add_argument("engine_out")
    ap.add_argument("--block", type=int, default=0)
    ap.add_argument("--t", type=float, default=0.0, help="AdaLN curve timestep (1-sigma)")
    ap.add_argument("--n-text", type=int, default=100)
    ap.add_argument("--n-audio", type=int, default=84)
    ap.add_argument("--dtype", default="fp16", choices=["fp16", "fp32"])
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dt = torch.float16 if (args.dtype == "fp16" and dev.type == "cuda") else torch.float32

    cfg = MiniMaxH3DiTConfig(adaln_curve_grid=1025, time_embed_dim=8)
    print("config: H=%d IH=%d FD=%d heads=%d hd=%d curve=%s" % (
        cfg.hidden_size, cfg.num_attention_heads * cfg.attention_head_dim,
        cfg.ffn_hidden_size, cfg.num_attention_heads, cfg.attention_head_dim,
        cfg.use_adaln_curves))

    hidden = np.fromfile(args.block_in, dtype=np.float32)
    N = hidden.size // cfg.hidden_size
    hidden = torch.from_numpy(hidden.reshape(N, cfg.hidden_size)).to(dev, dt)
    cs = np.fromfile(args.cos_sin, dtype=np.float32).reshape(N, 96)
    print("block input [%d, %d]; cos/sin [%d, 96]" % (N, cfg.hidden_size, N))

    f = safe_open(args.dit, framework="pt")
    pre = "blocks.%d" % args.block

    with torch.device("meta"):
        blk = MiniMaxH3DiTBlock(cfg, dtype=dt, device=None, attention_backend="sdpa",
                                attention_function=None, operations=None)
    blk = blk.to_empty(device=dev)

    def put(mod, name, tensor, param=True):
        t = tensor.to(dev, dt)
        if param:
            mod.weight = torch.nn.Parameter(t, requires_grad=False)

    # norms / qk norms (BF16 in checkpoint)
    for nm in ("norm1", "norm2"):
        put(getattr(blk, nm), nm, f.get_tensor("%s.%s.weight" % (pre, nm)).float())
    put(blk.attn.q_norm, "q_norm", f.get_tensor(pre + ".attn.q_norm.weight").float())
    put(blk.attn.k_norm, "k_norm", f.get_tensor(pre + ".attn.k_norm.weight").float())
    # quantized linears
    for lay, mod in (("attn.qkv_proj", blk.attn.qkv_proj), ("attn.out_proj", blk.attn.out_proj),
                     ("mlp.fc1", blk.mlp.fc1), ("mlp.fc2", blk.mlp.fc2)):
        mod.weight = torch.nn.Parameter(dequant(pre + "." + lay, f, dev, dt), requires_grad=False)
        print("  loaded %s %s" % (lay, tuple(mod.weight.shape)))

    # AdaLN for this timestep: curve row -> linear (bias) -> [3, 6, H]
    table = f.get_tensor("adaln_t_table").float()
    grid = table.shape[0]
    pos = min(max(args.t, 0.0), 1.0) * (grid - 1)
    lo = min(int(np.floor(pos)), grid - 2)
    frac = pos - lo
    row = torch.lerp(table[lo], table[lo + 1], torch.tensor(frac)).to(dev)
    aw = f.get_tensor(pre + ".adaln_proj.linear.weight").float().to(dev)
    ab = f.get_tensor(pre + ".adaln_proj.linear.bias").float().to(dev)
    params = (aw @ row + ab).view(3, 6, cfg.hidden_size)   # [modality, group, H]
    print("adaln params [3,6,%d] range [%.3f, %.3f]" % (cfg.hidden_size,
                                                        params.min().item(), params.max().item()))

    # per-token modality tag: text=1, audio=2, video=0 (engine convention)
    tags = torch.zeros(N, dtype=torch.long, device=dev)
    tags[:args.n_text] = 1
    tags[args.n_text:args.n_text + args.n_audio] = 2
    mods = []
    for g in range(6):
        # modulation rows are indexed by combined_indices (= tag here, one
        # timestep), so the tensors must be [modalities, H], NOT [N, H].
        mods.append(params[:, g, :].to(dt).contiguous())
    modulation = tuple(mods)

    # _apply_rope_qk expects the packed cache [S, cos48 | sin48] (it splits in
    # half and duplicates) — exactly the engine's c_cos_sin.bin layout.
    rope_cache = (torch.from_numpy(cs).to(dev, dt).contiguous(), None)
    cu = torch.tensor([0, N], dtype=torch.int32, device=dev)

    with torch.no_grad():
        from minimax_h3_nodes.runtime.attention import (
            _modulate_scale_shift, _modulate_gate)
        # Unrolled reference block forward (same submodules + same helpers) so we
        # can dump the intermediates the engine also dumps.
        shift_att, scale_att, gate_att, shift_mlp, scale_mlp, gate_mlp = modulation
        residual = hidden
        normed = _modulate_scale_shift(blk.norm1(hidden).clone(), shift_att, scale_att, tags)
        np.asarray(normed.float().cpu()).tofile(args.engine_out + ".ref_norm1.f32")
        _cap = {}
        _h1 = blk.attn.qkv_proj.register_forward_hook(lambda m, i, o: _cap.__setitem__('qkv', o.detach()))
        _h2 = blk.attn.out_proj.register_forward_hook(lambda m, i, o: _cap.__setitem__('pre', i[0].detach()))
        attended = blk.attn(normed, rope_cache=rope_cache, cu_seqlens=cu,
                            max_seqlen=N, cu_seqlens_bounds=(0, N, N))
        np.asarray(attended.float().cpu()).reshape(N, -1).tofile(args.engine_out + ".ref_attn.f32")
        if 'qkv' in _cap:
            np.asarray(_cap['qkv'].float().cpu()).reshape(N, -1).tofile(args.engine_out + ".ref_qkv.f32")
        if 'pre' in _cap:
            np.asarray(_cap['pre'].float().cpu()).reshape(N, -1).tofile(args.engine_out + ".ref_attn_pre.f32")
        _h1.remove(); _h2.remove()
        h1 = _modulate_gate(residual.clone(), gate_att, attended, tags)
        normed2 = _modulate_scale_shift(blk.norm2(h1).clone(), shift_mlp, scale_mlp, tags)
        mlp_out = blk.mlp(normed2)
        out = _modulate_gate(h1.clone(), gate_mlp, mlp_out, tags)
    out = out.float().cpu().numpy()
    np.asarray(out, dtype=np.float32).tofile(args.engine_out + ".ref.f32")

    eng = np.fromfile(args.engine_out, dtype=np.float32)
    if eng.size % cfg.hidden_size == 0:
        eng = eng.reshape(-1, cfg.hidden_size)
        m = min(eng.shape[0], out.shape[0])
        A = eng[:m].ravel().astype(np.float64)
        B = out[:m].ravel().astype(np.float64)
        cos = float((A * B).sum() / np.sqrt((A * A).sum() * (B * B).sum()))
        print("engine rows %d vs oracle rows %d" % (eng.shape[0], out.shape[0]))
        print("BLOCK %d cos = %.8f  rms engine %.5f oracle %.5f  maxabs %.5f" % (
            args.block, cos, np.sqrt((A * A).mean()), np.sqrt((B * B).mean()), np.abs(A - B).max()))
    else:
        print("engine_out size %d is not a multiple of H" % eng.size)


if __name__ == "__main__":
    main()
