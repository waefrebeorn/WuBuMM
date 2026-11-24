#!/usr/bin/env python3
"""Reference H3 video-VAE decode with the vendor ViT3DDecoder + comfy_kitchen dequant.

This is the ONE-TO-ONE oracle for the C11 decoder (wubumm_h3_vae_st.exe):
it uses the released inference implementation
(reference/ComfyUI-RH-MiniMax-H3/.../vendor/minimax_h3_video_vae) and the
authoritative ConvRot INT8 dequantizer (comfy_kitchen), i.e. the same math
ComfyUI runs, not a re-derivation of our own conventions.

Usage:
  vae_ref_decode.py <vae.safetensors> <latents.bin> <out_prefix> [--blocks N]
                    [--dtype fp16|fp32] [--device cuda|cpu] [--grid T,H,W]

latents.bin: 8-byte header (rows, cols) + f32 [T*H*W, 24] latent tokens
             (already denormalized with latents_mean/std).
Outputs: <out_prefix>_raw.f32  (C-order [3, T*4, H*16, W*16])
         <out_prefix>_frames/*.png and <out_prefix>.mp4 when ffmpeg exists.
"""
import argparse
import json
import os
import struct
import subprocess
import sys

import numpy as np
import torch
from safetensors import safe_open

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
VENDOR = os.path.join(REPO, "reference", "ComfyUI-RH-MiniMax-H3",
                      "minimax_h3_nodes", "vendor")
sys.path.insert(0, VENDOR)

from minimax_h3_video_vae.vae_vit import ViT3DDecoder  # noqa: E402
from minimax_h3_video_vae.normalize import get_denormalize_transform  # noqa: E402

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
QUANT_LAYERS = ("attn.to_qkv", "attn.to_out", "ff.w1", "ff.w2")
GROUP = 256


def read_bin(path):
    with open(path, "rb") as f:
        rows, cols = struct.unpack("ii", f.read(8))
        data = np.frombuffer(f.read(), dtype=np.float32)
    assert data.size == rows * cols, (data.size, rows, cols)
    return data.reshape(rows, cols)


def dequant(name, f, device, dtype):
    q = f.get_tensor(name + ".weight").to(device)
    scale = f.get_tensor(name + ".weight_scale").to(device).reshape(-1).float()
    if device.type == "cuda":
        from comfy_kitchen.backends.cuda import dequantize_int8_convrot_weight
        w = dequantize_int8_convrot_weight(q, scale, GROUP)
    else:
        # CPU fallback: same math as the reference kernel (W_rot @ H)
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
    ap.add_argument("vae")
    ap.add_argument("latents")
    ap.add_argument("out_prefix")
    ap.add_argument("--blocks", type=int, default=36)
    ap.add_argument("--dtype", default="fp16", choices=["fp16", "fp32"])
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--grid", default="7,16,28")
    ap.add_argument("--keep-weights", action="store_true")
    ap.add_argument("--dump-blocks", action="store_true",
                    help="save block 0/1/35 in/out hidden states for stage parity")
    args = ap.parse_args()

    device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")
    dtype = torch.float16 if args.dtype == "fp16" and device.type == "cuda" else torch.float32
    lat_t, lat_h, lat_w = (int(v) for v in args.grid.split(","))

    f = safe_open(args.vae, framework="pt")
    meta = json.loads(f.metadata()["minimax_h3_video_vae"])
    src_cfg = meta["source_config"]
    vit = dict(src_cfg["vit_decoder_kwargs"])
    print("device=%s dtype=%s grid=(%d,%d,%d) -> video (3,%d,%d,%d)" % (
        device, dtype, lat_t, lat_h, lat_w, lat_t * 4, lat_h * 16, lat_w * 16))

    # ---- build the model on meta (no host memory for 2.4G params) ----
    with torch.device("meta"):
        model = ViT3DDecoder(
            patch_size=16, patch_size_t=4, t_causal=False,
            in_channels=src_cfg["embed_dim"], out_channels=src_cfg["out_ch"],
            num_register_tokens=4, **vit)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    blk_cls = type(model.transformer_blocks[0])
    orig_block_forward = blk_cls.forward

    def load_block(blk, idx):
        pre = "decoder.transformer_blocks.%d" % idx
        for sub in ("norm1", "norm2"):
            m = getattr(blk, sub)
            m.weight = torch.nn.Parameter(f.get_tensor("%s.%s.weight" % (pre, sub)).to(device, dtype))
        for sub in ("scale1", "scale2"):
            setattr(blk, sub, torch.nn.Parameter(f.get_tensor("%s.%s" % (pre, sub)).to(device, dtype)))
        # attention + ff
        blk.attn.to_qkv.weight = torch.nn.Parameter(dequant(pre + ".attn.to_qkv", f, device, dtype))
        blk.attn.to_qkv.bias = torch.nn.Parameter(f.get_tensor(pre + ".attn.to_qkv.bias").to(device, dtype))
        blk.attn.to_out.weight = torch.nn.Parameter(dequant(pre + ".attn.to_out", f, device, dtype))
        blk.attn.to_out.bias = torch.nn.Parameter(f.get_tensor(pre + ".attn.to_out.bias").to(device, dtype))
        blk.ff.w1.weight = torch.nn.Parameter(dequant(pre + ".ff.w1", f, device, dtype))
        blk.ff.w1.bias = torch.nn.Parameter(f.get_tensor(pre + ".ff.w1.bias").to(device, dtype))
        blk.ff.w2.weight = torch.nn.Parameter(dequant(pre + ".ff.w2", f, device, dtype))
        blk.ff.w2.bias = torch.nn.Parameter(f.get_tensor(pre + ".ff.w2.bias").to(device, dtype))

    def free_block(blk):
        for m in (blk.attn.to_qkv, blk.attn.to_out, blk.ff.w1, blk.ff.w2):
            m.weight = torch.nn.Parameter(torch.empty(0, device="meta"))
            m.bias = torch.nn.Parameter(torch.empty(0, device="meta"))

    def make_forward(idx):
        blk = model.transformer_blocks[idx]

        def dump_caps(caps):
            pre = args.out_prefix
            if "qkv" in caps:
                np.asarray(caps["qkv"].float().cpu()).reshape(-1, 6144).tofile(pre + "_b0_qkv.f32")
            for key, name in (("q", "qr"), ("k", "kr"), ("v", "v"), ("attn", "attn")):
                if key in caps:
                    t = caps[key]
                    # [B, S, heads, dim] -> [S, heads*dim]
                    np.asarray(t.float().cpu()).reshape(t.shape[1], -1).tofile(
                        pre + "_b0_%s.f32" % name)

        def fwd(hidden_states, rotary_pos_emb=None, pack_info=None):
            load_block(blk, idx)
            caps = {}
            hooks = []
            if args.dump_blocks and idx == 0:
                caps["norm1"] = None
                hooks.append(blk.attn.to_qkv.register_forward_hook(
                    lambda m, i, o: caps.__setitem__("qkv", o)))
                hooks.append(blk.attn.to_out.register_forward_hook(
                    lambda m, i, o: caps.__setitem__("attn_pre_out", i[0])))
                orig_pa = blk.attn.perform_attention

                def pa(q, k, v, pack_info=None):
                    caps["q"] = q
                    caps["k"] = k
                    caps["v"] = v
                    o = orig_pa(q, k, v, pack_info or {})
                    caps["attn"] = o
                    return o
                blk.attn.perform_attention = pa
            if args.dump_blocks and idx in (0, 1, 35):
                np.asarray(hidden_states.float().cpu()).tofile(
                    args.out_prefix + "_in_b%d.f32" % idx)
            out = orig_block_forward(blk, hidden_states, rotary_pos_emb, pack_info or {})
            if args.dump_blocks and idx == 0:
                for h in hooks:
                    h.remove()
                blk.attn.perform_attention = orig_pa
                if caps.get("attn_pre_out") is not None:
                    t = caps["attn_pre_out"]
                    np.asarray(t.float().cpu()).reshape(t.shape[1], -1).tofile(
                        args.out_prefix + "_b0_attn_pre_out.f32")
                dump_caps(caps)
            if args.dump_blocks and idx in (0, 1, 35):
                np.asarray(out.float().cpu()).tofile(
                    args.out_prefix + "_out_b%d.f32" % idx)
            if not args.keep_weights:
                free_block(blk)
            return out
        return fwd

    n = min(args.blocks, len(model.transformer_blocks))
    for i, b in enumerate(model.transformer_blocks):
        if i < n:
            b.forward = make_forward(i)
    del model.transformer_blocks[n:]

    # ---- head weights ----
    model.x_embedder.weight = torch.nn.Parameter(f.get_tensor("decoder.x_embedder.weight").to(device, dtype))
    model.x_embedder.bias = torch.nn.Parameter(f.get_tensor("decoder.x_embedder.bias").to(device, dtype))
    model.register_tokens = torch.nn.Parameter(f.get_tensor("decoder.register_tokens").to(device, dtype))
    model.norm_out.weight = torch.nn.Parameter(f.get_tensor("decoder.norm_out.weight").to(device, dtype))
    model.norm_out.bias = torch.nn.Parameter(f.get_tensor("decoder.norm_out.bias").to(device, dtype))
    model.proj_out.weight = torch.nn.Parameter(f.get_tensor("decoder.proj_out.weight").to(device, torch.float32))
    model.proj_out.bias = torch.nn.Parameter(f.get_tensor("decoder.proj_out.bias").to(device, torch.float32))

    # ---- latent: [N,24] -> [1,24,T,H,W] -> post_quant_conv ----
    z = read_bin(args.latents)
    print("latent: %s range [%.4f, %.4f] rms %.4f" % (z.shape, z.min(), z.max(), float(np.sqrt((z.astype(np.float64) ** 2).mean()))))
    zt = torch.from_numpy(z).to(device, torch.float32).reshape(lat_t, lat_h, lat_w, 24)
    zt = zt.permute(3, 0, 1, 2).unsqueeze(0).contiguous()  # [1,24,T,H,W]

    pq_w = f.get_tensor("post_quant_conv.weight").to(device, torch.float32)
    pq_b = f.get_tensor("post_quant_conv.bias").to(device, torch.float32)
    z2 = torch.nn.functional.conv3d(zt, pq_w, pq_b)
    print("post_quant_conv: range [%.4f, %.4f]" % (z2.min().item(), z2.max().item()))

    with torch.no_grad():
        dec = model(z2.to(dtype))
    dec = dec.float()
    print("decoder out: %s range [%.4f, %.4f]" % (tuple(dec.shape), dec.min().item(), dec.max().item()))
    if args.dump_blocks:
        np.asarray(dec[0].cpu()).astype(np.float32).tofile(args.out_prefix + "_dec_raw.f32")

    # ImageNet denormalize (VAEProcessor.revert_tensor) then clamp
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1, 1)
    pix = (dec * std + mean).clamp(0, 1)[0].cpu().numpy().astype(np.float32)
    print("pixels: %s range [%.3f, %.3f] mean %.3f" % (pix.shape, pix.min(), pix.max(), pix.mean()))

    raw_path = args.out_prefix + "_raw.f32"
    pix.astype(np.float32).tofile(raw_path)
    print("saved %s (%d bytes)" % (raw_path, os.path.getsize(raw_path)))

    frames_dir = args.out_prefix + "_frames"
    os.makedirs(frames_dir, exist_ok=True)
    u8 = (pix * 255.0).round().astype(np.uint8).transpose(1, 2, 3, 0)  # [T,H,W,3]
    for t in (0, u8.shape[0] // 2, u8.shape[0] - 1):
        from PIL import Image
        Image.fromarray(u8[t]).save(os.path.join(frames_dir, "f%02d.png" % t))
    mp4 = args.out_prefix + ".mp4"
    raw = args.out_prefix + "_rgb24.raw"
    u8.tofile(raw)
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", "%dx%d" % (u8.shape[2], u8.shape[1]), "-r", "24", "-i", raw,
           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", mp4]
    try:
        subprocess.run(cmd, check=True)
        os.remove(raw)
        print("saved %s" % mp4)
    except Exception as exc:  # ffmpeg missing/failed
        print("ffmpeg failed: %s (raw kept at %s)" % (exc, raw))


if __name__ == "__main__":
    main()
