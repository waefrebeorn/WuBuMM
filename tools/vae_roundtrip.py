#!/usr/bin/env python3
"""H3 video-VAE encode -> decode round trip (isolates the VAE from the DiT).

Encodes a real image with the release encoder (vendor EncoderFCN3D + quant_conv),
writes the latent in the tools' [N,24] format, and prints the reconstruction
metrics against the input. Decode the latent with:

  tools/vae_ref_decode.py <vae> <latent.bin> <prefix> --grid 1,H,W

If the round trip reconstructs the photo, the decoder is proven correct and any
remaining mosaic in generation is the DiT latent, not the VAE.

Usage: vae_roundtrip.py <vae.safetensors> <image> <latent_out.bin> [H] [W]
"""
import json
import os
import struct
import sys

import numpy as np
import torch
from safetensors import safe_open

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "reference", "ComfyUI-RH-MiniMax-H3",
                                 "minimax_h3_nodes", "vendor"))

from minimax_h3_video_vae.vae_cnn import EncoderFCN3D  # noqa: E402

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def main():
    vae_path, img_path, out_bin = sys.argv[1:4]
    H = int(sys.argv[4]) if len(sys.argv) > 4 else 256
    W = int(sys.argv[5]) if len(sys.argv) > 5 else 448
    # --frames N encodes a CLIP, not a still. A still encodes to one latent (t=1), which never
    # exercises the decoder's temporal chunking -- and the take geometry is always t>1, so a
    # still round trip cannot prove the path a take actually runs through.
    frames = 1
    if "--frames" in sys.argv:
        frames = int(sys.argv[sys.argv.index("--frames") + 1])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32

    f = safe_open(vae_path, framework="pt")
    cfg = json.loads(f.metadata()["minimax_h3_video_vae"])["source_config"]
    enc_cfg = dict(
        ch=cfg["ch"], ch_mult=cfg["ch_mult"], space_down=cfg["space_down"],
        time_down=cfg["time_down"], num_res_blocks=cfg["num_res_blocks"],
        in_channels=cfg["in_channels"], z_channels=cfg["z_channels"],
        double_z=True, zq_ch=cfg.get("zq_ch_encoder"),
        padding_mode=cfg["padding_mode"], padding_mode_t=cfg.get("padding_mode_t"),
        causal=cfg["causal_encoder"], use_t_isolated_gn=cfg["use_t_isolated_gn"])
    print("encoder cfg:", enc_cfg)

    enc = EncoderFCN3D(**enc_cfg).to(device, dtype).eval()
    sd = {}
    for k in f.keys():
        if not k.startswith("encoder."):
            continue
        t = f.get_tensor(k)
        if t.dtype in (torch.float16, torch.float32, torch.bfloat16):
            sd[k[len("encoder."):]] = t.to(device, dtype)
    missing, unexpected = enc.load_state_dict(sd, strict=False)
    print("encoder tensors loaded=%d missing=%d unexpected=%d" % (len(sd), len(missing), len(unexpected)))
    if len(missing) > 4:
        print("MISSING sample:", missing[:6])

    qc_w = f.get_tensor("quant_conv.weight").to(device, dtype)
    qc_b = f.get_tensor("quant_conv.bias").to(device, dtype)

    from PIL import Image
    img = Image.open(img_path).convert("RGB")
    img = img.resize((W, H), Image.LANCZOS)
    arr = np.asarray(img).astype(np.float32) / 255.0
    if frames > 1:
        # A drift of a few pixels per frame: enough temporal structure that a chunk-boundary
        # error in the decoder shows up as a visible jump, small enough that the latent stays
        # a video rather than a pan.
        clip = np.empty((frames, 3, H, W), dtype=np.float32)
        for i in range(frames):
            shift = int(round(6.0 * np.sin(2 * np.pi * i / max(frames - 1, 1))))
            clip[i] = np.roll(arr, shift, axis=1).transpose(2, 0, 1)
        x = torch.from_numpy(clip).unsqueeze(0).to(device, dtype)               # [1,3,F,H,W]
        np.save(out_bin + ".input.npy", clip)
    else:
        x = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device, dtype)   # [1,3,H,W]
        np.save(out_bin + ".input.npy", arr)
    mean = torch.tensor(MEAN, device=device, dtype=dtype).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=device, dtype=dtype).view(1, 3, 1, 1)
    xn = (x - mean) / std
    if frames == 1:
        xn = xn.unsqueeze(2)                                                    # [1,3,1,H,W]
    else:
        xn = xn.permute(0, 2, 1, 3, 4)                                          # [1,C,F,H,W]

    with torch.no_grad():
        h = enc(xn)
        moments = torch.nn.functional.conv3d(h, qc_w, qc_b)
    z_ch = moments.shape[1] // 2
    z = moments[:, :z_ch].float()
    print("moments %s -> z %s" % (tuple(moments.shape), tuple(z.shape)))
    zt = z[0].permute(1, 2, 3, 0).reshape(-1, z_ch).cpu().numpy()                # [T*h*w, 24]
    with open(out_bin, "wb") as o:
        o.write(struct.pack("ii", zt.shape[0], zt.shape[1]))
        o.write(zt.astype(np.float32).tobytes())
    print("wrote %s [%d,%d]" % (out_bin, zt.shape[0], zt.shape[1]))
    print("grid: %d,%d,%d" % (z.shape[2], z.shape[3], z.shape[4]))
    print("input image saved reference: %s (%dx%d)" % (img_path, W, H))
    # reference normalized image for comparison
    np.save(out_bin + ".input.npy", arr)


if __name__ == "__main__":
    main()
