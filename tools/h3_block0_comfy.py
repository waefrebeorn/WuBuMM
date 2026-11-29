#!/usr/bin/env python3
"""Run ComfyUI's own H3 DiTBlock on the engine's dumped block input, for real parity.

    python3 tools/h3_block0_comfy.py [--text 76]

This exists because a hand-transcription of the block (tools/h3_block0_check.py) is not an
independent check: it shares the reading of the formula that produced the engine. This script
imports `comfy.ldm.minimax.model.DiTBlock`, loads block 0's weights from the checkpoint into it,
injects the engine's own adaLN params (so the block arithmetic is the only variable) and runs it.

Outputs the rms at each stage next to the engine's dumps so the first divergent stage is visible.
"""
import argparse
import json
import struct
import sys

import numpy as np
import torch

sys.path.insert(0, "C:/AI_NVMe/pi3/ComfyUI_core")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="C:/AI_NVMe/models/h3/minimax_h3_pi2step_f16.safetensors")
    ap.add_argument("--text", type=int, default=76)
    ap.add_argument("--inject", action="store_true")
    # audio rows sit BETWEEN text and video, so the video block does not start at --text.
    # video_start = text_len + audio_rows (24 + 74 = 98 for a 22-frame AV clip).
    ap.add_argument("--video-start", type=int, default=None)
    args = ap.parse_args()
    if args.video_start is None:
        args.video_start = args.text

    from comfy.ldm.minimax.model import DiTBlock  # noqa: E402

    H, HEADS, HDIM, FFD = 5376, 56, 128, 14336
    HD = HDIM
    x = np.fromfile("build/c_block_input_full.bin", dtype=np.float32)
    x = x[: x.size // H * H].reshape(-1, H)
    N = x.shape[0]
    xt = torch.from_numpy(x)

    p = np.fromfile("build/c_block_params.bin", dtype=np.float32).reshape(18, H)

    f = open(args.ckpt, "rb")
    n = struct.unpack("<Q", f.read(8))[0]
    hdr = json.loads(f.read(n))
    base = 8 + n

    def get(name):
        e = hdr[name]
        a, b = e["data_offsets"]
        f.seek(base + a)
        raw = f.read(b - a)
        if e["dtype"] == "BF16":
            u = np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16
            return torch.from_numpy(u.view(np.float32).reshape(e["shape"]).copy())
        return torch.from_numpy(np.frombuffer(raw, dtype=np.float16).astype(np.float32).reshape(e["shape"]).copy())

    blk = DiTBlock(H, HEADS, HDIM, FFD, t_dim=8, eps=1e-5, qk_eps=1e-5, apply_silu=True,
                   dtype=torch.float32, device="cpu", operations=__import__("comfy.ops", fromlist=["manual_cast"]).manual_cast)
    sd = {}
    for k in hdr:
        if k.startswith("blocks.0.") and not k.endswith(("weight_scale", "comfy_quant")):
            short = k[len("blocks.0."):]
            if short.startswith("adaln_proj"):
                continue
            try:
                sd[short] = get(k)
            except Exception as e:
                print("  skip", k, e)
    missing, unexpected = blk.load_state_dict(sd, strict=False)
    print(f"  loaded block0: {len(sd)} tensors, missing {len(missing)} unexpected {len(unexpected)}")
    if missing[:4]:
        print("   missing:", missing[:4])

    # adaLN: DiTBlock.forward calls adaln_proj(t_emb) -> (shift_msa, scale_msa, gate_msa,
    # shift_mlp, scale_mlp, gate_mlp), each [3, H] indexed by modality row (visual 0, text 1,
    # audio 2). The dump is [modality][6][H], so param i of modality m is p[m*6+i].
    # DiTBlock.forward unpacks (shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp),
    # while the engine's dump is ordered (gate_msa, scale_msa, shift_msa, gate_mlp, scale_mlp,
    # shift_mlp). Handing the dump order straight through assigned every parameter to the wrong
    # slot -- that is why the harness reported x_after_attn rms 2.80 against the engine's 9.14.
    # MEASURED, not guessed: with all dumps keyed to block 0 / step 0, the engine's c_res1 equals
    # x + p[2]*o at cos 1.000000 (rms 9.135 both sides). So p[2] is the attention gate, i.e. the
    # dump is already in DiTBlock's unpack order (shift, scale, gate, shift_mlp, scale_mlp,
    # gate_mlp) and must be passed through unchanged.
    DUMP_TO_BLOCK = (0, 1, 2, 3, 4, 5)

    def fake_adaln(t_emb):
        out = []
        for i in DUMP_TO_BLOCK:
            rows = np.stack([p[m * 6 + i] for m in range(3)])  # [3, H]
            out.append(torch.from_numpy(rows.copy()))
        return tuple(out)

    blk.adaln_proj.forward = fake_adaln


    # --inject: hand the block the ENGINE's verified q/k/v instead of letting it reproject.
    # q and k are already post-RMSNorm+RoPE (verified 1:1 by tools/h3_qknorm_rope_check.py), so the
    # only things still under test are the softmax attention, out_proj, the adaLN gates and the MLP.
    if args.inject:
        xm = np.fromfile("build/c_modulated.bin", dtype=np.float32).reshape(-1, H)
        Nv = xm.shape[0]
        xt = xt[args.video_start:args.video_start + Nv]
        w_v = get("blocks.0.attn.qkv_proj.weight")[2 * 7168:, :].numpy()
        v_ = (xm @ w_v.T).reshape(Nv, HEADS, HD).astype(np.float32)
        q_ = np.fromfile("build/c_cuda_q.bin", dtype=np.float32).reshape(-1, HEADS, HD)[args.video_start:args.video_start + Nv]
        k_ = np.fromfile("build/c_cuda_k.bin", dtype=np.float32).reshape(-1, HEADS, HD)[args.video_start:args.video_start + Nv]
        sc = np.einsum("ihd,jhd->hij", q_, k_, dtype=np.float32)
        sc = np.multiply(sc, np.float32(1.0 / np.sqrt(HD)), dtype=np.float32)
        sc = sc - sc.max(-1, keepdims=True)
        pr = np.exp(sc, dtype=np.float32)
        pr = np.divide(pr, pr.sum(-1, keepdims=True, dtype=np.float32), dtype=np.float32)
        attn_out = np.einsum("hij,jhd->ihd", pr, v_, dtype=np.float32).reshape(Nv, HEADS * HD)
        print(f"  injected q/k/v from engine: attn_out rms {np.sqrt((attn_out.astype(np.float64)**2).mean()):.4f}")
        attn_out.astype(np.float32).tofile("build/harness_attn_out.bin")
        try:
            eng = np.fromfile("build/c_attn_out.bin", dtype=np.float32).reshape(attn_out.shape)
            c = float((attn_out.ravel().astype(np.float64) @ eng.ravel()) /
                      (np.linalg.norm(attn_out) * np.linalg.norm(eng)))
            print(f"  attn_out vs engine c_attn_out: cos {c:.6f}"
                  f"  rms {np.sqrt((attn_out.astype(np.float64)**2).mean()):.4f} vs {np.sqrt((eng.astype(np.float64)**2).mean()):.4f}")
        except Exception as e:
            print("  attn_out compare skipped:", e)

        attn_post = blk.attn.out_proj(torch.from_numpy(attn_out.astype(np.float32))).detach().numpy()
        # x after the attention residual gate, before norm2/MLP - compare against c_res1.bin
        # dump layout is [modality][6][H] with order gate_msa, scale_msa, shift_msa,
        # gate_mlp, scale_mlp, shift_mlp -- gate_msa is index 0, not 2.
        gate_msa_v = p[2]
        x2 = xt.numpy() + gate_msa_v[None, :] * attn_post
        print(f"  attn_post rms {np.sqrt((attn_post.astype(np.float64)**2).mean()):.4f} "
              f"x_after_attn rms {np.sqrt((x2.astype(np.float64)**2).mean()):.4f}")
        try:
            r1 = np.fromfile("build/c_res1.bin", dtype=np.float32).reshape(-1, H)
            if r1.shape[0] == x2.shape[0]:
                a_ = x2.ravel().astype(np.float64); b_ = r1.ravel().astype(np.float64)
                print(f"  x_after_attn vs engine c_res1: cos {float(a_@b_/(np.linalg.norm(a_)*np.linalg.norm(b_))):.9f} "
                      f"rms {np.sqrt((a_**2).mean()):.4f} vs {np.sqrt((b_**2).mean()):.4f}")
        except FileNotFoundError:
            pass

        def fake_attn(x, rope_freqs=None, transformer_options={}):
            return torch.from_numpy(attn_post)

        blk.attn.forward = fake_attn
    if args.inject:
        # c_modulated.bin holds video rows only, so restrict the whole comparison to those rows
        N = Nv
        segs = [(0, Nv, 0)]
    else:
        segs = [(0, args.text, 1), (args.text, N, 0)]
    with torch.no_grad():
        y = blk(xt, None, segs, None)
    yr = y.numpy()
    print(f"  comfy DiTBlock out rms {np.sqrt((yr.astype(np.float64)**2).mean()):.3f}")

    e = np.fromfile("build/c_block0_output.bin", dtype=np.float32)
    e = e[: e.size // H * H].reshape(-1, H)
    if args.inject:
        e = e[args.text:args.text + N]
    n2 = min(e.shape[0], N)
    a, b = yr[:n2].ravel().astype(np.float64), e[:n2].ravel().astype(np.float64)
    cos = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
    print(f"  comfy vs engine: COS {cos:.6f}  rms {np.sqrt((a**2).mean()):.3f} vs {np.sqrt((b**2).mean()):.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
