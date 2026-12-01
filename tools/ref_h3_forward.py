"""Run the REFERENCE H3 DiT on this machine, in fp32, and dump its outputs.

Why: every parity claim so far compares our engine to hand-written torch snippets. Those snippets
came from reading the same source we ported, so a shared misreading shows up on both sides. This runs
the reference model *class itself*, with the reference packer, so it is an independent oracle.

The 38.6 GB fp32 footprint is deliberate: fp16/bf16 on CPU has ~1e-2 relative error, which is the same
order as int8 quantisation and therefore cannot discriminate. We have the RAM and 622 GB of disk, so
we load the whole thing in fp32 and pay for it.

    python tools/ref_h3_forward.py [out_prefix]
"""
import json
import struct
import sys

import torch

REF = r"C:\Users\eman5\WuBuMM\reference\ComfyUI-RH-MiniMax-H3"
sys.path.insert(0, REF)

CKPT = "D:/models/h3/minimax_h3_pi4step_f16.safetensors"
OUT = sys.argv[1] if len(sys.argv) > 1 else "build/_ref_h3"

from minimax_h3_nodes.runtime.dit._impl import (  # noqa: E402
    MiniMaxH3DiTConfig,
    MiniMaxH3DiTModel,
)
from minimax_h3_nodes.runtime.packing.sequences import (  # noqa: E402
    minimax_h3_packed_sequence_t2va,
)

torch.set_grad_enabled(False)

TEXT_LEN = 8
LATENT_T, LATENT_H, LATENT_W = 13, 2, 2
AUDIO_T = LATENT_T
TIMESTEP = 0.5

fields = minimax_h3_packed_sequence_t2va(
    text_len=TEXT_LEN, latent_t=LATENT_T, latent_h=LATENT_H, latent_w=LATENT_W,
    audio_t=AUDIO_T, audio_channel=2,
)
seq_len = int(fields["seq_len"])
used = int(fields["used_len"])
print(f"packed: seq_len {seq_len} (used {used}), video rows {fields['img_pos'].numel()}, "
      f"audio rows {fields['audio_pos'].numel()}, text rows {fields['text_pos'].numel()}")
print("token_tags:", fields["token_tags"].tolist())
print("cu_seqlens:", fields["cu_seqlens"].tolist(), "document_id unique:", fields["document_id"].unique().tolist())

cfg = MiniMaxH3DiTConfig(adaln_curve_grid=1025, time_embed_dim=8)
print("video_patch_dim", cfg.video_patch_dim if hasattr(cfg, "video_patch_dim") else "?")
model = MiniMaxH3DiTModel(cfg, dtype=torch.float32, device="cpu")
model.eval()

# fp32 state dict, assembled tensor by tensor so the fp16 read of each one is freed immediately
# (a whole-file fp16 load on top of a 38.6 GB fp32 dict does not fit).
from safetensors import safe_open  # noqa: E402

sd = {}
with safe_open(CKPT, framework="pt", device="cpu") as f:
    keys = list(f.keys())
    for i, k in enumerate(keys):
        t = f.get_tensor(k)
        sd[k] = t.to(torch.float32) if t.dtype != torch.float32 else t
        del t
        if i % 200 == 0:
            print(f"  load {i}/{len(keys)} {k} {tuple(sd[k].shape)}", flush=True)

missing, unexpected = model.load_state_dict(sd, strict=False, assign=True)
print("missing:", list(missing)[:10], "count", len(missing))
print("unexpected:", list(unexpected)[:10], "count", len(unexpected))
del sd

# Sparse sequences: rows exist at every packed index, values only at the rows that belong to a stream.
x = torch.zeros(1, seq_len, cfg.video_patch_dim)
audio_x = torch.zeros(1, seq_len, cfg.audio_latents_dim)
g = torch.Generator().manual_seed(1234)
vid = torch.randn(int(fields["img_pos"].numel()), cfg.video_patch_dim, generator=g)
aud = torch.randn(int(fields["audio_pos"].numel()), cfg.audio_latents_dim, generator=g)
x[0, fields["img_pos"]] = vid
audio_x[0, fields["audio_pos"]] = aud

prompt = torch.from_numpy(
    __import__("numpy").fromfile("build/_dummy_text5120.f32", dtype="float32").reshape(TEXT_LEN, 5120).copy()
)

kw = dict(
    x=x,
    audio_x=audio_x,
    img_position_ids=fields["img_position_ids"],
    unique_timesteps=torch.tensor([TIMESTEP], dtype=torch.float32),
    inverse_indices=torch.zeros(seq_len, dtype=torch.long),
    update_mask=fields["update_mask"],
    update_audio_mask=fields["audio_update_mask"],
    token_tags=fields["token_tags"],
    prompt_embeds=prompt,
    refined_prompt_embeds_length=TEXT_LEN,
    img_pos_info=fields["img_pos"],
    audio_pos_info=fields["audio_pos"],
    text_pos_info=fields["text_pos"],
    img_pos_for_infer_output_info=fields["img_pos"],
    packed_seq_params={"cu_seqlens_q": fields["cu_seqlens"], "max_seqlen_q": seq_len},
    refiner_packed_seq_params={
        "cu_seqlens_q": torch.tensor([0, TEXT_LEN], dtype=torch.int32),
        "max_seqlen_q": TEXT_LEN,
    },
)

v_out, a_out = model(**kw)
print("video out", tuple(v_out.shape), "rms", float(v_out.pow(2).mean().sqrt()))
print("audio out", tuple(a_out.shape), "rms", float(a_out.pow(2).mean().sqrt()))

v_out.float().numpy().tofile(f"{OUT}_video.f32")
a_out.float().numpy().tofile(f"{OUT}_audio.f32")
with open(f"{OUT}_meta.json", "w") as fh:
    json.dump({"seq_len": seq_len, "used": used, "token_tags": fields["token_tags"].tolist(),
               "positions": fields["img_position_ids"].tolist(), "timestep": TIMESTEP}, fh)
print(f"wrote {OUT}_video.f32 / {OUT}_audio.f32 / {OUT}_meta.json")
