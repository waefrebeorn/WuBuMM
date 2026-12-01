"""Run the REFERENCE H3 DiT on this machine, in fp32, and dump its outputs.

Why: every parity claim so far compares our engine to hand-written torch snippets derived from the
same source we ported, so a shared misreading can show up on both sides. This runs the reference model
*class itself*, with the reference packer, so it is an independent oracle.

Why block streaming: the model is 9.6 B parameters = 38.6 GB in fp32, and this box reports a 63.9 GB
commit limit with 22.3 GB free (the pagefile contributes nothing), so materialising the whole model
dies as a silent segfault. Instead every `blocks.N.*` parameter is pulled from the safetensors just
before its block runs and released immediately after: peak is one block (~0.8 GB) plus the small
model-level tensors. Keep it fp32 -- fp16/bf16 on CPU has ~1e-2 relative error, the same order as the
int8 quantisation we are measuring, so half precision cannot discriminate.

    python tools/ref_h3_dit.py [out_prefix]

Writes <prefix>_video.f32 (video rows x video_patch_dim), <prefix>_audio.f32 and <prefix>_meta.json.
"""
import json
import sys

import numpy as np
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
from safetensors import safe_open  # noqa: E402

torch.set_grad_enabled(False)

TEXT_LEN = 8
LATENT_T, LATENT_H, LATENT_W = 13, 2, 2
AUDIO_T = LATENT_T
TIMESTEP = 0.5


def main():
    fields = minimax_h3_packed_sequence_t2va(
        text_len=TEXT_LEN, latent_t=LATENT_T, latent_h=LATENT_H, latent_w=LATENT_W,
        audio_t=AUDIO_T, audio_channel=2,
    )
    seq_len = int(fields["seq_len"])
    used = int(fields["used_len"])
    print(f"packed: seq_len {seq_len} (used {used}), video {fields['img_pos'].numel()}, "
          f"audio {fields['audio_pos'].numel()}, text {fields['text_pos'].numel()}", flush=True)

    cfg = MiniMaxH3DiTConfig(adaln_curve_grid=1025, time_embed_dim=8)
    model = MiniMaxH3DiTModel(cfg, dtype=torch.float32, device="meta")
    model.eval()

    handle = safe_open(CKPT, framework="pt", device="cpu")

    def pull(key):
        t = handle.get_tensor(key)
        return t.to(torch.float32) if t.dtype != torch.float32 else t

    params = dict(model.named_parameters())
    buffers = dict(model.named_buffers())
    print(f"model: {len(params)} params, {len(buffers)} buffers", flush=True)

    resident = 0
    for key, p in list(params.items()) + list(buffers.items()):
        if key.startswith("blocks."):
            continue
        p.data = pull(key)
        resident += p.numel()
    print(f"resident model-level tensors: {resident * 4 / 2**30:.2f} GB fp32", flush=True)

    block_ids = sorted({int(k.split(".")[1]) for k in params if k.startswith("blocks.")})
    print(f"streaming {len(block_ids)} blocks", flush=True)

    for idx in block_ids:
        blk = model.blocks[idx]
        prefix = f"blocks.{idx}."

        def pre(module, _args, _prefix=prefix):
            for name, p in module.named_parameters():
                p.data = pull(_prefix + name)

        def post(module, _args, output):
            for p in module.parameters():
                p.data = torch.empty(0)
            return output

        blk.register_forward_pre_hook(pre)
        blk.register_forward_hook(post)

    x = torch.zeros(1, seq_len, cfg.video_patch_dim)
    audio_x = torch.zeros(1, seq_len, cfg.audio_latents_dim)
    g = torch.Generator().manual_seed(1234)
    x[0, fields["img_pos"]] = torch.randn(int(fields["img_pos"].numel()), cfg.video_patch_dim, generator=g)
    audio_x[0, fields["audio_pos"]] = torch.randn(int(fields["audio_pos"].numel()), cfg.audio_latents_dim, generator=g)

    prompt = torch.from_numpy(
        np.fromfile("build/_dummy_text5120.f32", dtype=np.float32).reshape(TEXT_LEN, 5120).copy()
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

    print("forward...", flush=True)
    v_out, a_out = model(**kw)
    print("video out", tuple(v_out.shape), "rms", float(v_out.pow(2).mean().sqrt()), flush=True)
    print("audio out", tuple(a_out.shape), "rms", float(a_out.pow(2).mean().sqrt()), flush=True)

    v_out.float().numpy().tofile(f"{OUT}_video.f32")
    a_out.float().numpy().tofile(f"{OUT}_audio.f32")
    with open(f"{OUT}_meta.json", "w") as fh:
        json.dump({"seq_len": seq_len, "used": used, "timestep": TIMESTEP,
                   "token_tags": fields["token_tags"].tolist(),
                   "img_pos": fields["img_pos"].tolist(),
                   "audio_pos": fields["audio_pos"].tolist(),
                   "text_pos": fields["text_pos"].tolist(),
                   "positions": fields["img_position_ids"].tolist()}, fh)
    print(f"wrote {OUT}_video.f32 / {OUT}_audio.f32 / {OUT}_meta.json", flush=True)


if __name__ == "__main__":
    main()
