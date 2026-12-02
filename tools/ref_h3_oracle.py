"""Run the REFERENCE H3 DiT here, fp32, block by block -- an independent oracle for the C11 port.

Why an oracle: every parity number so far compares our engine to torch snippets *we* wrote from the
same source we ported. A shared misreading passes both sides. This drives the reference model class
itself, with the reference packer, so it fails when our reading is wrong.

Why streaming instead of a plain load: the model is 9.6 B parameters = 38.6 GB in fp32, and this box
has a 63.9 GB commit limit with ~22 GB free (pagefile contributes nothing), so materialising it dies
as a silent segfault. Here only the model-level tensors stay resident (~1-2 GB); each `blocks.N` is
built, filled from the checkpoint, run and released in turn.

Why fp32: fp16/bf16 on CPU carry ~1e-2 relative error, the same order as the int8 quantisation we are
measuring. fp16 also cannot be matmul'd cheaply on CPU. fp32 is the only precision that discriminates.

Two traps this file documents by construction:
  * `safetensors.safe_open(...).get_tensor()` segfaults on this 19 GB file (mmap), so tensors are read
    with a plain header+seek reader instead.
  * a `meta` Parameter cannot be assigned (`variable.set_data(tensor)` -> incompatible tensor type);
    the supported route is `load_state_dict(..., assign=True)`, which is used for the resident tensors.

    python tools/ref_h3_oracle.py [out_prefix]
"""
import gc
import json
import os
import struct
import sys

import numpy as np
import torch

REF = r"C:\Users\eman5\WuBuMM\reference\ComfyUI-RH-MiniMax-H3"
sys.path.insert(0, REF)

CKPT = "D:/models/h3/minimax_h3_pi4step_f16.safetensors"
OUT = sys.argv[1] if len(sys.argv) > 1 else "build/_ref_h3"

from minimax_h3_nodes.runtime.dit._impl import (  # noqa: E402
    MiniMaxH3DiTBlock,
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
TIMESTEP = float(os.environ.get("H3_REF_T", "0.5"))


class Ckpt:
    """Header + seek reader. safetensors' mmap path segfaults on this file."""

    def __init__(self, path):
        self.f = open(path, "rb")
        n = struct.unpack("<Q", self.f.read(8))[0]
        self.hdr = json.loads(self.f.read(n))
        self.base = 8 + n

    def keys(self):
        return list(self.hdr.keys())

    def get(self, key):
        t = self._get(key)
        if os.environ.get("H3_REF_Q8") and key.startswith("blocks.") and t.dim() == 2:
            # Round-trip through the SAME per-row int8 quantisation our engine uses
            # (scale = max|row|/127). Running the reference model on its own quantised weights gives the
            # exact precision ceiling of an int8 engine on this model -- no engine involved.
            scale = t.abs().amax(dim=1, keepdim=True).clamp(min=1e-30) / 127.0
            q = torch.round(t / scale).clamp(-127, 127)
            t = q * scale
        return t

    def _get(self, key):
        e = self.hdr[key]
        s, t = e["data_offsets"]
        self.f.seek(self.base + s)
        raw = self.f.read(t - s)
        if e["dtype"] == "F16":
            a = np.frombuffer(raw, dtype=np.float16).astype(np.float32)
        elif e["dtype"] == "F32":
            a = np.frombuffer(raw, dtype=np.float32)
        else:
            a = (np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)
        return torch.from_numpy(a.copy()).reshape(e["shape"])


class StreamedBlock(torch.nn.Module):
    """One DiT block, materialised from the checkpoint only while it runs."""

    def __init__(self, idx, cfg, ck):
        super().__init__()
        self.idx = idx
        self.cfg = cfg
        self.ck = ck

    def forward(self, *args, **kwargs):
        blk = MiniMaxH3DiTBlock(self.cfg, dtype=torch.float32, device="cpu",
                                attention_backend="sdpa", attention_function=None)
        prefix = f"blocks.{self.idx}."
        sd = {k: self.ck.get(prefix + k) for k in blk.state_dict().keys()}
        blk.load_state_dict(sd, assign=True)
        if self.idx == 0 and os.environ.get("H3_REF_TRACE_IN"):
            pre = os.environ["H3_REF_TRACE_IN"]
            hs = args[0] if args else kwargs.get("hidden_states")
            hp = hs[0] if hs.dim() == 3 else hs
            np.ascontiguousarray(hp.detach().float().cpu().numpy()).tofile(pre + "_hidden.f32")
            te = kwargs.get("timestep_embedding")
            if te is not None:
                np.ascontiguousarray(te.detach().float().cpu().numpy().reshape(-1)).tofile(pre + "_temb.f32")
            ci = kwargs.get("combined_indices")
            if ci is not None:
                torch.as_tensor(ci).detach().cpu().numpy().tofile(pre + "_slots.i64")
            rc = kwargs.get("rope_cache")
            if rc is not None:
                # rope_cache is ONE combined [S, 96] = cat(cos[:48], sin[:48]); the block splits it
                # itself (_apply_rope_qk), so the second element is None -- assuming a (cos, sin)
                # tuple here raised AttributeError on None.
                c = rc[0] if isinstance(rc, (tuple, list)) else rc
                np.ascontiguousarray(c.detach().float().cpu().numpy().reshape(-1)).tofile(pre + "_rope.f32")
                if isinstance(rc, (tuple, list)) and len(rc) > 1 and rc[1] is not None:
                    np.ascontiguousarray(rc[1].detach().float().cpu().numpy().reshape(-1)).tofile(pre + "_sin.f32")
            print(f"[oracle] block-0 input dumped -> {pre}*", flush=True)
        out = blk(*args, **kwargs)
        trace = os.environ.get("H3_REF_TRACE")
        if trace:
            t = out[0] if out.dim() == 3 else out
            t.detach().float().cpu().numpy().astype(np.float32).tofile(trace, sep="") if False else None
            with open(trace, "ab") as fh:
                fh.write(np.ascontiguousarray(t.detach().float().cpu().numpy()).tobytes())
        del blk, sd
        gc.collect()
        return out


def main():
    fields = minimax_h3_packed_sequence_t2va(
        text_len=TEXT_LEN, latent_t=LATENT_T, latent_h=LATENT_H, latent_w=LATENT_W,
        audio_t=AUDIO_T, audio_channel=2,
    )
    seq_len = int(fields["seq_len"])
    used = int(fields["used_len"])
    print(f"packed: seq_len {seq_len} (used {used}), video {fields['img_pos'].numel()}, "
          f"audio {fields['audio_pos'].numel()}, text {fields['text_pos'].numel()}", flush=True)

    ck = Ckpt(CKPT)
    cfg = MiniMaxH3DiTConfig(adaln_curve_grid=1025, time_embed_dim=8)
    model = MiniMaxH3DiTModel(cfg, dtype=torch.float32, device="meta")
    model.eval()

    resident = {k: ck.get(k) for k in model.state_dict().keys() if not k.startswith("blocks.")}
    nbytes = sum(v.numel() * 4 for v in resident.values())
    print(f"resident model-level tensors: {len(resident)} / {nbytes / 2**30:.2f} GB fp32", flush=True)
    model.load_state_dict(resident, strict=False, assign=True)
    del resident
    gc.collect()

    nlayers = cfg.num_layers
    model.blocks = torch.nn.ModuleList([StreamedBlock(i, cfg, ck) for i in range(nlayers)])
    print(f"streaming {nlayers} blocks", flush=True)

    x = torch.zeros(1, seq_len, cfg.video_patch_dim)
    audio_x = torch.zeros(1, seq_len, cfg.audio_latents_dim)
    g = torch.Generator().manual_seed(1234)
    x[0, fields["img_pos"]] = torch.randn(int(fields["img_pos"].numel()), cfg.video_patch_dim, generator=g)
    audio_x[0, fields["audio_pos"]] = torch.randn(int(fields["audio_pos"].numel()), cfg.audio_latents_dim, generator=g)

    prompt = torch.from_numpy(
        np.fromfile("build/_dummy_text5120.f32", dtype=np.float32, offset=8).reshape(TEXT_LEN, 5120).copy()
    )

    kw = dict(
        x=x,
        audio_x=audio_x,
        img_position_ids=fields["img_position_ids"].unsqueeze(0),
        unique_timesteps=torch.tensor([TIMESTEP], dtype=torch.float32),
        # inverse_indices is the TIMESTEP index per row, not the modality: the model forms the
        # AdaLN slot itself as inverse_indices * ADALN_MODALITY_COUNT + token_tags (_impl.py:1592),
        # and validates the value against len(unique_timesteps) -- so with one timestep it must be 0.
        inverse_indices=torch.zeros(seq_len, dtype=torch.long),
        update_mask=fields["update_mask"],
        update_audio_mask=fields["audio_update_mask"],
        token_tags=fields["token_tags"],
        prompt_embeds=prompt,
        refined_prompt_embeds_length=None,  # None => the model refines 5120 -> 5376 itself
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

    # Inputs dumped too: the C harness must be fed the exact same tensors, or a mismatch proves nothing.
    x[0].numpy().tofile(f"{OUT}_x.f32")
    audio_x[0].numpy().tofile(f"{OUT}_audio_x.f32")
    prompt.numpy().tofile(f"{OUT}_prompt.f32")
    fields["img_position_ids"].numpy().tofile(f"{OUT}_pos.f32")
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
