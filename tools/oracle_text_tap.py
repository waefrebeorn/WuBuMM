"""Textenc oracle: production Qwen3-VL-32B layer50 tap via transformers (CPU bf16).

Loads the SAME quanto-int8 checkpoint our C encoder uses, dequantizes per-channel
(W = int8 * scale), runs Qwen3VLTextModel with final norm replaced by Identity
(truncated-tap semantics, matching Wan2GP MiniMaxH3TextEncoder), and writes the
[seq, 5120] f32 tap + token ids for cosine comparison against the C encoder.

Usage: python oracle_text_tap.py "<prompt>" <out.rawbin>
Run with the Wan2GP venv python (has transformers + torch).
"""
import json
import struct
import sys

import torch
from transformers import AutoTokenizer  # fully import transformers BEFORE the mmgp stub (its lazy loader trips on stubs)
sys.path.insert(0, r"D:/code/Wan2GP")
# Stub mmgp BEFORE importing Wan2GP modules: its allocator hooks segfault on meta-tensor
# construction + CPU dequant in this venv (exit 139 within the first 200 tensors).
# PEP 562 __getattr__ makes any missed attribute loud instead of silently mock-shaped.
import types as _types


class _Stub:
    """Universal no-op: callable, attribute-chaining, falsy. mmgp hooks are inert for a CPU oracle forward."""
    def __call__(self, *a, **k):
        return None

    def __getattr__(self, _a):
        return _Stub()

    def __bool__(self):
        return False


for _n in ("mmgp", "mmgp.cuda_graphs", "mmgp.offload"):
    _m = _types.ModuleType(_n)
    _m.__path__ = []  # package marker: `from mmgp import cuda_graphs, offload` needs it
    _m.__getattr__ = lambda attr: _Stub()
    sys.modules[_n] = _m
sys.modules["mmgp"].cuda_graphs = sys.modules["mmgp.cuda_graphs"]
sys.modules["mmgp"].offload = sys.modules["mmgp.offload"]
from safetensors import safe_open
from models.ideogram4.qwen3_vl_configuration import Qwen3VLTextConfig
from models.ideogram4.qwen3_vl_transformers import Qwen3VLTextModel

CKPT_DIR = r"D:/code/Wan2GP/ckpts/Qwen3-VL-32B-Instruct"
CKPT = CKPT_DIR + r"/Qwen3-VL-32B-Instruct-layer50_quanto_bf16_int8.safetensors"


def main():
    prompt = sys.argv[1]
    out_path = sys.argv[2]
    torch.set_num_threads(16)

    with open(CKPT_DIR + r"/config.json") as fh:
        cfgj = json.load(fh)
    tc = dict(cfgj.get("text_config", {}))
    tc["num_hidden_layers"] = 50  # truncated checkpoint: 50 of 64 layers present
    text_cfg = Qwen3VLTextConfig(**tc)
    print(f"text_config: hidden={text_cfg.hidden_size} layers={text_cfg.num_hidden_layers} "
          f"heads={text_cfg.num_attention_heads} kv={text_cfg.num_key_value_heads} "
          f"hd={text_cfg.head_dim} inter={text_cfg.intermediate_size} rope_theta={text_cfg.rope_theta}",
          flush=True)

    with torch.device("meta"):
        model = Qwen3VLTextModel(text_cfg)
    model.norm = torch.nn.Identity()  # truncated tap: no final RMSNorm (Wan2GP _RawHiddenState)
    model.eval()
    print("model built (meta)", flush=True)

    params = dict(model.named_parameters())
    buffers = dict(model.named_buffers())
    loaded, missing = 0, []
    sd = {}
    with safe_open(CKPT, framework="pt", device="cpu") as f:
        keys = list(f.keys())
        for ki, k in enumerate(keys):
            if ki % 200 == 0:
                print(f"  loading {ki}/{len(keys)}", flush=True)
            if k.endswith(".weight._data"):
                base = k[: -len("._data")]                       # ...weight
                sk = base + "._scale"
                tgt = base[len("language_model."):] if base.startswith("language_model.") else base
                if tgt in params:
                    w = f.get_tensor(k).to(torch.float32) * f.get_tensor(sk).to(torch.float32)
                    sd[tgt] = w.to(params[tgt].dtype)
                    loaded += 1
                else:
                    missing.append(tgt)
            elif k.endswith("._scale") or k.endswith(".input_scale") or k.endswith(".output_scale"):
                continue
            else:
                tgt = k[len("language_model."):] if k.startswith("language_model.") else k
                if tgt in params:
                    t = f.get_tensor(k)
                    sd[tgt] = t.to(params[tgt].dtype)
                    loaded += 1
                elif tgt in buffers:
                    sd[tgt] = f.get_tensor(k).to(buffers[tgt].dtype)
                    loaded += 1
                elif tgt.startswith("norm."):
                    continue  # final norm intentionally unused (Identity)
                else:
                    missing.append(tgt)
    res = model.load_state_dict(sd, strict=False, assign=True)
    del sd
    print(f"loaded {loaded} tensors; missing={list(res.missing_keys)[:8]} unexpected={list(res.unexpected_keys)[:8]}", flush=True)
    print(f"skipped (no such param): {sorted(set(missing))[:8]}", flush=True)

    tok = AutoTokenizer.from_pretrained(CKPT_DIR)
    ids = tok(prompt, add_special_tokens=False)["input_ids"]
    print(f"token ids ({len(ids)}): {ids}", flush=True)

    input_ids = torch.tensor([ids], dtype=torch.long)
    with torch.no_grad():
        embeds = model.embed_tokens(input_ids)
        out = model(inputs_embeds=embeds, position_ids=None, visual_pos_masks=None,
                    deepstack_visual_embeds=None, use_cache=False)
    tap = out.last_hidden_state[0].to(torch.float32)
    print(f"tap shape {tuple(tap.shape)} rms={tap.pow(2).mean().sqrt().item():.4f}", flush=True)
    tap.numpy().tofile(out_path)
    with open(out_path + ".ids.json", "w") as fh:
        json.dump(ids, fh)
    print(f"wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
