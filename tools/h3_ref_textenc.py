"""h3_ref_textenc.py — TRUE per-token reference conditioning for MiniMax-H3.

Why the existing runners cannot be the reference:

  tools/encode_text_llama.py   uses llm.embed(prompt)  -> llama.cpp POOLS the sequence,
  tools/encode_prompt_v2.py    does embedding.mean(dim=1) -> mean over tokens.

Both collapse [T, 5120] to a single vector. H3 conditioning is the per-token, UNNORMALISED
hidden state after layer 50 - comfy/text_encoders/minimax.py:

    "The conditioning is the unnormalized hidden state after LM layer 50 (the converted
     checkpoint is truncated there, so this is simply the last-layer output with no final norm)."

so a pooled vector cannot represent it. This script asks llama.cpp for per-token embeddings and
saves them in the engine's own format, which makes it a like-for-like reference for
build/text_embeds_raw.bin (the Plato's Key approximation, cos 0.911 on its training corpus).

The GGUF on disk is the truncated-at-50 conversion, so the model's final layer IS layer 50 and
there is no final norm to strip.

Usage:
    python tools/h3_ref_textenc.py "<prompt>" [out.bin] [--gguf path] [--threads N]

Runs on CPU (n_gpu_layers=0): 14.6 GB resident, minutes not seconds, so it is an offline
reference generator, not a request-path component.
"""
import argparse
import os
import sys

import numpy as np

GGUF = "D:/code/Wan2GP/ckpts/Qwen3-VL-32B-Instruct/qwen3vl-32B-MiniMax-H3-Q4_K_M.gguf"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prompt")
    ap.add_argument("out", nargs="?", default="build/text_embeds_ref.bin")
    ap.add_argument("--gguf", default=GGUF)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--meta", default=None, help="meta path (default: <out>_meta.txt)")
    a = ap.parse_args()

    if not os.path.exists(a.gguf):
        print(f"ERROR: {a.gguf} not found", file=sys.stderr)
        return 1

    from llama_cpp import Llama
    try:
        from llama_cpp import LLAMA_POOLING_TYPE_NONE
    except ImportError:
        LLAMA_POOLING_TYPE_NONE = 2          # llama_pooling_type enum value
    print(f"loading {a.gguf} (CPU, {a.threads} threads)")
    llm = Llama(model_path=a.gguf, n_ctx=2048, n_gpu_layers=0,
                embedding=True, verbose=False, n_threads=a.threads)

    print("encoding (pooling NONE: per-token states)")
    try:
        emb = llm.embed(a.prompt, pooling_type=LLAMA_POOLING_TYPE_NONE)
    except TypeError:
        print("ERROR: this llama-cpp-python build does not accept pooling_type, so it can only "
              "return a POOLED vector - unusable as H3 conditioning. Upgrade llama-cpp-python.",
              file=sys.stderr)
        return 2

    v = np.asarray(emb, dtype=np.float32)
    if v.ndim == 1:
        print(f"ERROR: got a [{v.size}] vector, not per-token states - pooling was still applied.",
              file=sys.stderr)
        return 3
    if v.ndim == 3:
        v = v[0]

    print(f"shape {v.shape}  rms {np.sqrt((v ** 2).mean()):.4f}  "
          f"range [{v.min():.4f}, {v.max():.4f}]")
    print("  (engine expectation: unnormalised layer-50 scale, rms ~13; "
          "a pooled vector or rms ~1 means the wrong space)")

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    v.astype(np.float32).tofile(a.out)
    meta = a.meta or (a.out + "_meta.txt")
    with open(meta, "w", newline="\n") as f:
        f.write(f"shape={v.shape[0]}x{v.shape[1]}\ndtype=float32\n")
    print(f"wrote {a.out} and {meta}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
