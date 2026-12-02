# Why the prompt never steered: the text model is a ComfyUI GGUF, not a llama.cpp GGUF

## What was tried

`llama-cpp-python` has no wheel for this platform (`pip install --only-binary :all:` -> "from versions: none"),
so llama.cpp was built from source (cmake 4.4.2 + MSVC, `BUILD_EXIT=0`) and `llama-embedding.exe` was used
directly with the documented flags:

    llama-embedding -m <gguf> --pooling none --embd-normalize -1 -c 2048 -p "<prompt>"

Both flags are required and both were verified present in `--help` (`--embd-normalize N` default **2**, `-1`=none).

## What happened

    error loading model hyperparameters: key not found in model: qwen3vl.context_length

Supplying it explicitly moved the error to the next key:

    --override-kv qwen3vl.context_length=int:32768
    error loading model hyperparameters: key not found in model: qwen3vl.embedding_length

## Why

A GGUF header parse of `qwen3vl-32B-MiniMax-H3-Q4_K_M.gguf` (14,576,977,888 B) gives:

    magic GGUF, version 3, 902 tensors, 113 key/value pairs
    general.architecture = qwen3vl
    key prefixes: { 'general': 4, 'comfy': 109 }

**Every** non-general key is `comfy.gguf.orig_shape.*`. There are **no `qwen3vl.*` hyperparameter keys at all** -
no `block_count`, no `embedding_length`, no `attention.head_count`, no `rope.*`, no `context_length`.

This is a **ComfyUI-exported** GGUF. ComfyUI's loader derives shapes from `comfy.gguf.orig_shape` plus the tensor
dimensions, so the file works there and is missing everything llama.cpp requires. `--override-kv` cannot rescue
it: the missing set is a dozen keys of architecture geometry, not one.

## What this means

The reference text encoder cannot be run from this file with any llama.cpp build. So the project's conditioning
was never verifiable from this artifact - which is consistent with the recorded history that the text encoder sat
at cos 0.0009 and "the seed wrote the picture". The prompt did not steer because **there was never a working text
encoder behind it**, not because a kernel was wrong.

## The two honest ways forward

1. **A real llama.cpp-format Qwen3-VL-32B GGUF** (e.g. `Qwen/Qwen3-VL-32B-Instruct-GGUF`), converted with
   `convert_hf_to_gguf.py`. That has the `qwen3vl.*` keys and loads directly. Cost: roughly 20 GB of download and
   disk, against 18 GB free on C: - this needs a decision on where it lands.
2. **Go through ComfyUI's loader** for the conditioning step, since it is the only thing that understands
   `comfy.gguf.orig_shape`. That means installing ComfyUI, which is not present at any standard path on this box.

## Also worth knowing

The engine never runs a text LLM: `h3tc_cond_proj`/`h3tc_refine` consume a precomputed `[T, 5120]` float32 array
from `build/text_embeds_cond.bin` (or `raw.bin`) plus a `seq_len=N` meta file. So once *any* correct embedding
source exists, the swap needs no engine change.
