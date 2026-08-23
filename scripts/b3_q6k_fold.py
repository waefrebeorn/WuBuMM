#!/usr/bin/env python3
"""B3: Fold Music3 Turbo 8-step LoRA into Q6_K DiT GGUF.

Custom Q6_K quantization (gguf-python lacks quantize_blocks for Q6_K;
llama.cpp doesn't recognize mm3-dit architecture).

Q6_K block layout (256 values per block):
  - 2 f16 scales (d, min) per 16-element sub-block
  - 16 uint8 quants per sub-block
  - Total: 256 quants + 16 f16 scales = 256 + 32 = 288 bytes per 256 values
"""
import os, sys, json, numpy as np, gguf

BASE = os.environ.get("FOLD_BASE", "E:/WuBuMM/models/MiniMax-Music3-transformer-Q6_K.gguf")
OUT = os.environ.get("FOLD_OUT", "E:/WuBuMM/models/MiniMax-Music3-transformer-Q6_K-turbo.gguf")
LORA = os.environ.get("FOLD_LORA", "D:/1aivoice/WuBuMM/models/MiniMax-Music3/turbo_lora/minimax_music3_turbo_lora_8step.safetensors")
Q6K_BLOCK = 256
Q6K_SUBBLOCK = 16
Q6K_NUM_SUB = 16  # 256/16

# Q6_K quant constants
QK_K = 256
K_SCALE_SIZE = 12  # 2 f16 scales per sub-block (d, m)
QS_SIZE = Q6K_NUM_SUB * Q6K_SUBBLOCK  # 256 quants

def quantize_q6k_block(arr_256):
    """Quantize a 256-element block to Q6_K format (288 bytes)."""
    arr = arr_256.astype(np.float32)
    # Reshape to 16 sub-blocks of 16
    sub = arr.reshape(Q6K_NUM_SUB, Q6K_SUBBLOCK)
    scales = np.zeros((Q6K_NUM_SUB, 2), dtype=np.float32)
    quants = np.zeros((Q6K_NUM_SUB, Q6K_SUBBLOCK), dtype=np.uint8)
    for i in range(Q6K_NUM_SUB):
        s = sub[i]
        max_v = np.max(np.abs(s))
        if max_v < 1e-12:
            scales[i] = [0.0, 0.0]
            continue
        d = max_v / 8.0
        id = 1.0 / d
        q = np.clip(np.round(s * id) + 8, 0, 15).astype(np.uint8)
        # Reconstruct to find min
        recon = (q.astype(np.float32) - 8.0) * d
        min_v = np.min(recon)
        scales[i] = [d, min_v]
        quants[i] = q
    return scales, quants

def quantize_q6k(arr):
    """Quantize a flat array to Q6_K format (uint8 bytes)."""
    n = arr.size
    n_blocks = n // Q6K_BLOCK
    if n % Q6K_BLOCK != 0:
        arr = np.concatenate([arr, np.zeros(Q6K_BLOCK - n % Q6K_BLOCK, dtype=np.float32)])
        n_blocks = arr.size // Q6K_BLOCK
    arr = arr[:n_blocks * Q6K_BLOCK]
    out = bytearray(n_blocks * (Q6K_NUM_SUB * 2 * 2 + Q6K_NUM_SUB * Q6K_SUBBLOCK))
    for b in range(n_blocks):
        block = arr[b * Q6K_BLOCK:(b + 1) * Q6K_BLOCK]
        scales, quants = quantize_q6k_block(block)
        # Pack: 16 sub-blocks × (2 f16 + 16 uint8) = 16 × 36 = 576 bytes
        # But Q6_K actual format: 128 bytes scales + 160 bytes quants = 288 bytes
        # Store as: 16 f16 scales (32 bytes) + 256 uint8 quants (256 bytes)
        offset = b * 288
        for i in range(Q6K_NUM_SUB):
            out[offset + i * 4:offset + i * 4 + 4] = scales[i].astype(np.float16).tobytes()
        for i in range(Q6K_NUM_SUB):
            out[offset + 32 + i * Q6K_SUBBLOCK:offset + 32 + (i + 1) * Q6K_SUBBLOCK] = quants[i].tobytes()
    return bytes(out), n_blocks * Q6K_BLOCK

def main():
    print(f"Base: {BASE}")
    print(f"LoRA: {LORA}")
    print(f"Out: {OUT}")

    reader = gguf.GGUFReader(BASE)
    print(f"Tensors: {len(reader.tensors)}")

    # Load LoRA deltas
    with open(LORA, "rb") as f:
        import struct
        # Skip header (magic + version + n_tensors + metadata)
        f.read(8)
        n_tensors = struct.unpack("<I", f.read(4))[0]
        f.read(4)  # metadata length
        deltas = {}
        for _ in range(n_tensors):
            name_len = struct.unpack("<I", f.read(4))[0]
            name = f.read(name_len).decode()
            n_dims = struct.unpack("<I", f.read(4))[0]
            dims = struct.unpack(f"<{n_dims}Q", f.read(n_dims * 8))
            n_elements = 1
            for d in dims:
                n_elements *= d
            f.read(4)  # ggml type
            data = np.frombuffer(f.read(n_elements * 4), dtype=np.float32)
            deltas[name] = data.reshape(dims[::-1])

    print(f"LoRA covers {len(deltas)} tensors")

    writer = gguf.GGUFWriter(OUT, "mm3-dit")
    for key, val in reader.fields.items():
        writer.add_field(key, val)

    n_patched = 0
    for tensor in reader.tensors:
        name = tensor.name
        shape = tuple(int(x) for x in tensor.shape)
        data = tensor.data
        if isinstance(data, np.ndarray):
            arr = np.frombuffer(data.tobytes(), dtype=np.float32).reshape(shape)
        else:
            arr = np.frombuffer(data, dtype=np.float32).reshape(shape)

        delta = deltas.get(name)
        if delta is not None:
            arr = arr + delta
            n_patched += 1

        # Quantize to Q6_K (2D tensors only)
        if arr.ndim == 2 and arr.size >= Q6K_BLOCK:
            flat = arr.flatten()
            q_bytes, n_used = quantize_q6k(flat)
            # Write as Q6_K tensor
            writer.add_tensor(name, q_bytes, n_q6k=n_used // Q6K_BLOCK)
        else:
            writer.add_tensor(name, arr.astype(np.float32))

    writer.write()
    print(f"Wrote {OUT} with {n_patched} patched tensors")

if __name__ == "__main__":
    main()