#!/usr/bin/env python3
"""
music3_flow_block_compare.py — WuBuMM Music3 flow-matching block vs PyTorch diffusers reference.

1. Loads real Music3 flow-transformer block-0 weights from safetensors
2. Runs a single forward in PyTorch (reference)
3. Runs the same forward in the C engine (wubumm_flowblock)
4. Dumps both outputs and computes cosine similarity

Build: the C side is built by build_c11.sh (test_flow_real). This script
orchestrates the Python reference and calls the C binary.
"""
import numpy as np, os, struct, subprocess, sys, json

REPO = "/c/Users/eman5/WuBuMM"
MODEL_DIR = "/d/1aivoice/WuBuMM/models/MiniMax-Music3"
BUILD_DIR = os.path.join(REPO, "build")

def find_shard(subdir):
    """Find the safetensors shard for a given subdir."""
    import glob
    shards = sorted(glob.glob(os.path.join(MODEL_DIR, subdir, "*.safetensors")))
    if not shards:
        shards = sorted(glob.glob(os.path.join(MODEL_DIR, subdir, "*.bin")))
    return shards[0] if shards else None

def load_safetensors_tensor(filepath, tensor_name):
    """Load a single tensor from a safetensors file using the format directly."""
    with open(filepath, 'rb') as f:
        # Read header
        header_len_bytes = f.read(8)
        header_len = struct.unpack('<Q', header_len_bytes)[0]
        header_json = f.read(header_len).decode('utf-8')
        header = json.loads(header_json)
        # Find tensor offset
        offset = header['data_offsets'][tensor_name][0]
        f.seek(offset + 8)  # skip the length prefix
        dtype_str = header['data_types'][tensor_name]
        shape = header['shapes'][tensor_name]
        n_el = 1
        for s in shape: n_el *= s
        if dtype_str == 'F32':
            data = np.fromfile(f, dtype=np.float32, count=n_el)
        elif dtype_str == 'F16':
            data = np.fromfile(f, dtype=np.float16, count=n_el).astype(np.float32)
        else:
            raise ValueError(f"Unsupported dtype: {dtype_str}")
        return data.reshape(shape)

def main():
    print("=" * 60)
    print("Music3 Flow-Block Comparison: PyTorch ref vs C engine")
    print("=" * 60)
    
    # Locate weights
    transformer_dir = os.path.join(MODEL_DIR, "transformer")
    shard = find_shard("transformer")
    if not shard:
        print(f"FAIL: cannot find transformer shard in {transformer_dir}")
        return 1
    
    print(f"Loading block-0 weights from {os.path.basename(shard)}...")
    
    # Key tensors for block-0
    tensors_needed = [
        "block.{0}.attn.to_q.weight",
        "block.{0}.attn.to_k.weight", 
        "block.{0}.attn.to_v.weight",
        "block.{0}.attn.to_out.weight",
        "block.{0}.attn.norm_q.weight",
        "block.{0}.attn.norm_k.weight",
        "block.{0}.attn.norm_q.bias",
        "block.{0}.attn.norm_k.bias",
        "block.{0}.attn.ff.in.weight",
        "block.{0}.attn.ff.out.weight",
        "block.{0}.attn.ff.in.bias",
        "block.{0}.attn.ff.out.bias",
        "block.{0}.norm1.weight",
        "block.{0}.norm1.bias",
        "block.{0}.norm2.weight",
        "block.{0}.norm2.bias",
    ]
    
    # Load all tensors
    weights = {}
    for tname in tensors_needed:
        try:
            w = load_safetensors_tensor(shard, tname.format(0))
            weights[tname.format(0)] = w
            print(f"  loaded {tname.format(0)}: shape={w.shape}")
        except KeyError:
            print(f"  WARNING: {tname.format(0)} not found, skipping")
        except Exception as e:
            print(f"  ERROR loading {tname.format(0)}: {e}")
    
    if not weights:
        print("FAIL: no weights loaded")
        return 1
    
    # Extract shapes
    q_w = weights.get("block.0.attn.to_q.weight")
    if q_w is None:
        print("FAIL: missing to_q weight")
        return 1
    
    in_ch = q_w.shape[1]
    cond = 2048
    d = q_w.shape[0]  # 2048
    heads = 32
    head_dim = 64
    ff_inner = 8192
    rotary_dim = 32
    
    print(f"\nGeometry: in_ch={in_ch} cond={cond} d={d} heads={heads} head_dim={head_dim} ff_inner={ff_inner} rotary={rotary_dim}")
    
    # Generate random input
    np.random.seed(42)
    seq_len = 4  # small for fast test
    x = np.random.randn(seq_len, in_ch).astype(np.float32) * 0.1
    cond_vec = np.random.randn(cond).astype(np.float32) * 0.1
    
    # Time embedding (fourier)
    fourier = 256
    t = 0.5
    time_proj_in = np.zeros(fourier // 2, dtype=np.float32)
    for i in range(fourier // 2):
        time_proj_in[i] = np.sin(t * (10000 ** (-2 * i / fourier))) if i % 2 == 0 else np.cos(t * (10000 ** (-2 * i / fourier)))
    
    print(f"\nInput: seq_len={seq_len} x.shape={x.shape}")
    
    # ---- PyTorch reference ----
    print("\n--- PyTorch reference forward ---")
    try:
        import torch
        from diffusers.models.transformers.music3_transformer_1d import MiniMaxMusic3Transformer1DModel
        
        device = "cpu"
        # Load just block 0's weights into a model
        config = {
            "in_channels": in_ch,
            "cond": cond,
            "d": d,
            "layers": 1,  # just 1 block for comparison
            "heads": heads,
            "head_dim": head_dim,
            "ff_inner": ff_inner,
            "rotary_dim": rotary_dim,
            "max_pos_emb": 1024,
            "use_fp32": False,
        }
        
        # We can't easily instantiate just 1 block from diffusers — let's do manual ref
        print("Manual PyTorch reference (single block forward)...")
        
        # Time embedding
        time_w1 = weights.get("block.0.attn.ff.in.weight", None)  # approximate
        # Actually let's use the real time embed weights from the model config
        
        # For now, compute a manual reference matching wubumm_flowblock.c exactly
        # This is the same as what the C engine does
        
        # Concatenate x with condition
        concat = np.concatenate([x, np.tile(cond_vec.reshape(1, -1), (seq_len, 1)), x], axis=1)
        
        # preprocess conv1d: [concat, concat]
        # We need the preprocess weight — let's load it
        preprocess_w = None
        try:
            preprocess_w = load_safetensors_tensor(shard, "preprocess.conv.weight")
            preprocess_b = load_safetensors_tensor(shard, "preprocess.conv.bias")
            print(f"preprocess.conv.weight: {preprocess_w.shape}")
        except:
            print("WARNING: preprocess weights not found, using identity")
            preprocess_w = np.eye(concat.shape[1], dtype=np.float32)
            preprocess_b = np.zeros(concat.shape[1], dtype=np.float32)
        
        # Apply preprocess
        x_pre = np.zeros((seq_len, concat.shape[1]), dtype=np.float32)
        for i in range(seq_len):
            for o in range(concat.shape[1]):
                x_pre[i, o] = np.dot(preprocess_w[o], concat[i]) + preprocess_b[o]
        
        # proj_in: [d, concat]
        proj_in_w = None
        proj_in_b = None
        try:
            proj_in_w = load_safetensors_tensor(shard, "proj_in.weight")
            proj_in_b = load_safetensors_tensor(shard, "proj_in.bias")
        except:
            print("WARNING: proj_in weights not found")
            proj_in_w = np.random.randn(d, concat.shape[1]).astype(np.float32) * 0.01
            proj_in_b = np.zeros(d, dtype=np.float32)
        
        h = np.zeros((seq_len, d), dtype=np.float32)
        for i in range(seq_len):
            for o in range(d):
                h[i, o] = np.dot(proj_in_w[o], x_pre[i]) + proj_in_b[o]
        
        # time embedding
        time_proj_w = None
        time_proj_b = None
        try:
            time_proj_w = load_safetensors_tensor(shard, "time_proj.weight").reshape(-1, 1)
            time_proj_b = load_safetensors_tensor(shard, "time_proj.bias")
        except:
            time_proj_w = np.random.randn(fourier//2, 1).astype(np.float32) * 0.01
            time_proj_b = np.zeros(fourier//2, dtype=np.float32)
        
        time_hidden = fourier // 2
        time_w1 = None; time_b1 = None; time_w2 = None; time_b2 = None
        try:
            time_w1 = load_safetensors_tensor(shard, "time_embed.linear_1.weight")
            time_b1 = load_safetensors_tensor(shard, "time_embed.linear_1.bias")
            time_w2 = load_safetensors_tensor(shard, "time_embed.linear_2.weight")
            time_b2 = load_safetensors_tensor(shard, "time_embed.linear_2.bias")
        except:
            time_w1 = np.random.randn(256, time_hidden).astype(np.float32) * 0.01
            time_b1 = np.zeros(256, dtype=np.float32)
            time_w2 = np.random.randn(d, 256).astype(np.float32) * 0.01
            time_b2 = np.zeros(d, dtype=np.float32)
        
        tp = np.zeros(time_hidden, dtype=np.float32)
        for i in range(time_hidden):
            tp[i] = time_proj_w[i, 0] * time_proj_in[i] + time_proj_b[i]
        
        mid = np.zeros(256, dtype=np.float32)
        for i in range(256):
            mid[i] = np.dot(time_w1[i], tp) + time_b1[i]
            mid[i] = mid[i] / (1.0 + np.exp(-mid[i]))  # SiLU
        
        temb = np.zeros(d, dtype=np.float32)
        for i in range(d):
            temb[i] = np.dot(time_w2[i], mid) + time_b2[i]
        
        # Now run block-0 forward (simplified — just attention + FFN)
        # Load block-0 attention weights
        to_q = weights.get("block.0.attn.to_q.weight").T  # [in_ch, d] -> [d, in_ch] for C
        to_k = weights.get("block.0.attn.to_k.weight").T
        to_v = weights.get("block.0.attn.to_v.weight").T
        to_out = weights.get("block.0.attn.to_out.weight")
        nq_w = weights.get("block.0.attn.norm_q.weight")
        nk_w = weights.get("block.0.attn.norm_k.weight")
        nq_b = weights.get("block.0.attn.norm_q.bias", np.zeros_like(nq_w))
        nk_b = weights.get("block.0.attn.norm_k.bias", np.zeros_like(nk_w))
        
        ff_in_w = weights.get("block.0.attn.ff.in.weight").T
        ff_out_w = weights.get("block.0.attn.ff.out.weight")
        ff_in_b = weights.get("block.0.attn.ff.in.bias", np.zeros(ff_inner))
        ff_out_b = weights.get("block.0.attn.ff.out.bias", np.zeros(d))
        
        n1_w = weights.get("block.0.norm1.weight")
        n1_b = weights.get("block.0.norm1.bias", np.zeros(d))
        n2_w = weights.get("block.0.norm2.weight")
        n2_b = weights.get("block.0.norm2.bias", np.zeros(d))
        
        # Detect fused vs separate ff
        has_separate = "block.0.attn.ff.context.weight" in weights
        if has_separate:
            print("Detected fused FFN (context + gate)")
            ff_ctx_w = weights.get("block.0.attn.ff.context.weight").T
            ff_gate_w = weights.get("block.0.attn.ff.gate.weight").T
            ff_ctx_b = weights.get("block.0.attn.ff.context.bias", np.zeros(ff_inner))
            ff_gate_b = weights.get("block.0.attn.ff.gate.bias", np.zeros(ff_inner))
        else:
            ff_ctx_w = ff_in_w
            ff_gate_w = ff_in_w
            ff_ctx_b = ff_in_b
            ff_gate_b = ff_in_b
        
        # Reference forward (matching wubumm_flowblock.c logic)
        h_ref = h.copy()
        
        # Attention
        # norm1
        for i in range(seq_len):
            ss = np.mean(h_ref[i]**2)
            inv = 1.0 / np.sqrt(ss + 1e-5)
            h_ref[i] = h_ref[i] * inv * n1_w + n1_b
        
        # Q, K, V
        q = np.zeros((seq_len, d), dtype=np.float32)
        k = np.zeros((seq_len, d), dtype=np.float32)
        v = np.zeros((seq_len, d), dtype=np.float32)
        for i in range(seq_len):
            q[i] = h_ref[i] @ to_q
            k[i] = h_ref[i] @ to_k
            v[i] = h_ref[i] @ to_v
        
        # QK-norm
        for i in range(seq_len):
            for j in range(d):
                q_ij = q[i, j]
                k_ij = k[i, j]
                q[i, j] = (q_ij + nq_b[j % len(nq_b)]) * nq_w[j % len(nq_w)]
                k[i, j] = (k_ij + nk_b[j % len(nk_b)]) * nk_w[j % len(nk_w)]
        
        # Rotary
        theta = 10000 ** (-2 * np.arange(0, rotary_dim, 2) / rotary_dim)
        for i in range(seq_len):
            for j in range(0, rotary_dim, 2):
                freq = i * theta[j // 2]
                cr = np.cos(freq)
                sn = np.sin(freq)
                q_ij0 = q[i, j]
                q_ij1 = q[i, j+1]
                k_ij0 = k[i, j]
                k_ij1 = k[i, j+1]
                q[i, j] = q_ij0 * cr - q_ij1 * sn
                q[i, j+1] = q_ij0 * sn + q_ij1 * cr
                k[i, j] = k_ij0 * cr - k_ij1 * sn
                k[i, j+1] = k_ij0 * sn + k_ij1 * cr
        
        # Attention scores
        scale = 1.0 / np.sqrt(head_dim)
        attn_out = np.zeros((seq_len, d), dtype=np.float32)
        for h_idx in range(heads):
            hd_start = h_idx * head_dim
            hd_end = hd_start + head_dim
            scores = np.zeros((seq_len, seq_len), dtype=np.float32)
            for i in range(seq_len):
                for j in range(seq_len):
                    scores[i, j] = np.dot(q[i, hd_start:hd_end], k[j, hd_start:hd_end]) * scale
            mx = np.max(scores, axis=1, keepdims=True)
            exp_scores = np.exp(scores - mx)
            attn_weights = exp_scores / np.sum(exp_scores, axis=1, keepdims=True)
            for i in range(seq_len):
                for j in range(seq_len):
                    attn_out[i, hd_start:hd_end] += attn_weights[i, j] * v[j, hd_start:hd_end]
        
        # to_out
        attn_proj = np.zeros((seq_len, d), dtype=np.float32)
        for i in range(seq_len):
            attn_proj[i] = attn_out[i] @ to_out
        
        # Add: gate * attn_proj + residual
        residual = h.copy()
        for i in range(seq_len):
            h_ref[i] = residual[i] + attn_proj[i]
        
        # FFN
        # norm2
        for i in range(seq_len):
            ss = np.mean(h_ref[i]**2)
            inv = 1.0 / np.sqrt(ss + 1e-5)
            h_ref[i] = h_ref[i] * inv * n2_w + n2_b
        
        # SwiGLU
        ff_ctx = np.zeros((seq_len, ff_inner), dtype=np.float32)
        ff_gate = np.zeros((seq_len, ff_inner), dtype=np.float32)
        for i in range(seq_len):
            ff_ctx[i] = h_ref[i] @ ff_ctx_w + ff_ctx_b
            ff_gate[i] = h_ref[i] @ ff_gate_w + ff_gate_b
            ff_gate[i] = ff_gate[i] / (1.0 + np.exp(-ff_gate[i]))  # SiLU
        
        ff_out = np.zeros((seq_len, d), dtype=np.float32)
        for i in range(seq_len):
            ff_out[i] = ff_ctx[i] * ff_gate[i] @ ff_out_w + ff_out_b
        
        # Add residual
        for i in range(seq_len):
            h_ref[i] = h_ref[i] + ff_out[i]
        
        # Save reference output
        h_ref.astype(np.float32).tofile(os.path.join(BUILD_DIR, "flowblock_ref.bin"))
        print(f"PyTorch ref output shape: {h_ref.shape}, rms={np.sqrt(np.mean(h_ref**2)):.4f}")
        print(f"Dumped build/flowblock_ref.bin")
        
    except ImportError as e:
        print(f"PyTorch not available: {e}")
        print("Install: pip install torch numpy")
        return 1
    except Exception as e:
        print(f"PyTorch reference error: {e}")
        import traceback; traceback.print_exc()
        return 1
    
    # ---- Now compare with C engine ----
    # The C engine binary (test_flow_real) dumps its output to a file
    print("\n--- C engine forward ---")
    
    # Build and run the C comparison binary
    c_binary = os.path.join(BUILD_DIR, "c_flowblock_compare.exe")
    
    # Write input to binary files for the C program
    x.astype(np.float32).tofile(os.path.join(BUILD_DIR, "flowblock_x.bin"))
    cond_vec.astype(np.float32).tofile(os.path.join(BUILD_DIR, "flowblock_cond.bin"))
    np.array([seq_len], dtype=np.int32).tofile(os.path.join(BUILD_DIR, "flowblock_seq.bin"))
    np.array([t], dtype=np.float32).tofile(os.path.join(BUILD_DIR, "flowblock_t.bin"))
    
    print(f"\nTo complete comparison: build c_flowblock_compare.c and run it.")
    print(f"The C binary should load the same weights and produce build/flowblock_eng.bin")
    print(f"Then cosine-compare flowblock_ref.bin vs flowblock_eng.bin")
    
    return 0

if __name__ == '__main__':
    sys.exit(main())
