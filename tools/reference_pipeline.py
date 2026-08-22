#!/usr/bin/env python3
"""
reference_pipeline.py — Run Music3 pipeline step by step, saving ALL intermediate
values to binary files for C cross-checking.

This is the "ground truth" implementation. Each stage's output is saved so we can
verify our C implementation produces identical results.

STAGES:
1. Tokenization → 01_tokens.bin
2. LLM prefill → 02_llm_prefill_hidden.bin (last hidden state after processing prompt)
3. LLM autoregressive generation → 03_frame_hiddens.bin (per-frame fused hidden states)
4. Condition encoder → 04_condition.bin (projected conditioning)
5. Flow matching → (weights only, too slow on CPU)
6. Vocoder → (weights only)
"""
import os
import json
import time
import numpy as np

MODEL_DIR = r"D:/1aivoice/WuBuMM/models/MiniMax-Music3"
OUT_DIR = r"D:/WuBuMM_build/reference_outputs"

def save_tensor(tensor, name):
    """Save a tensor as raw F32 binary + shape file."""
    if hasattr(tensor, 'detach'):
        data = tensor.detach().float().cpu().numpy()
    else:
        data = np.array(tensor, dtype=np.float32)
    os.makedirs(OUT_DIR, exist_ok=True)
    data.astype(np.float32).tofile(os.path.join(OUT_DIR, name + '.bin'))
    with open(os.path.join(OUT_DIR, name + '.shape'), 'w') as f:
        f.write(','.join(str(s) for s in data.shape))
    print(f"  Saved {name}: shape={list(data.shape)} range=[{data.min():.4f}, {data.max():.4f}]")
    return data

def main():
    import torch
    from transformers import AutoTokenizer, Qwen3ForCausalLM
    from diffusers import MiniMaxMusic3RVQDepthDecoder, MiniMaxMusic3ConditionEncoder
    
    # ===== STAGE 1: Tokenization =====
    print("\n=== STAGE 1: Tokenization ===")
    tokenizer = AutoTokenizer.from_pretrained(f'{MODEL_DIR}/tokenizer')
    
    prompt = "Genre: acoustic pop. BPM: 96. Key: C major. Warm and intimate. Vocals: soft female lead. Arrangement: fingerpicked guitar."
    lyrics = """[verse]
Morning light filtering through the pine
Every quiet street is yours and mine
[chorus]
Softly the world begins to breathe"""
    
    # Music3 special token format
    IM_START, IM_END = "<|im_start|>", "<|im_end|>"
    CAPTION_START, CAPTION_END = "<|caption_start|>", "<|caption_end|>"
    LYRICS_START, LYRICS_END = "<|lyrics_start|>", "<|lyrics_end|>"
    AUDIO_START = "<|audio_start|>"
    
    text = f"{IM_START}{CAPTION_START}{prompt}{CAPTION_END}{LYRICS_START}{lyrics}{LYRICS_END}{IM_END}{AUDIO_START}"
    input_ids = tokenizer(text, return_tensors="pt")["input_ids"]
    print(f"Input tokens: {input_ids.shape[1]}, first 10: {input_ids[0, :10].tolist()}")
    save_tensor(input_ids, "01_tokens")
    
    # ===== STAGE 2: LLM Forward (prefill) =====
    print("\n=== STAGE 2: LLM Prefill ===")
    # Load in BF16 for speed, then cast to F32 for computation
    llm = Qwen3ForCausalLM.from_pretrained(f'{MODEL_DIR}/language_model', torch_dtype=torch.bfloat16, device_map='cpu')
    llm = llm.float()  # Cast to F32 for computation
    llm.eval()
    
    with torch.no_grad():
        outputs = llm.model(
            inputs_embeds=llm.model.embed_tokens(input_ids),
            use_cache=True, output_hidden_states=True, return_dict=True)
        last_hidden = outputs.last_hidden_state[:, -1]  # [1, 4096]
        past_kv = outputs.past_key_values
        # Dump per-layer hidden states (for C per-layer cross-check).
        hs = outputs.hidden_states  # tuple: [embed, layer0_out, ..., layer35_out]
        import os
        od = r"D:/WuBuMM_build/reference_outputs/per_layer"
        os.makedirs(od, exist_ok=True)
        for li, h in enumerate(hs):
            h[:, -1].detach().float().cpu().numpy().astype(np.float32).tofile(os.path.join(od, f"layer_{li:02d}.bin"))
        print(f"  Dumped {len(hs)} per-layer hidden states to {od}")
    
    print(f"LLM hidden state: shape={list(last_hidden.shape)}")
    save_tensor(last_hidden, "02_llm_prefill_hidden")
    
    # ===== STAGE 3: Autoregressive Semantic Generation =====
    print("\n=== STAGE 3: Autoregressive Generation ===")
    
    AUDIO_CODE_OFFSET = 151675
    SEMANTIC_VOCAB_SIZE = 16384
    AUDIO_END_TOKEN_ID = 151670
    AUDIO_CFG_TOKEN_ID = 151654
    
    rvq = MiniMaxMusic3RVQDepthDecoder.from_pretrained(f'{MODEL_DIR}/rvq_depth_decoder')
    rvq.eval()
    
    max_frames = 3
    generator = torch.Generator('cpu').manual_seed(42)
    
    vocab_mask = torch.ones(llm.config.vocab_size, dtype=torch.bool)
    vocab_mask[AUDIO_CODE_OFFSET:AUDIO_CODE_OFFSET + SEMANTIC_VOCAB_SIZE] = False
    vocab_mask[AUDIO_END_TOKEN_ID] = False
    
    frame_hiddens_list = []
    last_h = last_hidden  # [1, 4096]
    current_past_kv = past_kv
    
    for frame_idx in range(max_frames + 1):
        logits = llm.lm_head(last_h).float()
        logits = logits.masked_fill(vocab_mask, -float('inf'))
        
        values = torch.nan_to_num(logits, nan=-1e9, posinf=1e9, neginf=-1e9)
        threshold = torch.topk(values, 50, dim=-1).values[..., -1, None]
        values = values.masked_fill(values < threshold, -float('inf'))
        probs = torch.nan_to_num(torch.softmax(values, dim=-1), nan=0.0)
        probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-2)
        sampled = torch.multinomial(probs, 1, generator=generator).squeeze(-1)
        
        token_id = sampled.item()
        print(f"  Frame {frame_idx}: token={token_id}", end="")
        
        if token_id == AUDIO_END_TOKEN_ID:
            print(" (END)")
            break
        
        semantic_code = token_id - AUDIO_CODE_OFFSET
        print(f" semantic={semantic_code}")
        
        # Full depth decoding: generate codes for codebooks 1-7
        # Each step produces a hidden state that goes into the fused conditioning
        code_embed = llm.model.embed_tokens(torch.tensor([[semantic_code + AUDIO_CODE_OFFSET]]))
        sequence = [rvq.projection(last_h.unsqueeze(1))]
        sequence.append(rvq.projection(code_embed.float()))
        
        hidden_parts = []
        for code_idx in range(1, 8):  # codebooks 1..7
            depth_input = torch.cat(sequence, dim=1)
            with torch.no_grad():
                depth_out = rvq(depth_input)
                hidden = depth_out[:, -1]  # Last step
            hidden_parts.append(hidden)
            
            # Sample next code (simplified - no CFG)
            logits_c = rvq.audio_heads[code_idx - 1](hidden).float()
            probs_c = torch.softmax(logits_c, dim=-1)
            code_sample = torch.multinomial(probs_c, 1, generator=generator).squeeze(-1)
            
            if code_idx < 7:  # Don't need to embed last code
                embed = rvq.audio_embeddings(code_sample + (code_idx - 1) * rvq.config.audio_vocab_size)
                sequence.append(rvq.projection(embed.float().unsqueeze(1)))
        
        # Fuse: LLM hidden + 7 depth hiddens = [1, 8*4096] = [1, 32768]
        depth_hidden = torch.cat(hidden_parts, dim=-1)  # [1, 28672]
        fused = torch.cat([last_h, depth_hidden], dim=-1)  # [1, 32768]
        
        if frame_idx > 0:
            frame_hiddens_list.append(fused)
        
        # Feedback: embed sampled code → LLM next step
        feedback = llm.model.embed_tokens(torch.tensor([[semantic_code + AUDIO_CODE_OFFSET]]))
        with torch.no_grad():
            out = llm.model(inputs_embeds=feedback, past_key_values=current_past_kv, use_cache=True)
            current_past_kv = out.past_key_values
            last_h = out.last_hidden_state[:, -1]
    
    if frame_hiddens_list:
        frame_hiddens = torch.stack(frame_hiddens_list, dim=1)  # [1, frames, 8192]
        print(f"Frame hiddens: shape={list(frame_hiddens.shape)}")
        save_tensor(frame_hiddens, "03_frame_hiddens")
    
    # ===== STAGE 4: Condition Encoder =====
    print("\n=== STAGE 4: Condition Encoder ===")
    cond_enc = MiniMaxMusic3ConditionEncoder.from_pretrained(f'{MODEL_DIR}/condition_encoder')
    cond_enc.eval()
    
    with torch.no_grad():
        condition = cond_enc(frame_hiddens)
    
    print(f"Condition: shape={list(condition.shape)}")
    save_tensor(condition, "04_condition")
    
    # ===== STAGE 5: Export weights for C =====
    print("\n=== STAGE 5: Export weights ===")
    
    # Export RVQ depth decoder weights
    rvq_dir = os.path.join(OUT_DIR, "rvq_depth_decoder")
    os.makedirs(rvq_dir, exist_ok=True)
    for name, param in rvq.named_parameters():
        data = param.detach().float().numpy()
        fname = name.replace('.', '_') + '.bin'
        data.tofile(os.path.join(rvq_dir, fname))
        print(f"  RVQ {name}: {list(data.shape)}")
    
    # Export condition encoder weights
    cond_dir = os.path.join(OUT_DIR, "condition_encoder")
    os.makedirs(cond_dir, exist_ok=True)
    for name, param in cond_enc.named_parameters():
        data = param.detach().float().numpy()
        fname = name.replace('.', '_') + '.bin'
        data.tofile(os.path.join(cond_dir, fname))
        print(f"  COND {name}: {list(data.shape)}")
    
    # Export LLM config
    llm_config = {
        'hidden_size': llm.config.hidden_size,
        'num_layers': llm.config.num_hidden_layers,
        'num_heads': llm.config.num_attention_heads,
        'num_kv_heads': llm.config.num_key_value_heads,
        'head_dim': llm.config.hidden_size // llm.config.num_attention_heads,
        'intermediate_size': llm.config.intermediate_size,
        'vocab_size': llm.config.vocab_size,
    }
    with open(os.path.join(OUT_DIR, 'llm_config.json'), 'w') as f:
        json.dump(llm_config, f, indent=2)
    print(f"  LLM config: {llm_config}")
    
    # Export RVQ config
    rvq_config = {
        'hidden_size': rvq.config.hidden_size,
        'num_layers': rvq.config.num_layers,
        'num_attention_heads': rvq.config.num_attention_heads,
        'intermediate_size': rvq.config.intermediate_size,
        'audio_vocab_size': rvq.config.audio_vocab_size,
        'num_codebooks': rvq.config.num_codebooks,
    }
    with open(os.path.join(OUT_DIR, 'rvq_config.json'), 'w') as f:
        json.dump(rvq_config, f, indent=2)
    print(f"  RVQ config: {rvq_config}")
    
    print("\n=== REFERENCE COMPLETE ===")
    print(f"Outputs in: {OUT_DIR}")

if __name__ == "__main__":
    main()
