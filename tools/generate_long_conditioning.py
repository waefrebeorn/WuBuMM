#!/usr/bin/env python3
"""
generate_long_conditioning.py — Generate 100+ frames of conditioning for longer audio.
"""
import os
import sys
import json
import time
import numpy as np

# Fix PYTHONPATH leak
if 'PYTHONPATH' in os.environ:
    del os.environ['PYTHONPATH']

# NOTE: Run via python_clean.py to avoid tokenize module conflicts

MODEL_DIR = r"D:/1aivoice/WuBuMM/models/MiniMax-Music3"
OUT_DIR = r"D:/WuBuMM_build/reference_outputs"

def save_tensor(tensor, name):
    if hasattr(tensor, 'detach'):
        data = tensor.detach().float().cpu().numpy()
    else:
        data = np.array(tensor, dtype=np.float32)
    data.astype(np.float32).tofile(os.path.join(OUT_DIR, name + '.bin'))
    with open(os.path.join(OUT_DIR, name + '.shape'), 'w') as f:
        f.write(','.join(str(s) for s in data.shape))
    print(f"  Saved {name}: shape={list(data.shape)} range=[{data.min():.4f}, {data.max():.4f}]")

def main():
    import torch
    from transformers import AutoTokenizer, Qwen3ForCausalLM
    from diffusers import MiniMaxMusic3RVQDepthDecoder, MiniMaxMusic3ConditionEncoder
    
    os.makedirs(OUT_DIR, exist_ok=True)
    
    # ===== STAGE 1: Tokenization =====
    print("=== STAGE 1: Tokenization ===")
    tokenizer = AutoTokenizer.from_pretrained(f'{MODEL_DIR}/tokenizer')
    
    prompt = "Genre: acoustic pop. BPM: 96. Key: C major. Warm and intimate, building gently into the chorus. Vocals: soft female lead, close and breathy, light stacked harmonies in the chorus. Arrangement: fingerpicked guitar and soft piano; brushed drums and upright bass enter in the chorus."
    lyrics = """[verse]
Morning light filtering through the pine
Every quiet street is yours and mine
The world is waking up to something new
And every morning I wake up to you
[chorus]
Softly the world begins to breathe
Colors blooming underneath the trees
We are dancing in the morning light
Everything about this feels right
[verse 2]
Golden rays across the kitchen floor
I keep finding reasons to love you more
The coffee's warm the radio plays
We're living in the best of days
[chorus]
Softly the world begins to breathe
Colors blooming underneath the trees
We are dancing in the morning light
Everything about this feels right"""
    
    IM_START, IM_END = "<|im_start|>", "<|im_end|>"
    CAPTION_START, CAPTION_END = "<|caption_start|>", "<|caption_end|>"
    LYRICS_START, LYRICS_END = "<|lyrics_start|>", "<|lyrics_end|>"
    AUDIO_START = "<|audio_start|>"
    
    text = f"{IM_START}{CAPTION_START}{prompt}{CAPTION_END}{LYRICS_START}{lyrics}{LYRICS_END}{IM_END}{AUDIO_START}"
    input_ids = tokenizer(text, return_tensors="pt")["input_ids"]
    print(f"Input tokens: {input_ids.shape[1]}")
    save_tensor(input_ids, "long_01_tokens")
    
    # ===== STAGE 2: LLM Load =====
    print("\n=== STAGE 2: LLM Load ===")
    t0 = time.time()
    llm = Qwen3ForCausalLM.from_pretrained(f'{MODEL_DIR}/language_model', torch_dtype=torch.bfloat16, device_map='cpu')
    llm = llm.float()
    llm.eval()
    print(f"LLM loaded in {time.time()-t0:.1f}s")
    
    # ===== STAGE 3: Prefill =====
    print("\n=== STAGE 3: Prefill ===")
    t0 = time.time()
    with torch.no_grad():
        outputs = llm.model(inputs_embeds=llm.model.embed_tokens(input_ids), use_cache=True)
        last_hidden = outputs.last_hidden_state[:, -1]
        past_kv = outputs.past_key_values
    print(f"Prefill in {time.time()-t0:.1f}s")
    save_tensor(last_hidden, "long_02_prefill_hidden")
    
    # ===== STAGE 4: Autoregressive Generation =====
    print("\n=== STAGE 4: Autoregressive Generation ===")
    
    AUDIO_CODE_OFFSET = 151675
    SEMANTIC_VOCAB_SIZE = 16384
    AUDIO_END_TOKEN_ID = 151670
    
    rvq = MiniMaxMusic3RVQDepthDecoder.from_pretrained(f'{MODEL_DIR}/rvq_depth_decoder')
    rvq.eval()
    
    max_frames = 100  # Target: 100 frames = ~2.3 seconds
    generator = torch.Generator('cpu').manual_seed(42)
    
    vocab_mask = torch.ones(llm.config.vocab_size, dtype=torch.bool)
    vocab_mask[AUDIO_CODE_OFFSET:AUDIO_CODE_OFFSET + SEMANTIC_VOCAB_SIZE] = False
    vocab_mask[AUDIO_END_TOKEN_ID] = False
    
    frame_hiddens_list = []
    last_h = last_hidden
    current_past_kv = past_kv
    
    t0 = time.time()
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
        
        if token_id == AUDIO_END_TOKEN_ID:
            print(f"  Frame {frame_idx}: END token")
            break
        
        semantic_code = token_id - AUDIO_CODE_OFFSET
        
        # Depth decoding
        code_embed = llm.model.embed_tokens(torch.tensor([[semantic_code + AUDIO_CODE_OFFSET]]))
        sequence = [rvq.projection(last_h.unsqueeze(1))]
        sequence.append(rvq.projection(code_embed.float()))
        
        hidden_parts = []
        for code_idx in range(1, 8):
            depth_input = torch.cat(sequence, dim=1)
            with torch.no_grad():
                depth_out = rvq(depth_input)
                hidden = depth_out[:, -1]
            hidden_parts.append(hidden)
            
            logits_c = rvq.audio_heads[code_idx - 1](hidden).float()
            probs_c = torch.softmax(logits_c, dim=-1)
            code_sample = torch.multinomial(probs_c, 1, generator=generator).squeeze(-1)
            
            if code_idx < 7:
                embed = rvq.audio_embeddings(code_sample + (code_idx - 1) * rvq.config.audio_vocab_size)
                sequence.append(rvq.projection(embed.float().unsqueeze(1)))
        
        depth_hidden = torch.cat(hidden_parts, dim=-1)
        fused = torch.cat([last_h, depth_hidden], dim=-1)
        
        if frame_idx > 0:
            frame_hiddens_list.append(fused)
        
        # Feedback
        feedback = llm.model.embed_tokens(torch.tensor([[semantic_code + AUDIO_CODE_OFFSET]]))
        with torch.no_grad():
            out = llm.model(inputs_embeds=feedback, past_key_values=current_past_kv, use_cache=True)
            current_past_kv = out.past_key_values
            last_h = out.last_hidden_state[:, -1]
        
        if frame_idx % 10 == 0:
            elapsed = time.time() - t0
            print(f"  Frame {frame_idx}/{max_frames} ({elapsed:.1f}s)")
    
    total_time = time.time() - t0
    print(f"Generated {len(frame_hiddens_list)} frames in {total_time:.1f}s ({total_time/len(frame_hiddens_list):.2f}s/frame)")
    
    frame_hiddens = torch.stack(frame_hiddens_list, dim=1)
    print(f"Frame hiddens: shape={list(frame_hiddens.shape)}")
    save_tensor(frame_hiddens, "long_03_frame_hiddens")
    
    # ===== STAGE 5: Condition Encoder =====
    print("\n=== STAGE 5: Condition Encoder ===")
    cond_enc = MiniMaxMusic3ConditionEncoder.from_pretrained(f'{MODEL_DIR}/condition_encoder')
    cond_enc.eval()
    
    with torch.no_grad():
        condition = cond_enc(frame_hiddens)
    
    print(f"Condition: shape={list(condition.shape)}")
    save_tensor(condition, "long_04_condition")
    
    # Save metadata
    n_frames = frame_hiddens.shape[1]
    n_latent_frames = condition.shape[1]
    audio_duration = n_latent_frames * 512 / 44100.0
    meta = {
        'n_ar_frames': n_frames,
        'n_latent_frames': n_latent_frames,
        'audio_duration': audio_duration,
        'condition_dim': condition.shape[2],
        'generation_time': total_time,
    }
    with open(os.path.join(OUT_DIR, 'long_meta.json'), 'w') as f:
        json.dump(meta, f, indent=2)
    print(f"\nExpected audio: {audio_duration:.2f}s ({n_latent_frames} latent frames)")
    print(f"Metadata: {meta}")

if __name__ == "__main__":
    main()
