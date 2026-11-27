#!/usr/bin/env python3
"""
Qwen3-VL Text Encoder using official transformers 5.15.0.
Handles Quanto format by renaming the safetensors file reference.
"""
import sys, os, json, torch, struct

def main():
    prompt = sys.argv[1] if len(sys.argv) > 1 else "SpongeBob and Donkey Kong"
    out_path = sys.argv[2] if len(sys.argv) > 2 else "build/prompt_encoded.pt"
    
    model_root = r"D:\code\Wan2GP\ckpts\Qwen3-VL-32B-Instruct"
    device = "cuda:0"
    
    from transformers import Qwen3VLForConditionalGeneration, Qwen3VLProcessor
    
    # The Quanto checkpoint has a non-standard file name. We need to create
    # a model.safetensors that points to the actual file.
    # Since we can't symlink without admin, we'll create a minimal model.safetensors
    # header that references the actual data file.
    
    # Actually, the simplest approach: just rename the file temporarily
    src_file = os.path.join(model_root, "Qwen3-VL-32B-Instruct-layer50_quanto_bf16_int8.safetensors")
    dst_file = os.path.join(model_root, "model.safetensors")
    
    # Check if we can create a hard link (no admin needed for hard links on NTFS)
    import ctypes
    kernel32 = ctypes.windll.kernel32
    
    # Create hard link
    success = kernel32.CreateHardLinkW(dst_file, src_file, None)
    if not success:
        # Fall back: create a tiny safetensors with external data reference
        # Actually, let's just try loading with the original name by modifying the config
        print(f"Hard link failed (error {ctypes.get_last_error()}), trying config approach...")
        
        # Modify the config to reference the correct file
        config_path = os.path.join(model_root, "config.json")
        with open(config_path, 'r') as f:
            config = json.load(f)
        
        # The issue is that transformers looks for model.safetensors by default
        # Let's create a sharded index that points to the actual file
        index = {
            "weight_map": {}
        }
        
        # Read the safetensors header to get tensor names
        with open(src_file, 'rb') as f:
            hs = struct.unpack('<Q', f.read(8))[0]
            header = json.loads(f.read(hs).decode('utf-8'))
        
        for k in header:
            index["weight_map"][k] = "Qwen3-VL-32B-Instruct-layer50_quanto_bf16_int8.safetensors"
        
        index_path = os.path.join(model_root, "model.safetensors.index.json")
        with open(index_path, 'w') as f:
            json.dump(index, f)
        
        print(f"Created index file pointing to {src_file}")
        print(f"Tensors in index: {len(index['weight_map'])}")
    else:
        print(f"Hard link created: {dst_file}")
    
    print("Loading processor...")
    processor = Qwen3VLProcessor.from_pretrained(model_root)
    
    print("Loading text encoder...")
    text_encoder = Qwen3VLForConditionalGeneration.from_pretrained(
        model_root, torch_dtype=torch.bfloat16
    ).to(device)
    text_encoder.eval().requires_grad_(False)
    
    print(f"Encoding: '{prompt}'")
    token_ids = processor.tokenizer(prompt, add_special_tokens=False)["input_ids"]
    input_ids = torch.tensor([token_ids], dtype=torch.long, device=device)
    mm_token_type_ids = torch.tensor(
        processor.create_mm_token_type_ids([token_ids]), dtype=torch.long, device=device
    )
    print(f"Tokens: {len(token_ids)}")
    
    with torch.no_grad():
        outputs = text_encoder.model(
            input_ids=input_ids,
            attention_mask=torch.ones_like(input_ids),
            mm_token_type_ids=mm_token_type_ids,
            use_cache=False,
            output_hidden_states=True,
        )
    
    # hidden_states[50] = output after layer 49 (the last layer)
    prompt_embeds = outputs.hidden_states[50][0].to(torch.bfloat16).cpu()
    print(f"Embeds: {prompt_embeds.shape}, range=[{prompt_embeds.min():.4f}, {prompt_embeds.max():.4f}]")
    
    # Save
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    TEXT_TAG = 1
    torch.save({
        "prompt": prompt,
        "prompt_embeds": prompt_embeds,
        "text_token_tags": torch.full((len(token_ids),), TEXT_TAG, dtype=torch.long),
    }, out_path)
    print(f"Saved to {out_path}")
    
    # Also save raw F32
    raw_path = out_path.replace(".pt", ".f32")
    import numpy as np
    emb_f32 = prompt_embeds.float().numpy()
    with open(raw_path, 'wb') as f:
        f.write(struct.pack('ii', emb_f32.shape[0], emb_f32.shape[1]))
        f.write(emb_f32.tobytes())
    print(f"Raw F32: {raw_path}")
    
    # Cleanup
    if os.path.exists(index_path):
        os.remove(index_path)
    
    print("DONE!")

if __name__ == "__main__":
    main()
