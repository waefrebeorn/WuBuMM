#!/usr/bin/env python3
"""Encode text using ONLY the language model part of Qwen3-VL (no vision).
This avoids loading the vision model, saving ~40% memory."""
import sys
import os
import numpy as np

def main():
    prompt = sys.argv[1] if len(sys.argv) > 1 else "A beautiful sunset over the ocean"
    output_path = sys.argv[2] if len(sys.argv) > 2 else "build/text_embeds_raw.bin"
    
    sys.path.insert(0, "D:/code/Wan2GP")
    import torch
    
    # Load config
    from models.minimax_h3.text_encoder import load_h3_qwen_config
    config_path = "D:/code/Wan2GP/ckpts/Qwen3-VL-32B-Instruct/config.json"
    config = load_h3_qwen_config(config_path)
    
    print(f"Text hidden size: {config.text_config.hidden_size}")
    print(f"Num layers: {config.text_config.num_hidden_layers}")
    print(f"Vocab size: {config.text_config.vocab_size}")
    
    # Load ONLY the language model (skip vision)
    from models.ideogram4.qwen3_vl_transformers import Qwen3VLTextModel
    
    print("Creating language model (no vision)...")
    language_model = Qwen3VLTextModel(config.text_config)
    language_model.norm = torch.nn.Identity()  # Replace RMSNorm with identity (matches _RawHiddenState)
    
    # Load weights
    from safetensors.torch import load_file
    sd = load_file("D:/code/Wan2GP/ckpts/Qwen3-VL-32B-Instruct/Qwen3-VL-32B-Instruct-layer50_quanto_bf16_int8.safetensors")
    
    # Filter for language model weights
    lm_dict = language_model.state_dict()
    compatible_sd = {}
    for k, v in sd.items():
        # Try various prefixes
        for prefix in ["language_model.model.", "model.", "language_model."]:
            if k.startswith(prefix):
                new_k = k[len(prefix):]
                if new_k in lm_dict and lm_dict[new_k].shape == v.shape:
                    compatible_sd[new_k] = v
                    break
    
    missing, unexpected = language_model.load_state_dict(compatible_sd, strict=False)
    print(f"Loaded {len(compatible_sd)} weights, {len(missing)} missing")
    if missing:
        print(f"  Missing: {missing[:10]}")
    
    language_model.eval()
    language_model.to("cpu")
    
    # Tokenize
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained("D:/code/Wan2GP/ckpts/Qwen3-VL-32B-Instruct")
    inputs = tokenizer(prompt, return_tensors="pt", max_length=512, truncation=True)
    print(f"Tokens: {inputs['input_ids'].shape[1]}")
    
    # Encode
    print("Encoding...")
    with torch.no_grad():
        outputs = language_model(
            inputs_embeds=None,
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            use_cache=False
        )
    
    # Get last hidden state
    if hasattr(outputs, 'last_hidden_state'):
        hidden = outputs.last_hidden_state
    elif isinstance(outputs, (list, tuple)):
        hidden = outputs[0]
    else:
        hidden = outputs
    
    print(f"Output shape: {hidden.shape}")
    print(f"Output dtype: {hidden.dtype}")
    
    # Convert to float32
    hidden_np = hidden.float().numpy()  # [1, seq_len, 5120]
    seq_len = hidden_np.shape[1]
    
    # Squeeze batch dimension
    hidden_np = hidden_np[0]  # [seq_len, 5120]
    
    print(f"Range: [{hidden_np.min():.6f}, {hidden_np.max():.6f}]")
    
    # Save
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    hidden_np.astype(np.float32).tofile(output_path)
    print(f"Saved to: {output_path}")
    
    # Save metadata
    with open(output_path.replace('.bin', '_meta.txt'), 'w') as f:
        f.write(f"shape={seq_len}x5120\n")
        f.write(f"dtype=float32\n")
        f.write(f"seq_len={seq_len}\n")
    
    print(f"Seq len: {seq_len}")

if __name__ == "__main__":
    main()
